from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import build_dataloaders
from src.eval import (
    compute_ace,
    compute_classification_metrics,
    compute_ece,
    compute_error_propagation_accuracy,
    compute_nll,
    compute_over_under_ece,
)
from src.losses import BaselineDistillationLoss, CRADKDLoss
from src.models import build_model
from src.optim import backward_with_gcr
from src.utils import (
    ExperimentLogger,
    get_student_dir,
    get_teacher_dir,
    load_checkpoint,
    load_config,
    resolve_device,
    save_checkpoint,
    set_seed,
)


@torch.no_grad()
def evaluate_student(
    student: torch.nn.Module,
    teacher: torch.nn.Module | None,
    loader,
    device: torch.device,
    num_classes: int,
    t_cal: float = 1.0,
    train_class_counts=None,
):
    student.eval()
    s_logits_list, t_logits_list, labels_list = [], [], []
    for imgs, labels, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        s_logits_list.append(student(imgs).cpu())
        if teacher is not None:
            t_logits_list.append(teacher(imgs).cpu())
        labels_list.append(labels)

    s_logits = torch.cat(s_logits_list, dim=0)
    labels_cat = torch.cat(labels_list, dim=0)
    y_np = labels_cat.numpy()
    s_probs = F.softmax(s_logits.float(), dim=-1).numpy()
    s_preds = s_probs.argmax(axis=1)

    metrics = compute_classification_metrics(
        s_preds, y_np, num_classes=num_classes, train_class_counts=train_class_counts
    )
    ece = compute_ece(s_probs, y_np)
    ece_o, ece_u = compute_over_under_ece(s_probs, y_np)
    metrics.update(
        {
            "ece_pct": ece * 100.0,
            "ece_over_pct": ece_o * 100.0,
            "ece_under_pct": ece_u * 100.0,
            "ace_pct": compute_ace(s_probs, y_np) * 100.0,
            "nll": compute_nll(s_probs, y_np),
        }
    )

    if teacher is not None:
        t_logits = torch.cat(t_logits_list, dim=0)
        t_probs = F.softmax(t_logits.float() / float(t_cal), dim=-1).numpy()
        metrics.update(compute_error_propagation_accuracy(s_preds, t_probs, y_np))

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train student with baseline KD or CRAD-KD.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100", "tiny_imagenet"])
    parser.add_argument("--method", default="crad_kd")
    parser.add_argument("--ir", type=int, default=1)
    parser.add_argument("--teacher-arch", default="resnet34")
    parser.add_argument("--teacher-quality", default="strong", choices=["strong", "medium", "weak", "noisy20"])
    parser.add_argument("--teacher-seed", type=int, default=42)
    parser.add_argument("--student-arch", default="mobilenetv2", choices=["mobilenetv2", "shufflenetv2"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--tag", type=str, default=None, help="Optional experiment tag for ablations")

    # Optional overrides for ablations & sensitivity sweeps
    parser.add_argument("--reliability-mode", type=str, default=None, choices=["auto", "val_competence", "ema_prototype", "hybrid"])
    parser.add_argument("--phi", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--alpha-kd", type=float, default=None)
    parser.add_argument("--no-ts", action="store_true")
    parser.add_argument("--no-zscore", action="store_true")
    parser.add_argument("--no-tail-comp", action="store_true")
    parser.add_argument("--no-error-correction", action="store_true")
    parser.add_argument("--no-gcr", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.reliability_mode is not None:
        overrides["reliability_mode"] = args.reliability_mode
    if args.phi is not None:
        overrides["phi"] = args.phi
    if args.gamma is not None:
        overrides["gamma"] = args.gamma
    if args.alpha_kd is not None:
        overrides["alpha_kd"] = args.alpha_kd
    if args.no_ts:
        overrides["use_temp_scaling"] = False
    if args.no_zscore:
        overrides["use_zscore"] = False
    if args.no_tail_comp:
        overrides["use_tail_comp"] = False
    if args.no_error_correction:
        overrides["use_error_correction"] = False
    if args.no_gcr:
        overrides["use_gcr"] = False

    cfg = load_config(
        args.base_config,
        ROOT / "configs" / "datasets" / f"{args.dataset}.yaml",
        ROOT / "configs" / "methods" / f"{args.method}.yaml",
        overrides=overrides,
    )

    set_seed(args.seed, cfg["hardware"]["deterministic"], cfg["hardware"]["cudnn_benchmark"])
    device = resolve_device(cfg["hardware"]["device"])
    use_amp = bool(cfg["hardware"]["amp"]) and device.type == "cuda"

    opt_cfg = cfg["student_optim"]
    train_loader, val_loader, test_loader, data_meta = build_dataloaders(
        cfg, ir=args.ir, batch_size=int(opt_cfg["batch_size"]), noisy_teacher_rate=0.0
    )

    epochs = int(args.epochs) if args.epochs is not None else int(cfg["student_epochs"])
    num_classes = int(cfg["num_classes"])
    image_size = int(cfg["image_size"])

    student = build_model(args.student_arch, num_classes=num_classes, image_size=image_size).to(device)

    teacher = None
    t_cal, r_c, m_c = 1.0, None, None
    teacher_feat_dim = 512
    if args.method != "ce_scratch":
        t_dir = get_teacher_dir(
            cfg["paths"]["checkpoints_dir"],
            args.dataset,
            args.ir,
            args.teacher_arch,
            args.teacher_quality,
            args.teacher_seed,
        )
        t_ckpt_path = t_dir / ("last.pt" if args.teacher_quality == "weak" else "best.pt")
        if not t_ckpt_path.is_file():
            t_ckpt_path = t_dir / "last.pt"
        t_ckpt = load_checkpoint(t_ckpt_path, map_location=device)
        teacher = build_model(args.teacher_arch, num_classes=num_classes, image_size=image_size).to(device)
        teacher.load_state_dict(t_ckpt["model_state_dict"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher_feat_dim = teacher.feature_dim

        profile_path = t_dir / "teacher_profile.pt"
        if not profile_path.is_file() and args.method in {"crad_kd", "kd_ts", "rwkd_naive"}:
            raise FileNotFoundError(profile_path)
        if profile_path.is_file():
            profile = load_checkpoint(profile_path, map_location="cpu")
            t_cal = float(profile.get("T_cal", 1.0))
            r_c = profile.get("r_c", None)
            m_c = profile.get("m_c", None)

    if args.method == "crad_kd":
        criterion = CRADKDLoss(cfg, ir=args.ir, teacher_feat_dim=teacher_feat_dim).to(device)
    else:
        criterion = BaselineDistillationLoss(
            cfg, class_counts=torch.tensor(data_meta["class_counts"], dtype=torch.float32)
        ).to(device)

    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=float(opt_cfg["lr"]),
        momentum=float(opt_cfg["momentum"]),
        nesterov=bool(opt_cfg["nesterov"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(opt_cfg["eta_min"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = get_student_dir(
        cfg["paths"]["checkpoints_dir"],
        args.dataset,
        args.ir,
        args.teacher_quality,
        args.student_arch,
        args.method,
        args.seed,
        tag=f"{args.teacher_arch}_tseed{args.teacher_seed}" + (f"_{args.tag}" if args.tag else ""),
    )
    from src.utils.recovery import Recovery
    recovery = Recovery(out_dir, args, cfg, student, optimizer, scheduler, scaler, criterion)
    logger = ExperimentLogger(out_dir, run_name="student")

    use_gcr = bool(cfg.get("use_gcr", False))
    gcr_delta = float(cfg.get("gcr_delta", 0.0))
    best_val_acc = recovery.best
    best_state = None
    if args.resume:
        from src.utils.checkpoint import load_checkpoint as read_best
        best_state = read_best(out_dir / "best.pt")["model_state_dict"]
    epoch_times = recovery.times

    for epoch in range(recovery.start, epochs + 1):
        student.train()
        criterion.train()
        t0 = time.perf_counter()

        ce_sum, kd_sum, conflict_sum, n_steps, n_samples = 0.0, 0.0, 0.0, 0, 0

        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            feats_t, logits_t = None, None
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    feats_t, logits_t = teacher(imgs, return_features=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_s = student(imgs)
                if args.method == "crad_kd":
                    w_ce, w_kd, diag = criterion(
                        logits_s=logits_s,
                        labels=labels,
                        logits_t=logits_t,
                        feats_t=feats_t,
                        t_cal=t_cal,
                        r_c_val=r_c,
                        m_c_val=m_c,
                    )
                else:
                    w_ce, w_kd, diag = criterion(
                        logits_s=logits_s,
                        labels=labels,
                        logits_t=logits_t,
                        t_cal=t_cal,
                        r_c=r_c,
                    )

            gcr_info = backward_with_gcr(
                loss_ce_weighted=w_ce,
                loss_kd_weighted=w_kd,
                model=student,
                scaler=scaler,
                use_gcr=use_gcr,
                delta_gcr=gcr_delta,
            )
            scaler.step(optimizer)
            scaler.update()

            ce_sum += diag["ce"] * imgs.size(0)
            kd_sum += diag["kd"] * imgs.size(0)
            conflict_sum += gcr_info["conflict"]
            n_steps += 1
            n_samples += imgs.size(0)

        scheduler.step()
        dt = time.perf_counter() - t0
        epoch_times.append(dt)

        val_metrics = evaluate_student(
            student, None, val_loader, device, num_classes=num_classes, train_class_counts=data_meta["class_counts"]
        )
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_ce": ce_sum / max(n_samples, 1),
            "train_kd": kd_sum / max(n_samples, 1),
            "gcr_conflict_rate": conflict_sum / max(n_steps, 1),
            "val_top1": val_metrics["top1_acc"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_ece_pct": val_metrics["ece_pct"],
            "epoch_sec": dt,
        }
        logger.log_epoch(row)

        if val_metrics["top1_acc"] > best_val_acc:
            best_val_acc = val_metrics["top1_acc"]
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
            save_checkpoint(
                {"arch": args.student_arch, "epoch": epoch, "model_state_dict": best_state},
                out_dir / "best.pt",
            )

        recovery.save(epoch, best_val_acc, epoch_times)
        if epoch % 20 == 0 or epoch == epochs:
            print(
                f"[{args.method} {args.dataset} IR={args.ir} s={args.seed}] "
                f"Ep {epoch}/{epochs} | val={row['val_top1']:.2f}% | ECE={row['val_ece_pct']:.2f}% | conflict={row['gcr_conflict_rate']*100:.1f}%"
            )

    save_checkpoint(
        {"arch": args.student_arch, "epoch": epochs, "model_state_dict": student.state_dict()},
        out_dir / "last.pt",
    )

    last_test = evaluate_student(
        student, teacher, test_loader, device, num_classes=num_classes, t_cal=t_cal, train_class_counts=data_meta["class_counts"]
    )
    if best_state is not None:
        student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_test = evaluate_student(
        student, teacher, test_loader, device, num_classes=num_classes, t_cal=t_cal, train_class_counts=data_meta["class_counts"]
    )

    summary = {
        "dataset": args.dataset,
        "ir": args.ir,
        "teacher_arch": args.teacher_arch,
        "teacher_seed": args.teacher_seed,
        "teacher_quality": args.teacher_quality,
        "student_arch": args.student_arch,
        "method": args.method,
        "tag": args.tag,
        "seed": args.seed,
        "mean_epoch_sec": float(np.mean(epoch_times)),
        "best_val_top1": float(best_val_acc),
        "test_best": best_test,
        "test_last": last_test,
        "config": cfg,
    }
    logger.save_summary(summary)
    print(
        f"[DONE] {out_dir} | Best Test Top-1={best_test['top1_acc']:.2f}% | "
        f"Macro-F1={best_test['macro_f1']:.2f}% | ECE={best_test['ece_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
