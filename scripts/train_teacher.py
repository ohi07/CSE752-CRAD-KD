from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import TemperatureScaler, compute_class_competence
from src.data import build_dataloaders
from src.eval import compute_ace, compute_classification_metrics, compute_ece
from src.models import build_model
from src.utils import (
    ExperimentLogger,
    get_teacher_dir,
    load_config,
    resolve_device,
    save_checkpoint,
    set_seed,
)


@torch.no_grad()
def evaluate_model(model: nn.Module, loader, device: torch.device, num_classes: int, t_cal: float = 1.0):
    model.eval()
    logits_all, labels_all = [], []
    for imgs, labels, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        logits_all.append(logits.cpu())
        labels_all.append(labels)
    logits_cat = torch.cat(logits_all, dim=0)
    labels_cat = torch.cat(labels_all, dim=0)
    probs = F.softmax(logits_cat.float() / float(t_cal), dim=-1).numpy()
    preds = probs.argmax(axis=1)
    y_np = labels_cat.numpy()
    metrics = compute_classification_metrics(preds, y_np, num_classes=num_classes)
    metrics["ece_pct"] = compute_ece(probs, y_np) * 100.0
    metrics["ace_pct"] = compute_ace(probs, y_np) * 100.0
    return metrics, logits_cat, labels_cat


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-34 teacher and cache calibration profile.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100", "tiny_imagenet"])
    parser.add_argument("--ir", type=int, default=1)
    parser.add_argument("--quality", default="strong", choices=["strong", "medium", "weak", "noisy20"])
    parser.add_argument("--arch", default="resnet34")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.base_config, ROOT / "configs" / "datasets" / f"{args.dataset}.yaml")
    set_seed(args.seed, cfg["hardware"]["deterministic"], cfg["hardware"]["cudnn_benchmark"])
    device = resolve_device(cfg["hardware"]["device"])
    use_amp = bool(cfg["hardware"]["amp"]) and device.type == "cuda"

    noisy_rate = 0.20 if args.quality == "noisy20" else 0.0
    opt_cfg = cfg["teacher_optim"]
    train_loader, val_loader, test_loader, data_meta = build_dataloaders(
        cfg, ir=args.ir, batch_size=int(opt_cfg["batch_size"]), noisy_teacher_rate=noisy_rate
    )

    epochs = int(args.epochs) if args.epochs is not None else int(cfg["teacher_epochs"][args.quality])
    num_classes = int(cfg["num_classes"])
    model = build_model(args.arch, num_classes=num_classes, image_size=int(cfg["image_size"])).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(opt_cfg["lr"]),
        momentum=float(opt_cfg["momentum"]),
        nesterov=bool(opt_cfg["nesterov"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(opt_cfg["eta_min"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss()

    out_dir = get_teacher_dir(cfg["paths"]["checkpoints_dir"], args.dataset, args.ir, args.arch, args.quality, args.seed)
    from src.utils.recovery import Recovery
    recovery = Recovery(out_dir, args, cfg, model, optimizer, scheduler, scaler, criterion)
    logger = ExperimentLogger(out_dir, run_name="teacher")

    best_val_acc = recovery.best
    best_state = None
    if args.resume:
        from src.utils.checkpoint import load_checkpoint as read_best
        best_state = read_best(out_dir / "best.pt")["model_state_dict"]

    for epoch in range(recovery.start, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum, correct, total = 0.0, 0, 0
        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item()) * imgs.size(0)
            correct += int((logits.argmax(dim=-1) == labels).sum().item())
            total += imgs.size(0)

        scheduler.step()
        val_metrics, _, _ = evaluate_model(model, val_loader, device, num_classes=num_classes)
        dt = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": loss_sum / max(total, 1),
            "train_acc": 100.0 * correct / max(total, 1),
            "val_top1": val_metrics["top1_acc"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_ece_pct": val_metrics["ece_pct"],
            "epoch_sec": dt,
        }
        logger.log_epoch(row)

        if val_metrics["top1_acc"] > best_val_acc:
            best_val_acc = val_metrics["top1_acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            save_checkpoint({"arch": args.arch, "epoch": epoch, "model_state_dict": best_state}, out_dir / "best.pt")

        recovery.save(epoch, best_val_acc, [])
        if epoch % 10 == 0 or epoch == epochs:
            print(
                f"[Teacher {args.dataset} IR={args.ir} {args.quality}] "
                f"Ep {epoch}/{epochs} | train={row['train_acc']:.2f}% | val={row['val_top1']:.2f}% | ECE={row['val_ece_pct']:.2f}%"
            )

    save_checkpoint(
        {"arch": args.arch, "epoch": epochs, "model_state_dict": model.state_dict()},
        out_dir / "last.pt",
    )

    # Load best checkpoint (or last for intentionally underfitted weak teacher if early peak)
    if best_state is not None and args.quality != "weak":
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Post-hoc temperature scaling & class competence caching on D_val
    _, val_logits, val_labels = evaluate_model(model, val_loader, device, num_classes=num_classes)
    scaler_ts = TemperatureScaler()
    t_cal = scaler_ts.fit(val_logits, val_labels)
    r_c, m_c = compute_class_competence(val_logits, val_labels, num_classes=num_classes, t_cal=t_cal)

    save_checkpoint(
        {"T_cal": float(t_cal), "r_c": r_c, "m_c": m_c, "quality": args.quality, "ir": args.ir},
        out_dir / "teacher_profile.pt",
    )

    raw_test, _, _ = evaluate_model(model, test_loader, device, num_classes=num_classes, t_cal=1.0)
    cal_test, _, _ = evaluate_model(model, test_loader, device, num_classes=num_classes, t_cal=t_cal)

    summary = {
        "dataset": args.dataset,
        "ir": args.ir,
        "quality": args.quality,
        "arch": args.arch,
        "seed": args.seed,
        "epochs": epochs,
        "T_cal": float(t_cal),
        "test_raw": raw_test,
        "test_calibrated": cal_test,
        "r_c_min": float(r_c.min().item()),
        "r_c_max": float(r_c.max().item()),
    }
    logger.save_summary(summary)
    print(f"[DONE] Teacher saved to {out_dir} | T_cal={t_cal:.3f} | Test Top-1={raw_test['top1_acc']:.2f}% | Raw ECE={raw_test['ece_pct']:.2f}% -> Cal ECE={cal_test['ece_pct']:.2f}%")


if __name__ == "__main__":
    main()
