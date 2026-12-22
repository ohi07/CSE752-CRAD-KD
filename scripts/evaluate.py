from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_distill import evaluate_student
from src.data import CORRUPTION_TYPES, build_cifar10c_loader, build_dataloaders
from src.eval import compute_ece, profile_model_efficiency
from src.models import build_model
from src.utils import load_checkpoint, load_config, resolve_device


@torch.no_grad()
def evaluate_gaussian_noise(model, test_loader, device, sigmas=(0.05, 0.10, 0.15)):
    """Evaluate zero-training robustness under additive Gaussian noise in normalized space."""
    model.eval()
    results = {}
    for sigma in sigmas:
        probs_list, labels_list = [], []
        for imgs, labels, _ in test_loader:
            imgs = imgs.to(device)
            noisy = imgs + sigma * torch.randn_like(imgs)
            logits = model(noisy)
            probs_list.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
            labels_list.append(labels.numpy())
        probs = np.concatenate(probs_list, axis=0)
        labels_np = np.concatenate(labels_list, axis=0)
        results[f"sigma_{sigma:.2f}"] = {
            "top1_acc": float((probs.argmax(axis=1) == labels_np).mean() * 100.0),
            "ece_pct": float(compute_ece(probs, labels_np) * 100.0),
        }
    return results


@torch.no_grad()
def evaluate_cifar10c(model, cfg, device):
    """Evaluate student across all 19 CIFAR-10-C corruptions and 5 severities."""
    model.eval()
    per_corruption = {}
    all_accs, all_eces = [], []
    for corr in CORRUPTION_TYPES:
        sev_accs, sev_eces = [], []
        for sev in range(1, 6):
            loader = build_cifar10c_loader(cfg, corr, sev, batch_size=256)
            probs_list, labels_list = [], []
            for imgs, labels, _ in loader:
                logits = model(imgs.to(device, non_blocking=True))
                probs_list.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
                labels_list.append(labels.numpy())
            probs = np.concatenate(probs_list, axis=0)
            y_np = np.concatenate(labels_list, axis=0)
            sev_accs.append(float((probs.argmax(axis=1) == y_np).mean() * 100.0))
            sev_eces.append(float(compute_ece(probs, y_np) * 100.0))
        per_corruption[corr] = {
            "mean_acc": float(np.mean(sev_accs)),
            "mean_ece_pct": float(np.mean(sev_eces)),
            "by_severity_acc": sev_accs,
        }
        all_accs.append(np.mean(sev_accs))
        all_eces.append(np.mean(sev_eces))

    return {
        "mean_corruption_acc": float(np.mean(all_accs)),
        "mean_corruption_ece_pct": float(np.mean(all_eces)),
        "per_corruption": per_corruption,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved student checkpoint (clean, noise, CIFAR-10-C, efficiency).")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "tiny_imagenet"])
    parser.add_argument("--ir", type=int, default=1)
    parser.add_argument("--ckpt", required=True, help="Path to student checkpoint (best.pt or last.pt)")
    parser.add_argument("--teacher-ckpt", default=None, help="Optional teacher checkpoint for error-propagation audit")
    parser.add_argument("--gaussian-noise", action="store_true")
    parser.add_argument("--eval-cifar10c", action="store_true")
    parser.add_argument("--profile-efficiency", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    cfg = load_config(args.base_config, ROOT / "configs" / "datasets" / f"{args.dataset}.yaml")
    device = resolve_device(cfg["hardware"]["device"])
    num_classes = int(cfg["num_classes"])
    image_size = int(cfg["image_size"])

    ckpt = load_checkpoint(args.ckpt, map_location=device)
    arch = ckpt.get("arch", "mobilenetv2")
    student = build_model(arch, num_classes=num_classes, image_size=image_size).to(device)
    student.load_state_dict(ckpt["model_state_dict"])

    teacher = None
    if args.teacher_ckpt:
        t_ckpt = load_checkpoint(args.teacher_ckpt, map_location=device)
        teacher = build_model(t_ckpt.get("arch", "resnet34"), num_classes=num_classes, image_size=image_size).to(device)
        teacher.load_state_dict(t_ckpt["model_state_dict"])

    _, _, test_loader, data_meta = build_dataloaders(cfg, ir=args.ir, batch_size=256)
    report = {
        "ckpt": str(args.ckpt),
        "dataset": args.dataset,
        "ir": args.ir,
        "clean_test": evaluate_student(
            student, teacher, test_loader, device, num_classes=num_classes, train_class_counts=data_meta["class_counts"]
        ),
    }

    if args.gaussian_noise:
        report["gaussian_noise"] = evaluate_gaussian_noise(student, test_loader, device)

    if args.eval_cifar10c:
        if args.dataset != "cifar10":
            raise ValueError("--eval-cifar10c is only applicable when --dataset cifar10")
        report["cifar10_c"] = evaluate_cifar10c(student, cfg, device)

    if args.profile_efficiency:
        eff = profile_model_efficiency(student, image_size=image_size, device=device)
        if device.type == "cuda":
            eff_cpu = profile_model_efficiency(student, image_size=image_size, device="cpu")
            eff.update({k: v for k, v in eff_cpu.items() if k.startswith("cpu_")})
        report["efficiency"] = eff

    out_path = Path(args.out_json) if args.out_json else Path(args.ckpt).with_name("eval_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[DONE] Saved evaluation report to {out_path}")


if __name__ == "__main__":
    main()
