from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.temp_scaling import TemperatureScaler
from src.data.datasets import build_dataloaders
from src.data.long_tail import load_split_manifest
from src.eval.calibration import compute_ace, compute_ece
from src.models import build_model
from src.utils import load_checkpoint, load_config, resolve_device


def plot_long_tail_distributions(splits_dir: Path, eda_dir: Path) -> dict:
    """Plot class sample distributions across imbalance ratios and summarize shot regimes."""
    eda_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for ds in ("cifar10", "cifar100"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ds_summary = {}
        for ir in (1, 10, 50, 100):
            manifest_path = splits_dir / f"{ds}_ir{ir}_seed42.json"
            if not manifest_path.is_file():
                continue
            manifest = load_split_manifest(manifest_path)
            counts = np.asarray(manifest["class_counts"], dtype=np.int64)
            ax.plot(np.arange(len(counts)), np.sort(counts)[::-1], label=f"IR={ir} (total={counts.sum()})", linewidth=2)
            ds_summary[f"IR_{ir}"] = {
                "total": int(counts.sum()),
                "max": int(counts.max()),
                "min": int(counts.min()),
                "many_gt100": int((counts > 100).sum()),
                "med_20_100": int(((counts >= 20) & (counts <= 100)).sum()),
                "few_lt20": int((counts < 20).sum()),
            }
        if ds_summary:
            ax.set_yscale("log")
            ax.set_title(f"{ds.upper()} Training Class Distribution Across Imbalance Ratios")
            ax.set_xlabel("Class Index (sorted)")
            ax.set_ylabel("Samples per Class (log scale)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(eda_dir / f"{ds}_class_distributions.png", dpi=200)
        plt.close(fig)
        summary[ds] = ds_summary

    with open(eda_dir / "dataset_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


@torch.no_grad()
def analyze_teacher_diagnostics(cfg: dict, teacher_ckpt: Path, ir: int, eda_dir: Path) -> dict:
    """Audit teacher calibration (before/after TS) and high-confidence wrong predictions."""
    device = resolve_device(cfg["hardware"]["device"])
    train_loader, val_loader, test_loader, _ = build_dataloaders(cfg, ir=ir, batch_size=256)

    ckpt = load_checkpoint(teacher_ckpt, map_location=device)
    model = build_model(
        ckpt.get("arch", "resnet34"), num_classes=int(cfg["num_classes"]), image_size=int(cfg["image_size"])
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def collect(loader):
        logits_list, labels_list = [], []
        for imgs, labels, _ in loader:
            logits_list.append(model(imgs.to(device)).cpu())
            labels_list.append(labels)
        return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)

    val_logits, val_labels = collect(val_loader)
    test_logits, test_labels = collect(test_loader)

    scaler = TemperatureScaler()
    t_cal = scaler.fit(val_logits, val_labels)

    raw_probs = F.softmax(test_logits, dim=-1).numpy()
    cal_probs = F.softmax(test_logits / t_cal, dim=-1).numpy()
    y_np = test_labels.numpy()

    preds = raw_probs.argmax(axis=1)
    max_conf = raw_probs.max(axis=1)
    wrong = preds != y_np
    high_conf_wrong = wrong & (max_conf > 0.80)

    diag = {
        "teacher_ckpt": str(teacher_ckpt),
        "T_cal": float(t_cal),
        "test_top1_acc": float((preds == y_np).mean() * 100.0),
        "raw_ece_pct": float(compute_ece(raw_probs, y_np) * 100.0),
        "cal_ece_pct": float(compute_ece(cal_probs, y_np) * 100.0),
        "raw_ace_pct": float(compute_ace(raw_probs, y_np) * 100.0),
        "cal_ace_pct": float(compute_ace(cal_probs, y_np) * 100.0),
        "total_errors": int(wrong.sum()),
        "high_conf_errors_gt0.8": int(high_conf_wrong.sum()),
        "high_conf_error_share_of_wrong_pct": float(high_conf_wrong.sum() / max(int(wrong.sum()), 1) * 100.0),
    }

    # Reliability diagram before vs. after TS
    bins = np.linspace(0.0, 1.0, 16)
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for label_name, probs in [("Raw Teacher", raw_probs), (f"TS Teacher (T={t_cal:.2f})", cal_probs)]:
        confs = probs.max(axis=1)
        accs = (probs.argmax(axis=1) == y_np).astype(np.float32)
        bin_accs, bin_confs = [], []
        for i in range(15):
            mask = (confs > bins[i]) & (confs <= bins[i + 1])
            if mask.any():
                bin_accs.append(accs[mask].mean())
                bin_confs.append(confs[mask].mean())
        ax.plot(bin_confs, bin_accs, marker="o", label=label_name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{cfg['dataset'].upper()} Teacher Reliability Diagram")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(eda_dir / f"{cfg['dataset']}_ir{ir}_teacher_reliability.png", dpi=200)
    plt.close(fig)

    out_json = eda_dir / f"{cfg['dataset']}_ir{ir}_teacher_eda.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    print(f"[EDA] Saved teacher diagnostics to {out_json}")
    return diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dataset and optional teacher EDA.")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100", "tiny_imagenet"])
    parser.add_argument("--ir", type=int, default=1)
    parser.add_argument("--teacher-ckpt", type=str, default=None, help="Optional teacher checkpoint for calibration/error EDA")
    args = parser.parse_args()

    cfg = load_config(args.base_config, ROOT / "configs" / "datasets" / f"{args.dataset}.yaml")
    eda_dir = Path(cfg["paths"]["eda_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    summary = plot_long_tail_distributions(splits_dir, eda_dir)
    print("[EDA] Dataset summary:", json.dumps(summary, indent=2))

    if args.teacher_ckpt:
        analyze_teacher_diagnostics(cfg, Path(args.teacher_ckpt), args.ir, eda_dir)


if __name__ == "__main__":
    main()
