from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torchvision

from src.data.datasets import CIFAR100PickleDataset, TinyImageNetDataset
from src.data.long_tail import (
    create_long_tail_indices,
    create_stratified_train_val_indices,
    create_symmetric_noise_targets,
    save_split_manifest,
)
from src.utils import load_config


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive safely if destination does not already contain files."""
    if not zip_path.is_file():
        print(f"[WARN] Zip not found: {zip_path}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    if any(dest_dir.iterdir()):
        print(f"[SKIP] Already extracted: {dest_dir}")
        return
    print(f"[EXTRACT] {zip_path} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """Extract a tar archive safely if destination does not already exist."""
    if not tar_path.is_file():
        print(f"[WARN] Tar not found: {tar_path}")
        return
    target_check = dest_dir / "CIFAR-10-C" / "labels.npy"
    if target_check.is_file():
        print(f"[SKIP] Already extracted: {dest_dir / 'CIFAR-10-C'}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {tar_path} -> {dest_dir}")
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(dest_dir)


def build_manifests_for_dataset(
    dataset_name: str,
    targets,
    num_classes: int,
    val_size: int,
    imbalance_ratios,
    splits_dir: Path,
) -> None:
    """Generate deterministic train/val, long-tail, and 20% noisy-label manifests."""
    val_per_class = val_size // num_classes
    full_train_idx, val_idx = create_stratified_train_val_indices(
        targets, num_classes=num_classes, val_per_class=val_per_class, seed=42
    )

    for ir in imbalance_ratios:
        train_idx, counts = create_long_tail_indices(
            full_train_idx, targets, num_classes=num_classes, imbalance_ratio=ir, seed=42
        )
        manifest = {
            "dataset": dataset_name,
            "imbalance_ratio": int(ir),
            "num_classes": num_classes,
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "class_counts": counts,
            "train_indices": train_idx,
            "val_indices": val_idx,
        }
        out_path = splits_dir / f"{dataset_name}_ir{ir}_seed42.json"
        save_split_manifest(manifest, out_path)
        print(f"[SPLIT] Saved {out_path} (train={len(train_idx)}, val={len(val_idx)}, min_cls={min(counts)}, max_cls={max(counts)})")

    if dataset_name in ("cifar10", "cifar100"):
        noisy_map = create_symmetric_noise_targets(
            full_train_idx, targets, num_classes=num_classes, noise_rate=0.20, seed=42
        )
        noise_path = splits_dir / f"{dataset_name}_ir1_noise20_seed42.json"
        save_split_manifest(
            {
                "dataset": dataset_name,
                "noise_rate": 0.20,
                "seed": 42,
                "noisy_labels": {str(k): v for k, v in noisy_map.items()},
            },
            noise_path,
        )
        print(f"[NOISE] Saved 20% noisy-label manifest to {noise_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets and deterministic splits.")
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--skip-cifar-c", action="store_true", help="Skip extracting CIFAR-10-C.tar")
    parser.add_argument("--skip-tiny-imagenet", action="store_true", help="Skip extracting Tiny_ImageNet.zip")
    args = parser.parse_args()

    cfg = load_config(args.base_config)
    raw_dir = Path(cfg["paths"]["dataset_raw_dir"])
    extracted_dir = Path(cfg["paths"]["dataset_extracted_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    # 1. CIFAR-10 (Option A: official cifar-10-python with 10,000 labeled test images)
    c10_dir = extracted_dir / "cifar10"
    c10_dir.mkdir(parents=True, exist_ok=True)
    print(f"[CIFAR-10] Ensuring standard cifar-10-python in {c10_dir}")
    c10_train = torchvision.datasets.CIFAR10(root=str(c10_dir), train=True, download=True)
    if len(c10_train) != 50000:
        raise ValueError("Incomplete CIFAR-10 training set")
    c10_cfg = load_config(args.base_config, ROOT / "configs" / "datasets" / "cifar10.yaml")
    build_manifests_for_dataset(
        "cifar10", c10_train.targets, c10_cfg["num_classes"], c10_cfg["val_size"], c10_cfg["imbalance_ratios"], splits_dir
    )

    # 2. CIFAR-100 (extract local CIFAR100.zip)
    c100_dir = extracted_dir / "cifar100"
    safe_extract_zip(raw_dir / "CIFAR100.zip", c100_dir)
    c100_train = CIFAR100PickleDataset(c100_dir, train=True)
    if len(c100_train) != 50000 or len(CIFAR100PickleDataset(c100_dir, train=False)) != 10000:
        raise ValueError("Incomplete CIFAR-100 archive")
    c100_cfg = load_config(args.base_config, ROOT / "configs" / "datasets" / "cifar100.yaml")
    build_manifests_for_dataset(
        "cifar100", c100_train.targets, c100_cfg["num_classes"], c100_cfg["val_size"], c100_cfg["imbalance_ratios"], splits_dir
    )

    # 3. CIFAR-10-C
    if not args.skip_cifar_c:
        safe_extract_tar(raw_dir / "CIFAR-10-C.tar", extracted_dir)

    # 4. Tiny-ImageNet-200
    if not args.skip_tiny_imagenet:
        tiny_dir = extracted_dir / "tiny_imagenet"
        safe_extract_zip(raw_dir / "Tiny_ImageNet.zip", tiny_dir)
        if (tiny_dir / "wnids.txt").is_file() or (tiny_dir / "tiny-imagenet-200" / "wnids.txt").is_file():
            tiny_train = TinyImageNetDataset(tiny_dir, split="train")
            tiny_cfg = load_config(args.base_config, ROOT / "configs" / "datasets" / "tiny_imagenet.yaml")
            build_manifests_for_dataset(
                "tiny_imagenet",
                tiny_train.targets,
                tiny_cfg["num_classes"],
                tiny_cfg["val_size"],
                tiny_cfg["imbalance_ratios"],
                splits_dir,
            )


if __name__ == "__main__":
    main()
