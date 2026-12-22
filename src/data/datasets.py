from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T

from .long_tail import (
    create_long_tail_indices,
    create_stratified_train_val_indices,
    load_split_manifest,
)


class IndexedDataset(Dataset):
    """Wrap any base dataset (returning img, label) to also expose sample index and optional label overrides."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: Optional[Sequence[int]] = None,
        label_override: Optional[Dict[int, int]] = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices) if indices is not None else list(range(len(base_dataset)))
        self.label_override = label_override

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, int, int]:
        orig_idx = self.indices[item]
        img, label = self.base_dataset[orig_idx]
        if self.label_override is not None and orig_idx in self.label_override:
            label = self.label_override[orig_idx]
        return img, int(label), int(orig_idx)


class CIFAR100PickleDataset(Dataset):
    """Load extracted CIFAR-100 Python pickle batches directly (offline compatible)."""

    def __init__(self, root: str | Path, train: bool = True, transform=None) -> None:
        self.root = Path(root)
        self.train = train
        self.transform = transform

        # Handle both extracted/cifar100/train and extracted/cifar100/cifar-100-python/train
        if (self.root / "cifar-100-python").is_dir():
            data_dir = self.root / "cifar-100-python"
        else:
            data_dir = self.root

        filename = "train" if train else "test"
        with open(data_dir / filename, "rb") as f:
            entry = pickle.load(f, encoding="latin1")

        raw_data = entry["data"]
        self.data = raw_data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.targets: List[int] = list(entry["fine_labels"])

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.fromarray(self.data[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[idx])


class TinyImageNetDataset(Dataset):
    """Tiny-ImageNet-200 loader supporting train folders and val_annotations.txt."""

    def __init__(self, root: str | Path, split: str = "train", transform=None) -> None:
        self.root = Path(root)
        if (self.root / "tiny-imagenet-200").is_dir():
            self.root = self.root / "tiny-imagenet-200"
        self.split = split
        self.transform = transform

        wnids_path = self.root / "wnids.txt"
        with open(wnids_path, "r", encoding="utf-8") as f:
            self.wnids = [line.strip() for line in f if line.strip()]
        self.wnid_to_idx = {wnid: i for i, wnid in enumerate(self.wnids)}

        self.samples: List[Tuple[Path, int]] = []
        if split == "train":
            train_dir = self.root / "train"
            for wnid in self.wnids:
                cls_idx = self.wnid_to_idx[wnid]
                img_dir = train_dir / wnid / "images"
                if not img_dir.is_dir():
                    img_dir = train_dir / wnid
                for img_path in sorted(img_dir.glob("*.JPEG")):
                    self.samples.append((img_path, cls_idx))
        elif split == "val":
            val_dir = self.root / "val"
            ann_path = val_dir / "val_annotations.txt"
            if ann_path.is_file():
                with open(ann_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split("\t")
                        if len(parts) >= 2:
                            fname, wnid = parts[0], parts[1]
                            self.samples.append((val_dir / "images" / fname, self.wnid_to_idx[wnid]))
            else:
                for wnid in self.wnids:
                    cls_idx = self.wnid_to_idx[wnid]
                    for img_path in sorted((val_dir / wnid).glob("*.JPEG")):
                        self.samples.append((img_path, cls_idx))
        else:
            raise ValueError(f"Unsupported Tiny-ImageNet split: {split}")

        self.targets: List[int] = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_transforms(dataset_name: str, image_size: int, mean: Sequence[float], std: Sequence[float]):
    """Construct standard train and eval transforms."""
    if dataset_name in ("cifar10", "cifar100"):
        train_tf = T.Compose(
            [
                T.RandomCrop(image_size, padding=4),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
    elif dataset_name == "tiny_imagenet":
        train_tf = T.Compose(
            [
                T.RandomCrop(image_size, padding=8),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    return train_tf, eval_tf


def _load_base_datasets(cfg: Dict, train_tf, eval_tf):
    """Instantiate underlying train/val-pool and test datasets."""
    name = cfg["dataset"]
    extracted_dir = Path(cfg["paths"]["dataset_extracted_dir"])

    if name == "cifar10":
        c10_root = extracted_dir / "cifar10"
        c10_root.mkdir(parents=True, exist_ok=True)
        # Option A: standard cifar-10-python with official 10,000 labeled test set
        train_base = torchvision.datasets.CIFAR10(root=str(c10_root), train=True, download=True, transform=train_tf)
        val_base = torchvision.datasets.CIFAR10(root=str(c10_root), train=True, download=False, transform=eval_tf)
        test_base = torchvision.datasets.CIFAR10(root=str(c10_root), train=False, download=False, transform=eval_tf)
        return train_base, val_base, test_base

    if name == "cifar100":
        c100_root = extracted_dir / "cifar100"
        if (c100_root / "train").is_file() or (c100_root / "cifar-100-python" / "train").is_file():
            train_base = CIFAR100PickleDataset(c100_root, train=True, transform=train_tf)
            val_base = CIFAR100PickleDataset(c100_root, train=True, transform=eval_tf)
            test_base = CIFAR100PickleDataset(c100_root, train=False, transform=eval_tf)
        else:
            c100_root.mkdir(parents=True, exist_ok=True)
            train_base = torchvision.datasets.CIFAR100(root=str(c100_root), train=True, download=True, transform=train_tf)
            val_base = torchvision.datasets.CIFAR100(root=str(c100_root), train=True, download=False, transform=eval_tf)
            test_base = torchvision.datasets.CIFAR100(root=str(c100_root), train=False, download=False, transform=eval_tf)
        return train_base, val_base, test_base

    if name == "tiny_imagenet":
        tiny_root = extracted_dir / "tiny_imagenet"
        train_base = TinyImageNetDataset(tiny_root, split="train", transform=train_tf)
        val_base = TinyImageNetDataset(tiny_root, split="train", transform=eval_tf)
        test_base = TinyImageNetDataset(tiny_root, split="val", transform=eval_tf)
        return train_base, val_base, test_base

    raise ValueError(f"Unsupported dataset: {name}")


def build_dataloaders(
    cfg: Dict,
    ir: int = 1,
    batch_size: int = 128,
    noisy_teacher_rate: float = 0.0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """Build train, validation, and test dataloaders with deterministic splits."""
    name = cfg["dataset"]
    num_classes = int(cfg["num_classes"])
    train_tf, eval_tf = build_transforms(name, int(cfg["image_size"]), cfg["mean"], cfg["std"])
    train_base, val_base, test_base = _load_base_datasets(cfg, train_tf, eval_tf)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    manifest_path = splits_dir / f"{name}_ir{ir}_seed42.json"

    if manifest_path.is_file():
        manifest = load_split_manifest(manifest_path)
        train_indices = manifest["train_indices"]
        val_indices = manifest["val_indices"]
        class_counts = manifest["class_counts"]
    else:
        val_per_class = int(cfg["val_size"]) // num_classes
        full_train_idx, val_indices = create_stratified_train_val_indices(
            train_base.targets, num_classes, val_per_class, seed=42
        )
        train_indices, class_counts = create_long_tail_indices(
            full_train_idx, train_base.targets, num_classes, imbalance_ratio=ir, seed=42
        )
        manifest = {
            "dataset": name,
            "imbalance_ratio": ir,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "class_counts": class_counts,
        }

    label_override: Optional[Dict[int, int]] = None
    if noisy_teacher_rate > 0.0:
        noise_pct = int(round(noisy_teacher_rate * 100))
        noise_path = splits_dir / f"{name}_ir{ir}_noise{noise_pct}_seed42.json"
        if noise_path.is_file():
            raw_map = load_split_manifest(noise_path)["noisy_labels"]
            label_override = {int(k): int(v) for k, v in raw_map.items()}
        else:
            from .long_tail import create_symmetric_noise_targets

            label_override = create_symmetric_noise_targets(
                train_indices, train_base.targets, num_classes, noise_rate=noisy_teacher_rate, seed=42
            )

    train_ds = IndexedDataset(train_base, train_indices, label_override=label_override)
    val_ds = IndexedDataset(val_base, val_indices)
    test_ds = IndexedDataset(test_base)

    hw = cfg["hardware"]
    num_workers = int(hw.get("num_workers", 4))
    pin_memory = bool(hw.get("pin_memory", True)) and torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    meta = {
        "class_counts": np.asarray(class_counts, dtype=np.int64),
        "clean_train_targets": np.asarray([train_base.targets[i] for i in train_indices], dtype=np.int64),
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "num_test": len(test_ds),
    }
    return train_loader, val_loader, test_loader, meta
