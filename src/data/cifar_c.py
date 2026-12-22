from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

CORRUPTION_TYPES: Tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
    "speckle_noise",
    "gaussian_blur",
    "spatter",
    "saturate",
)


class CIFAR10CDataset(Dataset):
    """CIFAR-10-C dataset slice for a given corruption type and severity (1..5)."""

    def __init__(
        self,
        root: str | Path,
        corruption: str,
        severity: int = 1,
        mean: Sequence[float] = (0.4914, 0.4822, 0.4465),
        std: Sequence[float] = (0.2023, 0.1994, 0.2010),
    ) -> None:
        assert 1 <= severity <= 5, "Severity must be between 1 and 5."
        root_path = Path(root)
        if (root_path / "CIFAR-10-C").is_dir():
            root_path = root_path / "CIFAR-10-C"

        images_all = np.load(root_path / f"{corruption}.npy", mmap_mode="r")
        labels_all = np.load(root_path / "labels.npy", mmap_mode="r")

        start = (severity - 1) * 10000
        end = severity * 10000
        self.images = np.array(images_all[start:end])
        self.labels = np.array(labels_all[start:end], dtype=np.int64)
        self.transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        img = Image.fromarray(self.images[idx])
        return self.transform(img), int(self.labels[idx]), int(idx)


def build_cifar10c_loader(
    cfg: Dict,
    corruption: str,
    severity: int,
    batch_size: int = 256,
) -> DataLoader:
    """Create a DataLoader for a single CIFAR-10-C corruption and severity level."""
    ds = CIFAR10CDataset(
        root=cfg["cifar_c_dir"],
        corruption=corruption,
        severity=severity,
        mean=cfg["mean"],
        std=cfg["std"],
    )
    hw = cfg["hardware"]
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(hw.get("num_workers", 4)),
        pin_memory=bool(hw.get("pin_memory", True)) and torch.cuda.is_available(),
    )
