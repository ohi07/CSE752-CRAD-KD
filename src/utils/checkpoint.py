from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def get_teacher_dir(
    checkpoints_root: str | Path,
    dataset: str,
    ir: int,
    teacher_arch: str,
    quality: str,
    seed: int = 42,
) -> Path:
    """Canonical directory for a teacher checkpoint and calibration profile."""
    return Path(checkpoints_root) / "teachers" / f"{dataset}_ir{ir}" / f"{teacher_arch}_{quality}_seed{seed}"


def get_student_dir(
    checkpoints_root: str | Path,
    dataset: str,
    ir: int,
    teacher_quality: str,
    student_arch: str,
    method: str,
    seed: int,
    tag: Optional[str] = None,
) -> Path:
    """Canonical directory for a student checkpoint."""
    suffix = f"_{tag}" if tag else ""
    return (
        Path(checkpoints_root)
        / "students"
        / f"{dataset}_ir{ir}_t-{teacher_quality}"
        / f"{student_arch}_{method}{suffix}_seed{seed}"
    )


def save_checkpoint(state: Dict[str, Any], path: str | Path) -> Path:
    """Save model/optimizer state dictionary cleanly."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp = out_path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(out_path)
    return out_path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """Load a checkpoint safely."""
    return torch.load(path, map_location=map_location, weights_only=False)
