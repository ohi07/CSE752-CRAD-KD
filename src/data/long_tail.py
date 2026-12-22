from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def compute_long_tail_counts(n_max: int, num_classes: int, imbalance_ratio: int) -> List[int]:
    """Compute exponential-decay class sample counts for a target imbalance ratio."""
    if imbalance_ratio <= 1:
        return [int(n_max)] * num_classes
    counts: List[int] = []
    for c in range(num_classes):
        val = n_max * (float(imbalance_ratio) ** (-c / float(max(num_classes - 1, 1))))
        counts.append(max(1, int(round(val))))
    return counts


def create_stratified_train_val_indices(
    targets: Sequence[int],
    num_classes: int,
    val_per_class: int,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Deterministically split training targets into stratified train and balanced val indices."""
    rng = np.random.default_rng(seed)
    targets_arr = np.asarray(targets, dtype=np.int64)
    train_indices: List[int] = []
    val_indices: List[int] = []

    for c in range(num_classes):
        cls_idx = np.where(targets_arr == c)[0]
        rng.shuffle(cls_idx)
        val_indices.extend(cls_idx[:val_per_class].tolist())
        train_indices.extend(cls_idx[val_per_class:].tolist())

    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices


def create_long_tail_indices(
    train_indices: Sequence[int],
    targets: Sequence[int],
    num_classes: int,
    imbalance_ratio: int,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Subsample D_train deterministically to form an exponential long-tail split."""
    targets_arr = np.asarray(targets, dtype=np.int64)
    per_class_pool: List[List[int]] = [[] for _ in range(num_classes)]
    for idx in train_indices:
        per_class_pool[int(targets_arr[idx])].append(int(idx))

    n_max = min(len(pool) for pool in per_class_pool)
    target_counts = compute_long_tail_counts(n_max, num_classes, imbalance_ratio)

    if imbalance_ratio <= 1:
        return list(train_indices), target_counts

    rng = np.random.default_rng(seed)
    lt_indices: List[int] = []
    actual_counts: List[int] = []
    for c in range(num_classes):
        pool = np.asarray(per_class_pool[c], dtype=np.int64)
        rng.shuffle(pool)
        k = min(target_counts[c], len(pool))
        lt_indices.extend(pool[:k].tolist())
        actual_counts.append(int(k))

    lt_indices.sort()
    return lt_indices, actual_counts


def create_symmetric_noise_targets(
    train_indices: Sequence[int],
    clean_targets: Sequence[int],
    num_classes: int,
    noise_rate: float = 0.20,
    seed: int = 42,
) -> Dict[int, int]:
    """Generate deterministic symmetric label noise mapping {dataset_idx: noisy_label}."""
    rng = np.random.default_rng(seed)
    noisy_map: Dict[int, int] = {}
    for idx in train_indices:
        y = int(clean_targets[idx])
        if rng.random() < noise_rate:
            candidates = [c for c in range(num_classes) if c != y]
            noisy_map[int(idx)] = int(rng.choice(candidates))
        else:
            noisy_map[int(idx)] = y
    return noisy_map


def save_split_manifest(manifest: Dict, path: str | Path) -> Path:
    """Persist split manifest dictionary to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out


def load_split_manifest(path: str | Path) -> Dict:
    """Load a split manifest JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
