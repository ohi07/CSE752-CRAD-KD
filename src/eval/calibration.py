from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) using M equal-width confidence bins."""
    confs = probs.max(axis=1)
    accs = (probs.argmax(axis=1) == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        if i == 0:
            mask = (confs >= bins[i]) & (confs <= bins[i + 1])
        else:
            mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def compute_over_under_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    """Separate overconfident (conf > acc) and underconfident (acc > conf) ECE."""
    confs = probs.max(axis=1)
    accs = (probs.argmax(axis=1) == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece_over = 0.0
    ece_under = 0.0
    n = len(labels)
    for i in range(n_bins):
        mask = (confs >= bins[i]) & (confs <= bins[i + 1]) if i == 0 else (confs > bins[i]) & (confs <= bins[i + 1])
        if mask.any():
            diff = confs[mask].mean() - accs[mask].mean()
            w = mask.sum() / n
            if diff > 0:
                ece_over += w * diff
            else:
                ece_under += w * (-diff)
    return float(ece_over), float(ece_under)


def compute_ace(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Adaptive Calibration Error (ACE) using equal-mass confidence bins."""
    confs = probs.max(axis=1)
    accs = (probs.argmax(axis=1) == labels).astype(np.float64)

    order = np.argsort(confs)
    confs_sorted = confs[order]
    accs_sorted = accs[order]
    splits = np.array_split(np.arange(len(labels)), n_bins)

    ace = 0.0
    n = len(labels)
    for idx in splits:
        if len(idx) > 0:
            ace += (len(idx) / n) * abs(accs_sorted[idx].mean() - confs_sorted[idx].mean())
    return float(ace)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean Negative Log-Likelihood."""
    p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p_true).mean())
