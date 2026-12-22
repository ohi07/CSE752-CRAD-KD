from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import f1_score


def compute_classification_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    train_class_counts: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Top-1, Macro-F1, Worst-Class, Bottom-20%, and Many/Medium/Few accuracy (%)."""
    preds = np.asarray(preds, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)

    top1 = float((preds == labels).mean() * 100.0)
    macro_f1 = float(f1_score(labels, preds, labels=list(range(num_classes)), average="macro", zero_division=0) * 100.0)

    per_class_acc = np.zeros(num_classes, dtype=np.float64)
    present_mask = np.zeros(num_classes, dtype=bool)
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            per_class_acc[c] = float((preds[mask] == labels[mask]).mean() * 100.0)
            present_mask[c] = True

    valid_accs = per_class_acc[present_mask]
    worst_class = float(valid_accs.min()) if len(valid_accs) > 0 else 0.0
    k_bottom = max(1, int(round(0.20 * len(valid_accs))))
    bottom_20 = float(np.sort(valid_accs)[:k_bottom].mean()) if len(valid_accs) > 0 else 0.0

    results = {
        "top1_acc": top1,
        "macro_f1": macro_f1,
        "worst_class_acc": worst_class,
        "bottom20_acc": bottom_20,
    }

    if train_class_counts is not None:
        counts = np.asarray(train_class_counts, dtype=np.int64)
        for name, mask in [
            ("many_shot_acc", (counts > 100) & present_mask),
            ("med_shot_acc", (counts >= 20) & (counts <= 100) & present_mask),
            ("few_shot_acc", (counts < 20) & present_mask),
        ]:
            if mask.any():
                results[name] = float(per_class_acc[mask].mean())

    return results


def compute_error_propagation_accuracy(
    student_preds: np.ndarray,
    teacher_probs: np.ndarray,
    labels: np.ndarray,
    conf_threshold: float = 0.80,
) -> Dict[str, float]:
    """Measure student accuracy on subsets where the teacher is wrong (and high-conf wrong)."""
    t_preds = teacher_probs.argmax(axis=1)
    t_conf = teacher_probs.max(axis=1)

    wrong_mask = t_preds != labels
    high_conf_wrong = wrong_mask & (t_conf > conf_threshold)
    agree_pct = float((student_preds == t_preds).mean() * 100.0)

    out = {
        "teacher_student_agreement_pct": agree_pct,
        "student_acc_on_teacher_wrong_pct": float((student_preds[wrong_mask] == labels[wrong_mask]).mean() * 100.0)
        if wrong_mask.any()
        else 100.0,
        "student_acc_on_teacher_high_conf_wrong_pct": float(
            (student_preds[high_conf_wrong] == labels[high_conf_wrong]).mean() * 100.0
        )
        if high_conf_wrong.any()
        else 100.0,
        "teacher_wrong_count": int(wrong_mask.sum()),
        "teacher_high_conf_wrong_count": int(high_conf_wrong.sum()),
    }
    return out
