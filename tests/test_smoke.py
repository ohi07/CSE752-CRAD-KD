from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import EMAPrototypeTracker, TemperatureScaler, compute_class_competence
from src.data.long_tail import compute_long_tail_counts, create_long_tail_indices, create_stratified_train_val_indices
from src.eval import (
    compute_ace,
    compute_classification_metrics,
    compute_ece,
    compute_error_propagation_accuracy,
    compute_nll,
    compute_over_under_ece,
)
from src.losses import BaselineDistillationLoss, CRADKDLoss
from src.models import build_model
from src.optim import backward_with_gcr
from src.utils import load_config


def test_models_forward_and_params():
    x32 = torch.randn(4, 3, 32, 32)
    x64 = torch.randn(4, 3, 64, 64)

    t32 = build_model("resnet34", num_classes=100, image_size=32)
    f_t, l_t = t32(x32, return_features=True)
    assert f_t.shape == (4, 512) and l_t.shape == (4, 100)
    assert 20.0 <= sum(p.numel() for p in t32.parameters()) / 1e6 <= 23.0

    m32 = build_model("mobilenetv2", num_classes=100, image_size=32)
    f_m, l_m = m32(x32, return_features=True)
    assert f_m.shape == (4, 1280) and l_m.shape == (4, 100)
    assert 2.0 <= sum(p.numel() for p in m32.parameters()) / 1e6 <= 2.6

    s32 = build_model("shufflenetv2", num_classes=100, image_size=32)
    f_s, l_s = s32(x32, return_features=True)
    assert f_s.shape == (4, 1024) and l_s.shape == (4, 100)

    t64 = build_model("resnet34", num_classes=200, image_size=64)
    m64 = build_model("mobilenetv2", num_classes=200, image_size=64)
    assert t64(x64).shape == (4, 200)
    assert m64(x64).shape == (4, 200)


def test_long_tail_splits():
    targets = [c for c in range(10) for _ in range(100)]
    train_idx, val_idx = create_stratified_train_val_indices(targets, num_classes=10, val_per_class=10, seed=42)
    assert len(val_idx) == 100 and len(train_idx) == 900
    lt_idx, counts = create_long_tail_indices(train_idx, targets, num_classes=10, imbalance_ratio=10, seed=42)
    assert counts[0] == 90 and counts[-1] == 9
    assert len(lt_idx) == sum(counts)
    assert compute_long_tail_counts(450, 100, 100)[0] == 450


def test_calibration_and_prototypes():
    val_logits = torch.randn(50, 10)
    val_labels = torch.randint(0, 10, (50,))
    scaler = TemperatureScaler()
    t_cal = scaler.fit(val_logits, val_labels)
    assert 0.5 <= t_cal <= 10.0

    r_c, m_c = compute_class_competence(val_logits, val_labels, num_classes=10, t_cal=t_cal)
    assert r_c.shape == (10,) and m_c.shape == (10,)
    assert torch.all((r_c >= 0.0) & (r_c <= 1.0))

    tracker = EMAPrototypeTracker(num_classes=10, feature_dim=512)
    feats = torch.randn(8, 512)
    probs = torch.softmax(torch.randn(8, 10), dim=-1)
    labels = torch.randint(0, 10, (8,))
    tracker.update(feats, probs, labels)
    r_ema, m_ema, s_proto, u_i = tracker.compute_signals(feats, probs, labels)
    assert r_ema.shape == (10,) and m_ema.shape == (10,)
    assert s_proto.shape == (8,) and u_i.shape == (8,)


def test_all_baselines_and_crad_kd_with_gcr():
    base = ROOT / "configs" / "base.yaml"
    ds = ROOT / "configs" / "datasets" / "cifar10.yaml"
    x = torch.randn(8, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)

    teacher = build_model("resnet34", num_classes=10, image_size=32).eval()
    with torch.no_grad():
        feats_t, logits_t = teacher(x, return_features=True)

    r_c = torch.full((10,), 0.8)
    m_c = torch.ones(10)
    counts = torch.full((10,), 100.0)

    methods = [
        "ce_scratch",
        "vanilla_kd",
        "cwtm_kd",
        "entropy_kd",
        "kd_ts",
        "dkd",
        "lskd",
        "ltkd",
        "sekb_single",
        "rwkd_naive",
    ]
    for method in methods:
        cfg = load_config(base, ds, ROOT / "configs" / "methods" / f"{method}.yaml")
        student = build_model("mobilenetv2", num_classes=10, image_size=32)
        crit = BaselineDistillationLoss(cfg, class_counts=counts)
        logits_s = student(x)
        w_ce, w_kd, _ = crit(logits_s, labels, logits_t=logits_t, t_cal=1.2, r_c=r_c)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        backward_with_gcr(w_ce, w_kd, student, scaler, use_gcr=False)
        for p in student.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

    for rel_mode in ("val_competence", "ema_prototype", "hybrid"):
        cfg = load_config(
            base,
            ds,
            ROOT / "configs" / "methods" / "crad_kd.yaml",
            overrides={"reliability_mode": rel_mode},
        )
        student = build_model("mobilenetv2", num_classes=10, image_size=32)
        crit = CRADKDLoss(cfg, ir=50 if rel_mode == "ema_prototype" else 1, teacher_feat_dim=512)
        logits_s = student(x)
        w_ce, w_kd, diag = crit(
            logits_s=logits_s,
            labels=labels,
            logits_t=logits_t,
            feats_t=feats_t,
            t_cal=1.25,
            r_c_val=r_c,
            m_c_val=m_c,
        )
        assert np.isfinite(diag["ce"]) and np.isfinite(diag["kd"])
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        gcr_out = backward_with_gcr(w_ce, w_kd, student, scaler, use_gcr=True)
        assert -1.01 <= gcr_out["cosine_sim"] <= 1.01
        for p in student.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_metrics_functions():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(10), size=100)
    labels = rng.integers(0, 10, size=100)
    preds = probs.argmax(axis=1)
    m = compute_classification_metrics(preds, labels, num_classes=10, train_class_counts=np.array([200]*4 + [50]*3 + [10]*3))
    assert "many_shot_acc" in m and "med_shot_acc" in m and "few_shot_acc" in m
    assert 0.0 <= compute_ece(probs, labels) <= 1.0
    assert 0.0 <= compute_ace(probs, labels) <= 1.0
    eo, eu = compute_over_under_ece(probs, labels)
    assert eo >= 0.0 and eu >= 0.0
    assert compute_nll(probs, labels) >= 0.0
    ep = compute_error_propagation_accuracy(preds, probs, labels)
    assert "student_acc_on_teacher_high_conf_wrong_pct" in ep


if __name__ == "__main__":
    test_models_forward_and_params()
    test_long_tail_splits()
    test_calibration_and_prototypes()
    test_all_baselines_and_crad_kd_with_gcr()
    test_metrics_functions()
    print("ALL_SMOKE_TESTS_PASSED")
