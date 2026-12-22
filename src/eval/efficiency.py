from __future__ import annotations

import time
from typing import Dict

import torch
import torch.nn as nn

try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None


@torch.no_grad()
def _measure_latency(model: nn.Module, dummy_input: torch.Tensor, warmup: int = 20, iters: int = 100) -> float:
    """Measure mean forward latency in milliseconds per image."""
    device = dummy_input.device
    bsz = dummy_input.size(0)
    for _ in range(warmup):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / (iters * bsz)


def profile_model_efficiency(model: nn.Module, image_size: int = 32, device: torch.device | str = "cpu") -> Dict[str, float]:
    """Profile parameters (M), FLOPs (M), and batch=1/batch=64 inference latency."""
    device = torch.device(device)
    model_eval = model.to(device).eval()

    params_m = sum(p.numel() for p in model_eval.parameters()) / 1e6
    dummy_1 = torch.randn(1, 3, image_size, image_size, device=device)

    flops_m = -1.0
    if thop_profile is not None:
        macs, _ = thop_profile(model_eval, inputs=(dummy_1,), verbose=False)
        flops_m = float(macs) / 1e6

    lat_b1 = _measure_latency(model_eval, dummy_1, warmup=10, iters=50)
    dummy_64 = torch.randn(64, 3, image_size, image_size, device=device)
    lat_b64 = _measure_latency(model_eval, dummy_64, warmup=10, iters=30)

    return {
        "params_m": float(params_m),
        "macs_m": float(flops_m),
        f"{device.type}_latency_b1_ms_per_img": float(lat_b1),
        f"{device.type}_latency_b64_ms_per_img": float(lat_b64),
    }
