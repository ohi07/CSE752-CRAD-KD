from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .class_reliability import compute_tail_compensation


class EMAPrototypeTracker(nn.Module):
    """Training-time EMA class prototype & competence tracker (zero validation leakage under IR > 1)."""

    def __init__(
        self,
        num_classes: int,
        feature_dim: int,
        momentum: float = 0.9,
        tau_p: float = 0.5,
        delta_0: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.momentum = momentum
        self.tau_p = tau_p
        self.delta_0 = delta_0

        self.register_buffer("prototypes", torch.zeros(num_classes, feature_dim, dtype=torch.float32))
        self.register_buffer("proto_initialized", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("class_ema_acc", torch.full((num_classes,), 0.5, dtype=torch.float32))

    @torch.no_grad()
    def update(
        self,
        teacher_feats: torch.Tensor,
        teacher_probs: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        """Update EMA class prototypes and per-class teacher accuracy from reliable batch samples."""
        feats_norm = F.normalize(teacher_feats.detach().float(), dim=-1)
        preds = teacher_probs.detach().argmax(dim=-1)
        correct_mask = preds == labels

        for c in labels.unique():
            c_int = int(c.item())
            cls_mask = labels == c
            cls_acc = correct_mask[cls_mask].float().mean()
            self.class_ema_acc[c_int] = self.momentum * self.class_ema_acc[c_int] + (1.0 - self.momentum) * cls_acc

            # Update prototype preferably with correctly predicted samples, fallback to all class samples
            use_mask = cls_mask & correct_mask
            if not use_mask.any():
                use_mask = cls_mask

            batch_mean = F.normalize(feats_norm[use_mask].mean(dim=0), dim=-1)
            if not bool(self.proto_initialized[c_int].item()):
                self.prototypes[c_int] = batch_mean
                self.proto_initialized[c_int] = True
            else:
                updated = self.momentum * self.prototypes[c_int] + (1.0 - self.momentum) * batch_mean
                self.prototypes[c_int] = F.normalize(updated, dim=-1)

    @torch.no_grad()
    def compute_signals(
        self,
        teacher_feats: torch.Tensor,
        teacher_probs: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (r_c_ema, m_c_ema, proto_align_i, entropy_certainty_i)."""
        feats_norm = F.normalize(teacher_feats.detach().float(), dim=-1)
        probs = teacher_probs.detach().float().clamp(min=1e-8)

        # Normalized Shannon entropy certainty u_i in [0, 1]
        entropy = -(probs * torch.log(probs)).sum(dim=-1)
        u_i = torch.clamp(1.0 - entropy / math.log(max(self.num_classes, 2)), min=0.0, max=1.0)

        # Radial prototype proximity s_i = exp(-||e_i^T - p_{y_i}||_2 / tau_p)
        target_protos = self.prototypes[labels]
        init_mask = self.proto_initialized[labels]
        dist = torch.norm(feats_norm - target_protos, p=2, dim=-1)
        s_proto = torch.exp(-dist / max(self.tau_p, 1e-4))
        s_proto = torch.where(init_mask, s_proto, torch.ones_like(s_proto))

        m_c = compute_tail_compensation(self.class_ema_acc, delta_0=self.delta_0)
        return self.class_ema_acc, m_c, s_proto, u_i
