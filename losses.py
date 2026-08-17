from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()

        ce_loss = F.nll_loss(log_probs, targets, weight=self.alpha, reduction="none")
        focal_factor = (1.0 - pt).pow(self.gamma)
        loss = focal_factor * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_criterion(cfg: dict[str, Any], class_weights: torch.Tensor | None = None) -> nn.Module:
    loss_name = cfg.get("loss_name", "cross_entropy").lower()

    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights)

    if loss_name == "focal":
        return FocalLoss(
            alpha=class_weights if cfg.get("focal_use_alpha", True) else None,
            gamma=float(cfg.get("focal_gamma", 2.0)),
            reduction=cfg.get("focal_reduction", "mean"),
        )

    raise ValueError(f"Unsupported loss_name: {loss_name}")
