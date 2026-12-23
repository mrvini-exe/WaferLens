"""Class-weighted focal loss for heavy class imbalance."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def effective_number_weights(counts: torch.Tensor, beta: float = 0.999) -> torch.Tensor:
    """Class weights ``(1 - beta) / (1 - beta^n)``, scaled to mean 1.

    Weights level off once a class has more than about ``1 / (1 - beta)``
    samples, which is gentler than ``1 / n``.
    """
    if (counts == 0).any():
        raise ValueError(f"Some classes have no training wafers: counts={counts.tolist()}")
    weights = (1.0 - beta) / (1.0 - torch.pow(beta, counts.double()))
    return (weights / weights.mean()).float()


class FocalLoss(nn.Module):
    """``-a_y (1 - p_y)^gamma log p_y``, averaged by total class weight.

    With ``gamma = 0`` this is exactly ``F.cross_entropy(..., weight=a)``.
    """

    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Work from log-softmax: log(softmax(x)) underflows to -inf.
        log_p = F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).squeeze(1)
        weights = self.class_weights[target]
        focal = (1.0 - log_p.exp()).pow(self.gamma)
        return -(weights * focal * log_p).sum() / weights.sum()
