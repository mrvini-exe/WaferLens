"""Energy-based open-set detection and its metrics.

Every score here follows one convention: higher means more likely unknown.
"""

from __future__ import annotations

import numpy as np
import torch


def energy_score(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """``-T log sum_k exp(z_k / T)`` per row.

    Unlike max-softmax, this keeps the overall size of the logits, which tends
    to be small when no class matches well.
    """
    return -temperature * torch.logsumexp(logits / temperature, dim=1)


def max_softmax_score(logits: torch.Tensor) -> torch.Tensor:
    """Baseline score: ``1 - max softmax probability``."""
    return 1.0 - logits.softmax(dim=1).amax(dim=1)


def msp_score(logits: torch.Tensor) -> np.ndarray:
    """``max_softmax_score`` as the summed probability of all other classes.

    ``1 - max`` rounds to 0 for very confident wafers, which would tie them.
    """
    logits = logits.double()
    top = logits.argmax(1, keepdim=True)
    rest = logits.scatter(1, top, -torch.inf)
    return (rest.logsumexp(1) - logits.logsumexp(1)).exp().numpy()


def energy_threshold(known: np.ndarray, keep: float = 0.95) -> float:
    """Threshold that accepts a share ``keep`` of known wafers."""
    return float(np.quantile(known, keep))


def auroc(known: np.ndarray, unknown: np.ndarray) -> float:
    """Chance that a random unknown wafer scores above a random known one.

    Ties count one half.
    """
    ordered = np.sort(known)
    below = np.searchsorted(ordered, unknown, side="left")
    below_or_equal = np.searchsorted(ordered, unknown, side="right")
    return float((below + below_or_equal).mean() / (2 * len(ordered)))


def fpr_at_id_tpr(known: np.ndarray, unknown: np.ndarray, tpr: float = 0.95) -> float:
    """Share of unknown wafers accepted when ``tpr`` of known ones are."""
    return float((unknown <= energy_threshold(known, tpr)).mean())
