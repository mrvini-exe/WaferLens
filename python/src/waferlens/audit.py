"""Shortcut audit: does the model read patterns, or something easier?

Two edits are made to each wafer before it is resized:

* shuffle: failing dies move to random positions. Shape and failure count stay.
* mask only: every die passes. Only the wafer outline and grid size stay.

A model that uses position must stop recognising spatial classes in both cases.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from waferlens.constants import CLASS_TO_INDEX, DIE_NONE, DIE_PASS, KNOWN_CLASSES

SPATIAL_CLASSES = ("Center", "Edge-Loc", "Edge-Ring", "Loc", "Scratch")
# Defined by failure density, so shuffling should not change them. If they
# collapse too, shuffled wafers are merely strange inputs and the audit is void.
CONTROL_CLASSES = ("Random", "Near-full")


def shuffle_dies(wafer: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute die results among the positions that hold a die."""
    out = wafer.copy()
    present = wafer != DIE_NONE
    out[present] = rng.permutation(wafer[present])
    return out


def mask_only(wafer: np.ndarray) -> np.ndarray:
    """Turn every die into a pass, keeping the outline."""
    return np.where(wafer != DIE_NONE, DIE_PASS, DIE_NONE).astype(wafer.dtype)


def shortcut_audit(
    predict: Callable[[Sequence[np.ndarray]], np.ndarray],
    wafers: Sequence[np.ndarray],
    labels: np.ndarray,
    seed: int,
) -> dict:
    """Compare recall on original, shuffled and mask-only wafers.

    ``predict`` maps native wafer maps to class indices. Retention is shuffled
    recall over original recall: near 1 on spatial classes means a shortcut.
    """
    rng = np.random.default_rng(seed)
    pred = {
        "recall": predict(wafers),
        "shuffled_recall": predict([shuffle_dies(w, rng) for w in wafers]),
        "mask_only_recall": predict([mask_only(w) for w in wafers]),
    }
    per_class = {}
    for name in KNOWN_CLASSES:
        index = CLASS_TO_INDEX[name]
        rows = labels == index
        if rows.any():
            per_class[name] = {k: float((p[rows] == index).mean()) for k, p in pred.items()}
            per_class[name]["wafers"] = int(rows.sum())
            top = np.bincount(pred["shuffled_recall"][rows], minlength=len(KNOWN_CLASSES)).argmax()
            per_class[name]["shuffled_mostly_predicted_as"] = KNOWN_CLASSES[top]
    return {
        "spatial_retention": _retention(per_class, SPATIAL_CLASSES),
        "control_retention": _retention(per_class, CONTROL_CLASSES),
        "per_class": per_class,
    }


def _retention(per_class: dict, names: Sequence[str]) -> float | None:
    present = [per_class[n] for n in names if n in per_class]
    original = sum(c["recall"] for c in present)
    return sum(c["shuffled_recall"] for c in present) / original if original else None
