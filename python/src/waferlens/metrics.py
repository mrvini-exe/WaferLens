"""Classification metrics that stay informative under class imbalance."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def confusion_matrix(truth: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Counts with true classes in rows and predictions in columns."""
    flat = np.asarray(truth) * num_classes + np.asarray(pred)
    return np.bincount(flat, minlength=num_classes**2).reshape(num_classes, num_classes)


def classification_report(truth: np.ndarray, pred: np.ndarray, names: Sequence[str]) -> dict:
    """Accuracy, macro-F1 and per-class scores. An undefined ratio counts as 0."""
    cm = confusion_matrix(truth, pred, len(names))
    hits, support, predicted = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    recall = hits / np.maximum(support, 1)
    precision = hits / np.maximum(predicted, 1)
    f1 = 2 * hits / np.maximum(support + predicted, 1)
    return {
        "accuracy": float(hits.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(names)
        },
        "confusion_matrix": cm.tolist(),
    }
