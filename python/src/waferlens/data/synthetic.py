"""Synthetic wafers in the raw LSWMD schema.

For tests and smoke runs only. Metrics computed on these wafers say nothing
about WM-811K and must never be reported as results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from waferlens.constants import DIE_FAIL, DIE_NONE, DIE_PASS, KNOWN_CLASSES, OOD_CLASS


def draw_wafer(label: str, height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one wafer map with a failure pattern matching ``label``."""
    y = (np.arange(height) + 0.5) / height * 2 - 1
    x = (np.arange(width) + 0.5) / width * 2 - 1
    yy, xx = np.meshgrid(y, x, indexing="ij")
    radius = np.hypot(yy, xx)
    angle = np.arctan2(yy, xx)

    fail_prob = np.full((height, width), 0.02)
    if label == "Center":
        fail_prob[radius < rng.uniform(0.25, 0.4)] = 0.85
    elif label == "Donut":
        inner = rng.uniform(0.25, 0.35)
        fail_prob[(radius > inner) & (radius < inner + 0.3)] = 0.8
    elif label == "Edge-Ring":
        fail_prob[radius > rng.uniform(0.82, 0.88)] = 0.85
    elif label == "Edge-Loc":
        offset = np.angle(np.exp(1j * (angle - rng.uniform(-np.pi, np.pi))))
        fail_prob[(radius > 0.72) & (np.abs(offset) < rng.uniform(0.3, 0.6))] = 0.85
    elif label == "Loc":
        theta = rng.uniform(-np.pi, np.pi)
        cy, cx = 0.5 * np.sin(theta), 0.5 * np.cos(theta)
        fail_prob[np.hypot(yy - cy, xx - cx) < rng.uniform(0.15, 0.25)] = 0.85
    elif label == "Scratch":
        theta, shift = rng.uniform(0, np.pi), rng.uniform(-0.4, 0.4)
        across = xx * np.sin(theta) - yy * np.cos(theta) - shift
        along = xx * np.cos(theta) + yy * np.sin(theta)
        fail_prob[(np.abs(across) < 0.05) & (np.abs(along) < rng.uniform(0.4, 0.7))] = 0.95
    elif label == "Random":
        fail_prob[:] = rng.uniform(0.3, 0.5)
    elif label == "Near-full":
        fail_prob[:] = rng.uniform(0.88, 0.97)
    elif label != "none":
        raise ValueError(f"No synthetic pattern for label {label!r}")

    wafer = np.where(rng.random((height, width)) < fail_prob, DIE_FAIL, DIE_PASS)
    wafer[radius > 1.0] = DIE_NONE
    return wafer.astype(np.uint8)


def make_synthetic_lswmd(
    num_lots: int = 80,
    wafers_per_lot: int = 10,
    seed: int = 0,
    none_fraction: float = 0.3,
    unlabelled_fraction: float = 0.1,
    duplicate_fraction: float = 0.03,
    donut_lot_fraction: float = 0.15,
) -> pd.DataFrame:
    """Build a DataFrame shaped like LSWMD.pkl, including its awkward parts.

    Labels are nested object arrays, unlabelled rows hold empty arrays, map
    sizes differ between lots, and some maps are copied into another lot. Donut
    appears in only a few lots, because the splitter sends those lots to test.
    """
    rng = np.random.default_rng(seed)
    known_defects = [label for label in KNOWN_CLASSES if label != "none"]
    donut_lots = set(rng.choice(num_lots, max(1, round(donut_lot_fraction * num_lots)), False))
    rows = []
    for lot in range(num_lots):
        defects = [*known_defects, OOD_CLASS] if lot in donut_lots else known_defects
        height, width = (int(v) for v in rng.integers(26, 53, size=2))
        for index in range(wafers_per_lot):
            label = "none" if rng.random() < none_fraction else str(rng.choice(defects))
            nested = np.array([[label]], dtype=object)
            if rng.random() < unlabelled_fraction:
                nested = np.array([], dtype=object)
            rows.append(
                {
                    "waferMap": draw_wafer(label, height, width, rng),
                    "dieSize": float(height * width),
                    "lotName": f"lot{lot + 1}",
                    "waferIndex": float(index + 1),
                    "trianTestLabel": np.array([["Training"]], dtype=object),  # sic
                    "failureType": nested,
                }
            )

    # Copy a few wafers into the next lot, label included.
    for i in rng.choice(len(rows), size=int(duplicate_fraction * len(rows)), replace=False):
        j = (int(i) + wafers_per_lot) % len(rows)
        rows[j] = {**rows[j], "waferMap": rows[i]["waferMap"], "failureType": rows[i]["failureType"]}
    return pd.DataFrame(rows)
