"""Lot-grouped, class-balanced splitting with Donut held out."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from waferlens.constants import KNOWN_CLASSES, OOD_CLASS

ID_SPLITS = ("train", "val", "calib", "test")
OOD_SPLIT = "ood_test"


class LeakageError(AssertionError):
    """The split would let test information reach training."""


@dataclass(frozen=True)
class SplitFractions:
    """Target share of known-class wafers per split."""

    train: float = 0.65
    val: float = 0.10  # model selection
    calib: float = 0.10  # temperature, OOD threshold, INT8 calibration
    test: float = 0.15

    def __post_init__(self):
        if abs(sum(asdict(self).values()) - 1.0) > 1e-9:
            raise ValueError(f"Split fractions must sum to 1, got {asdict(self)}")


def split_by_lot(
    df: pd.DataFrame, seed: int, fractions: SplitFractions | None = None
) -> pd.DataFrame:
    """Return ``df`` with a ``split`` column.

    Every lot goes to one of train/val/calib/test. A lot that contains a Donut
    wafer is sent to test as a whole; its Donut wafers become ``ood_test``.
    The other lots are placed greedily, roughly largest first, where they reduce the
    squared gap to each class's target the most.
    """
    if "map_hash" not in df.columns or df["map_hash"].duplicated().any():
        raise ValueError("split_by_lot needs unique maps; call deduplicate() first")
    fractions = fractions or SplitFractions()

    is_ood = df["label"] == OOD_CLASS
    ood_lots = set(df.loc[is_ood, "lot_name"])

    # One row per lot, one column per known class. Sorting the lots makes the
    # result independent of row order.
    counts = (
        pd.crosstab(df["lot_name"], df["label"])
        .reindex(columns=list(KNOWN_CLASSES), fill_value=0)
        .sort_index()
    )
    totals = np.maximum(counts.to_numpy().sum(axis=0), 1)
    share = counts.to_numpy() / totals  # each lot's share of each class
    lots = counts.index.to_numpy()
    forced = np.array([lot in ood_lots for lot in lots], dtype=bool)

    # gap[s, c]: how far split s is from its target share of class c.
    gap = -np.repeat(np.array([asdict(fractions)[s] for s in ID_SPLITS])[:, None], share.shape[1], 1)
    assignment = np.empty(len(lots), dtype=object)
    test_row = ID_SPLITS.index("test")
    assignment[forced] = "test"
    gap[test_row] += share[forced].sum(axis=0)

    # Largest first packs best. The jitter is what makes the seed matter: lot
    # sizes rarely tie, so sorting on size alone gives every seed one order.
    free = np.flatnonzero(~forced)
    jitter = np.random.default_rng(seed).uniform(0.5, 1.5, size=len(free))
    order = free[np.argsort(-share[free].sum(axis=1) * jitter, kind="stable")]
    for i in order:
        cost_change = ((gap + share[i]) ** 2 - gap**2).sum(axis=1)
        best = int(np.argmin(cost_change))
        assignment[i] = ID_SPLITS[best]
        gap[best] += share[i]

    split = df["lot_name"].map(dict(zip(lots, assignment))).astype(object)
    out = df.assign(split=split.where(~is_ood, OOD_SPLIT))
    assert_no_leakage(out)
    return out


def assert_no_leakage(df: pd.DataFrame) -> None:
    """Raise ``LeakageError`` if a split rule from ARCHITECTURE.md is broken."""
    is_ood_split = df["split"] == OOD_SPLIT
    is_ood_class = df["label"] == OOD_CLASS
    if not (is_ood_split == is_ood_class).all():
        raise LeakageError("Donut wafers must be in ood_test, and nothing else may be")

    lots = df[~is_ood_split].groupby("lot_name")["split"].nunique()
    if (lots > 1).any():
        raise LeakageError(f"lot in more than one split: {list(lots[lots > 1].index[:5])}")

    maps = df.groupby("map_hash")["split"].nunique()
    if (maps > 1).any():
        raise LeakageError(f"map in more than one split: {list(maps[maps > 1].index[:5])}")

    mates = df[df["lot_name"].isin(df.loc[is_ood_class, "lot_name"]) & ~is_ood_class]
    if (mates["split"] != "test").any():
        raise LeakageError("a Donut lot has wafers outside the test side")


def split_report(df: pd.DataFrame) -> dict:
    """Counts for ``artifacts/reports``."""
    table = pd.crosstab(df["split"], df["label"])
    return {
        "class_counts": {
            str(s): {str(c): int(n) for c, n in row.items()} for s, row in table.iterrows()
        },
        "lots_per_split": {
            str(s): int(n) for s, n in df.groupby("split")["lot_name"].nunique().items()
        },
        "donut_lots": int(df.loc[df["label"] == OOD_CLASS, "lot_name"].nunique()),
    }
