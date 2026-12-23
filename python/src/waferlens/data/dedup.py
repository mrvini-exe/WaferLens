"""Remove wafers whose maps are identical, before any split is made."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DedupReport:
    input_rows: int
    output_rows: int
    duplicates_removed: int
    conflicting_removed: int


def hash_wafer_map(wafer_map: np.ndarray) -> str:
    """Content hash of a wafer map.

    The shape is hashed too: a 3x4 and a 4x3 map can hold the same bytes.
    """
    arr = np.ascontiguousarray(wafer_map, dtype=np.uint8)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.array(arr.shape, dtype="<i8").tobytes())
    digest.update(arr.tobytes())
    return digest.hexdigest()


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, DedupReport]:
    """Keep the first copy of each map and add a ``map_hash`` column.

    If identical maps carry different labels, at least one label is wrong and we
    cannot tell which, so every copy is dropped.
    """
    hashed = df.assign(map_hash=[hash_wafer_map(m) for m in df["wafer_map"]])
    conflicting = hashed.groupby("map_hash")["label"].transform("nunique") > 1
    consistent = hashed[~conflicting]
    out = consistent.drop_duplicates("map_hash", keep="first").reset_index(drop=True)
    return out, DedupReport(
        input_rows=len(df),
        output_rows=len(out),
        duplicates_removed=len(consistent) - len(out),
        conflicting_removed=int(conflicting.sum()),
    )
