"""Load LSWMD.pkl and turn it into a small, validated table of labelled wafers."""

from __future__ import annotations

import contextlib
import importlib
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from waferlens.constants import DIE_FAIL, KNOWN_CLASSES, OOD_CLASS

RAW_COLUMNS = ("waferMap", "lotName", "waferIndex", "failureType")
_VALID_LABELS = frozenset((*KNOWN_CLASSES, OOD_CLASS))

# Module paths from the pandas that wrote LSWMD.pkl, and where they live now.
_LEGACY_MODULES = {
    "pandas.indexes": "pandas.core.indexes",
    "pandas.indexes.base": "pandas.core.indexes.base",
    "pandas.indexes.range": "pandas.core.indexes.range",
}


def flatten_label(raw) -> str | None:
    """Unwrap LSWMD's nested label arrays. Return None for unlabelled wafers."""
    if raw is None:
        return None
    flat = np.asarray(raw, dtype=object).ravel()
    if flat.size == 0 or not isinstance(flat[0], str) or not flat[0]:
        return None
    return str(flat[0])


def normalize_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate raw LSWMD rows and keep only labelled wafers.

    Returns columns ``wafer_map`` (uint8, 2-D), ``lot_name``, ``wafer_index``
    and ``label``.
    """
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Input is missing columns {missing}; found {list(raw.columns)}")

    labels = [flatten_label(v) for v in raw["failureType"]]
    keep = np.array([label is not None for label in labels], dtype=bool)
    rows = raw.loc[keep, list(RAW_COLUMNS)]
    labels = [label for label in labels if label is not None]

    unknown = set(labels) - _VALID_LABELS
    if unknown:
        raise ValueError(f"Unknown failureType labels: {sorted(unknown)}")
    if rows["lotName"].isna().any():
        raise ValueError("Some labelled wafers have no lotName, so they cannot be split by lot")

    return pd.DataFrame(
        {
            "wafer_map": pd.Series([_check_map(m) for m in rows["waferMap"]], dtype=object),
            "lot_name": [str(v) for v in rows["lotName"]],
            "wafer_index": rows["waferIndex"].astype(int).to_numpy(),
            "label": labels,
        }
    )


def load_lswmd(path: str | Path) -> pd.DataFrame:
    """Read ``LSWMD.pkl`` and return the normalised table.

    Unpickling runs code from the file, so only open a copy you trust.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download LSWMD.pkl from "
            "https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map"
        )
    with _legacy_pandas_modules():
        raw = None
        with contextlib.suppress(UnicodeDecodeError):
            raw = pd.read_pickle(path)
        if raw is None:
            # Python 2 stored raw array bytes as `str`; latin-1 maps them back 1:1.
            # Outside an `except` block, so the failed attempt's memory is freed.
            with path.open("rb") as handle:
                raw = pickle.load(handle, encoding="latin-1")
    return normalize_frame(raw)


def _check_map(wafer_map) -> np.ndarray:
    arr = np.asarray(wafer_map)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Wafer map must be a non-empty 2-D array, got shape {arr.shape}")
    if arr.min() < 0 or arr.max() > DIE_FAIL:
        raise ValueError(f"Unexpected die value; range is [{arr.min()}, {arr.max()}], expected 0/1/2")
    return arr.astype(np.uint8)


@contextlib.contextmanager
def _legacy_pandas_modules():
    """Temporarily register old pandas module paths so old pickles resolve."""
    modules = {old: importlib.import_module(new) for old, new in _LEGACY_MODULES.items()}
    # Typed index classes were merged into plain Index.
    numeric = types.ModuleType("pandas.indexes.numeric")
    numeric.Int64Index = numeric.UInt64Index = numeric.Float64Index = pd.Index
    modules[numeric.__name__] = numeric
    added = [name for name in modules if name not in sys.modules]
    sys.modules.update({name: modules[name] for name in added})
    try:
        yield
    finally:
        for old in added:
            del sys.modules[old]
