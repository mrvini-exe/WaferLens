import io
import pickle
import re
import struct

import numpy as np
import pandas as pd
import pytest

from waferlens.constants import KNOWN_CLASSES, OOD_CLASS
from waferlens.data.loader import flatten_label, load_lswmd, normalize_frame


@pytest.mark.parametrize(
    "raw, expected",
    [
        (np.array([["Donut"]], dtype=object), "Donut"),  # labelled rows in LSWMD
        (np.array([], dtype=object), None),  # unlabelled rows in LSWMD
        ([["none"]], "none"),
        ("Edge-Ring", "Edge-Ring"),
        (np.array(["Loc"]), "Loc"),
        (None, None),
        (float("nan"), None),
        ("", None),
    ],
)
def test_flatten_label(raw, expected):
    assert flatten_label(raw) == expected


def test_normalize_drops_unlabelled_rows(raw_frame):
    labelled = raw_frame["failureType"].map(flatten_label).notna().sum()
    assert labelled < len(raw_frame)
    assert len(normalize_frame(raw_frame)) == labelled


def test_normalize_produces_the_clean_schema(clean_frame):
    assert list(clean_frame.columns) == ["wafer_map", "lot_name", "wafer_index", "label"]
    assert set(clean_frame["label"]) == {*KNOWN_CLASSES, OOD_CLASS}
    assert all(m.dtype == np.uint8 and m.ndim == 2 for m in clean_frame["wafer_map"])


def _one_row(**overrides):
    row = {
        "waferMap": np.ones((4, 4), np.uint8),
        "lotName": "lot1",
        "waferIndex": 1.0,
        "failureType": np.array([["none"]], dtype=object),
    }
    row.update(overrides)
    return pd.DataFrame({k: pd.Series([v], dtype=object) for k, v in row.items()})


def test_normalize_rejects_unknown_die_values():
    with pytest.raises(ValueError, match="die value"):
        normalize_frame(_one_row(waferMap=np.full((4, 4), 3, np.uint8)))


def test_normalize_rejects_unknown_labels():
    with pytest.raises(ValueError, match="Swirl"):
        normalize_frame(_one_row(failureType="Swirl"))


def test_normalize_rejects_missing_lot_name():
    # Without a lot the wafer cannot be split safely.
    with pytest.raises(ValueError, match="lotName"):
        normalize_frame(_one_row(lotName=None))


def test_normalize_names_missing_columns():
    with pytest.raises(ValueError, match="failureType"):
        normalize_frame(_one_row().drop(columns="failureType"))


def test_load_reads_pickles_that_use_pre_020_pandas_module_paths(raw_frame, tmp_path):
    # LSWMD.pkl was written by a pandas whose index classes lived in
    # `pandas.indexes`. Protocol 2 stores module names as plain text, so the
    # same bytes can be produced by renaming them.
    blob = pickle.dumps(raw_frame, protocol=2)
    assert b"pandas.core.indexes" in blob
    path = tmp_path / "legacy.pkl"
    path.write_bytes(blob.replace(b"pandas.core.indexes", b"pandas.indexes"))
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(path.read_bytes())

    pd.testing.assert_frame_equal(load_lswmd(path), normalize_frame(raw_frame))


class _Python2Pickler(pickle._Pickler):
    """Writes byte strings with the opcode Python 2 used for ``str``.

    Python 3 decodes that opcode as ASCII by default, which fails on raw array
    data containing bytes above 127.
    """

    dispatch = pickle._Pickler.dispatch.copy()

    def save_bytes(self, obj):
        self.write(pickle.BINSTRING + struct.pack("<i", len(obj)) + obj)
        self.memoize(obj)

    dispatch[bytes] = save_bytes


def test_load_reads_pickles_written_by_python_2(raw_frame, tmp_path):
    buffer = io.BytesIO()
    _Python2Pickler(buffer, protocol=2).dump(raw_frame)
    path = tmp_path / "python2.pkl"
    path.write_bytes(buffer.getvalue().replace(b"pandas.core.indexes", b"pandas.indexes"))

    pd.testing.assert_frame_equal(load_lswmd(path), normalize_frame(raw_frame))


@pytest.mark.parametrize("name", ["Int64Index", "Float64Index"])
def test_load_reads_index_classes_that_no_longer_exist(raw_frame, tmp_path, name):
    frame = raw_frame.set_axis(pd.Index(np.arange(len(raw_frame)) * 3))
    blob = pickle.dumps(frame, protocol=2)
    # Newer pandas calls the class pandas.Index, older pandas uses the full path.
    modern = rb"cpandas(\.core\.indexes\.base)?\nIndex\n"
    legacy, count = re.subn(modern, b"cpandas.indexes.numeric\n" + name.encode() + b"\n", blob)
    assert count >= 1
    path = tmp_path / "numeric.pkl"
    path.write_bytes(legacy.replace(b"pandas.core.indexes", b"pandas.indexes"))
    pd.testing.assert_frame_equal(load_lswmd(path), normalize_frame(raw_frame))


def test_load_explains_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle"):
        load_lswmd(tmp_path / "LSWMD.pkl")
