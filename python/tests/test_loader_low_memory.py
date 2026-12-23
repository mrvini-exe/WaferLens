import io

import numpy as np
import pandas as pd
import pytest

from waferlens import prepare
from waferlens.data.loader import _legacy_pandas_modules, load_lswmd
from waferlens.data.lazy_pickle import MapRef, read_lazy_pickle
from test_loader import _Python2Pickler


@pytest.fixture(params=["F", "C"])
def python2_pickle(request, raw_frame, tmp_path):
    # LSWMD stores its maps column by column ("F"). Reading them as "C" would
    # scramble every wafer without an error.
    big = raw_frame.copy()
    big["waferMap"] = pd.Series(
        [np.array(np.tile(m, (2, 3)), order=request.param) for m in raw_frame["waferMap"]],
        dtype=object,
    )
    buffer = io.BytesIO()
    _Python2Pickler(buffer, protocol=2).dump(big)
    path = tmp_path / "python2.pkl"
    path.write_bytes(buffer.getvalue().replace(b"pandas.core.indexes", b"pandas.indexes"))
    return path


def test_large_maps_stay_on_disk(python2_pickle):
    with _legacy_pandas_modules():
        raw = read_lazy_pickle(python2_pickle)
    refs = [m for m in raw["waferMap"] if isinstance(m, MapRef)]
    assert len(refs) > len(raw) // 2


def test_low_memory_load_equals_the_normal_load(python2_pickle):
    pd.testing.assert_frame_equal(
        load_lswmd(python2_pickle, low_memory=True), load_lswmd(python2_pickle)
    )


def test_prepare_builds_the_same_split_with_low_memory(python2_pickle, tmp_path):
    fingerprints = []
    for name, extra in (("a", []), ("b", ["--low-memory"])):
        prepare.main(["--data", str(python2_pickle), "--out", str(tmp_path / name), *extra])
        fingerprints.append(prepare.load_prepared(tmp_path / name).fingerprint)
    assert fingerprints[0] == fingerprints[1]
