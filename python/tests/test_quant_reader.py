import numpy as np
import pytest
import torch

from waferlens.data.encode import encode_batch
from waferlens.quant.reader import WaferCalibrationReader


@pytest.fixture
def maps_file(tmp_path, rng):
    maps = rng.integers(0, 3, (10, 64, 64), dtype=np.uint8)
    path = tmp_path / "calib_maps.npz"
    np.savez_compressed(path, maps=maps)
    return path, maps


def _drain(reader):
    batches = []
    while (feed := reader.get_next()) is not None:
        assert list(feed) == ["input"]
        batches.append(feed["input"])
    return batches


def test_reader_yields_every_wafer_once_in_network_format(maps_file):
    path, maps = maps_file
    batches = _drain(WaferCalibrationReader(path, batch_size=4))
    assert [len(b) for b in batches] == [4, 4, 2]
    assert batches[0].dtype == np.float32
    # Must equal what the network saw in training, or the ranges are wrong.
    np.testing.assert_array_equal(np.concatenate(batches), encode_batch(torch.from_numpy(maps)).numpy())


def test_reader_can_be_rewound(maps_file):
    # Histogram methods read the data twice: once for ranges, once for counts.
    reader = WaferCalibrationReader(maps_file[0], batch_size=4)
    first = np.concatenate(_drain(reader))
    assert reader.get_next() is None
    reader.rewind()
    np.testing.assert_array_equal(np.concatenate(_drain(reader)), first)


@pytest.mark.parametrize("bad", [np.zeros((2, 32, 32), np.uint8), np.full((2, 64, 64), 3, np.uint8)])
def test_reader_rejects_maps_that_are_not_encoded_wafers(tmp_path, bad):
    path = tmp_path / "bad.npz"
    np.savez(path, maps=bad)
    with pytest.raises(ValueError, match="calibration maps"):
        WaferCalibrationReader(path)
