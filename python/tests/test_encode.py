import numpy as np
import pytest
import torch

from waferlens.constants import IMAGE_SIZE
from waferlens.data.encode import encode_batch, encode_wafer, nearest_indices, resize_nearest
from waferlens.data.synthetic import draw_wafer


@pytest.mark.parametrize("n", [1, 3, 21, 26, 52, 64, 65, 128, 300])
def test_indices_follow_the_half_pixel_rule_exactly(n):
    idx = nearest_indices(n, 64)
    expected = [int((2 * i + 1) * n // 128) for i in range(64)]
    assert idx.tolist() == expected
    assert idx.min() >= 0 and idx.max() < n
    assert np.all(np.diff(idx) >= 0)


def test_native_64_map_passes_through_unchanged(rng):
    wafer = draw_wafer("Scratch", 64, 64, rng)
    assert np.array_equal(resize_nearest(wafer, 64), wafer)


def test_integer_upscale_repeats_each_die_equally():
    out = resize_nearest(np.array([[0, 1], [2, 1]], np.uint8), 64)
    assert np.array_equal(out[:32, :32], np.zeros((32, 32)))
    assert np.array_equal(out[32:, :32], np.full((32, 32), 2))


def test_flipping_commutes_with_resizing(rng):
    # Holds only if sampling is centred, so it catches a half-pixel shift. Odd
    # ratios can hit ties at cell borders, so use sizes without ties.
    for n in (26, 40, 52):
        wafer = draw_wafer("Loc", n, n, rng)
        ties = [(2 * i + 1) * n % 128 == 0 for i in range(64)]
        assert not any(ties)
        assert np.array_equal(resize_nearest(wafer[:, ::-1], 64), resize_nearest(wafer, 64)[:, ::-1])


@pytest.mark.parametrize("shape", [(26, 26), (52, 31), (6, 21), (212, 84)])
def test_resizing_never_invents_die_values(shape, rng):
    # A 0 (no die) next to a 2 (fail) must never average to a 1 (pass).
    wafer = np.where(rng.random(shape) < 0.5, 0, 2).astype(np.uint8)
    assert set(np.unique(resize_nearest(wafer, 64))) <= {0, 2}


def test_encoding_is_one_hot_by_die_value(rng):
    wafer = draw_wafer("Center", 40, 33, rng)
    x = encode_wafer(wafer)
    assert x.shape == (3, IMAGE_SIZE, IMAGE_SIZE) and x.dtype == np.float32
    assert set(np.unique(x)) == {0.0, 1.0}
    assert np.array_equal(x.sum(axis=0), np.ones((64, 64)))
    assert np.array_equal(x.argmax(axis=0), resize_nearest(wafer, 64))


def test_batch_encoding_matches_single_encoding(rng):
    wafers = [draw_wafer(c, 30, 45, rng) for c in ("none", "Loc", "Random")]
    maps = torch.from_numpy(np.stack([resize_nearest(w, 64) for w in wafers]))
    batch = encode_batch(maps)
    assert batch.dtype == torch.float32
    assert np.array_equal(batch.numpy(), np.stack([encode_wafer(w) for w in wafers]))
