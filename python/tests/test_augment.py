import numpy as np
import torch

from waferlens.data.augment import random_dihedral, random_rotate_nearest, rotate_nearest
from waferlens.data.encode import resize_nearest
from waferlens.data.synthetic import draw_wafer


def wafer_batch(rng, n=16, label="Edge-Loc"):
    return torch.from_numpy(np.stack([draw_wafer(label, 64, 64, rng) for _ in range(n)]))


def test_dihedral_outputs_are_one_of_the_eight_symmetries(rng):
    maps = wafer_batch(rng)
    out = random_dihedral(maps, torch.Generator().manual_seed(0))
    seen = set()
    for before, after in zip(maps, out):
        symmetries = [torch.rot90(m, k) for m in (before, before.flip(1)) for k in range(4)]
        matches = [i for i, s in enumerate(symmetries) if torch.equal(s, after)]
        assert matches
        seen.update(matches)
    assert len(seen) >= 4  # not stuck on a single transform


def test_dihedral_does_not_modify_its_input(rng):
    maps = wafer_batch(rng)
    before = maps.clone()
    random_dihedral(maps, torch.Generator().manual_seed(0))
    assert torch.equal(maps, before)


def test_rotation_by_90_degrees_is_exact(rng):
    maps = wafer_batch(rng, n=1)
    out = rotate_nearest(maps, torch.tensor([90.0]))
    assert torch.equal(out[0], torch.rot90(maps[0], 1))


def test_rotation_by_zero_is_identity(rng):
    maps = wafer_batch(rng, n=3)
    assert torch.equal(rotate_nearest(maps, torch.zeros(3)), maps)


def test_small_rotation_keeps_categories_and_failure_count(rng):
    maps = wafer_batch(rng, n=32)
    out = random_rotate_nearest(maps, 15.0, torch.Generator().manual_seed(0))
    assert out.dtype == torch.uint8
    assert set(out.unique().tolist()) <= {0, 1, 2}
    ratio = (out == 2).sum() / (maps == 2).sum()
    assert 0.95 < ratio < 1.05


def test_corners_are_filled_with_no_die():
    full = torch.full((1, 64, 64), 2, dtype=torch.uint8)
    out = rotate_nearest(full, torch.tensor([45.0]))
    assert out[0, 0, 0] == 0 and out[0, 32, 32] == 2


def test_augmentation_is_reproducible(rng):
    maps = wafer_batch(rng)
    a = random_rotate_nearest(maps, 10.0, torch.Generator().manual_seed(5))
    b = random_rotate_nearest(maps, 10.0, torch.Generator().manual_seed(5))
    assert torch.equal(a, b)
