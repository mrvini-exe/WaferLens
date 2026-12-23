import numpy as np
import pytest

from waferlens.audit import mask_only, shortcut_audit, shuffle_dies
from waferlens.constants import CLASS_TO_INDEX
from waferlens.data.synthetic import draw_wafer


def test_shuffle_keeps_wafer_shape_and_failure_count(rng):
    wafer = draw_wafer("Center", 40, 36, rng)
    out = shuffle_dies(wafer, rng)
    assert np.array_equal(out == 0, wafer == 0)
    assert (out == 2).sum() == (wafer == 2).sum()
    assert not np.array_equal(out, wafer)


def test_shuffle_destroys_the_pattern(rng):
    wafer = draw_wafer("Center", 40, 40, rng)
    centre = np.s_[14:26, 14:26]
    assert (wafer[centre] == 2).mean() > 0.7
    assert (shuffle_dies(wafer, rng)[centre] == 2).mean() < 0.4


def test_shuffle_does_not_modify_its_input(rng):
    wafer = draw_wafer("Loc", 30, 30, rng)
    before = wafer.copy()
    shuffle_dies(wafer, rng)
    assert np.array_equal(wafer, before)


def test_mask_only_keeps_shape_and_removes_failures(rng):
    wafer = draw_wafer("Random", 30, 30, rng)
    out = mask_only(wafer)
    assert np.array_equal(out == 0, wafer == 0) and not (out == 2).any()


CENTER, RANDOM, NONE = (CLASS_TO_INDEX[c] for c in ("Center", "Random", "none"))


@pytest.fixture
def wafers(rng):
    labels = np.array([CENTER] * 20 + [RANDOM] * 20)
    maps = [draw_wafer("Center", 40, 40, rng) for _ in range(20)]
    maps += [draw_wafer("Random", 40, 40, rng) for _ in range(20)]
    return maps, labels


def fail_share(wafer):
    return (wafer == 2).sum() / (wafer > 0).sum()


def counts_failures(maps):
    """A cheating model: looks only at how many dies failed."""
    return np.array([
        NONE if fail_share(m) == 0 else CENTER if fail_share(m) < 0.25 else RANDOM for m in maps
    ])


def looks_at_the_centre(maps):
    """An honest model: compares the centre with the whole wafer."""
    return np.array([
        NONE if fail_share(m) == 0
        else CENTER if (m[16:24, 16:24] == 2).mean() > 2 * fail_share(m) else RANDOM
        for m in maps
    ])


def test_audit_exposes_a_model_that_counts_failures(wafers):
    report = shortcut_audit(counts_failures, *wafers, seed=0)
    assert report["per_class"]["Center"]["recall"] > 0.9
    assert report["spatial_retention"] > 0.9


def test_audit_clears_a_model_that_uses_position(wafers):
    report = shortcut_audit(looks_at_the_centre, *wafers, seed=0)
    assert report["per_class"]["Center"]["recall"] > 0.9
    assert report["spatial_retention"] < 0.1
    assert report["control_retention"] > 0.9  # Random survives, as it should


def test_mask_only_exposes_a_model_that_reads_wafer_shape(wafers):
    report = shortcut_audit(lambda maps: np.full(len(maps), CENTER), *wafers, seed=0)
    assert report["per_class"]["Center"]["mask_only_recall"] == 1.0


def test_classes_without_test_wafers_are_skipped(wafers):
    assert set(shortcut_audit(counts_failures, *wafers, seed=0)["per_class"]) == {"Center", "Random"}
