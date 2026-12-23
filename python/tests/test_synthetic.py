import numpy as np

from waferlens.data.synthetic import draw_wafer, make_synthetic_lswmd


def fail_radius(wafer):
    """Mean normalised distance of failing dies from the wafer centre."""
    h, w = wafer.shape
    y, x = np.nonzero(wafer == 2)
    return np.hypot((y + 0.5) / h * 2 - 1, (x + 0.5) / w * 2 - 1).mean()


def test_patterns_have_the_geometry_their_name_promises(rng):
    center = np.mean([fail_radius(draw_wafer("Center", 40, 40, rng)) for _ in range(10)])
    donut = np.mean([fail_radius(draw_wafer("Donut", 40, 40, rng)) for _ in range(10)])
    ring = np.mean([fail_radius(draw_wafer("Edge-Ring", 40, 40, rng)) for _ in range(10)])
    assert center < 0.4 < donut < 0.7 < ring


def test_generator_is_deterministic():
    a = make_synthetic_lswmd(num_lots=5, wafers_per_lot=4, seed=3)
    b = make_synthetic_lswmd(num_lots=5, wafers_per_lot=4, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a["waferMap"], b["waferMap"]))
