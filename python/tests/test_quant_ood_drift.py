import numpy as np
import pytest
import torch

from test_quant_reports import _load, quant_run  # noqa: F401  (fixture)
from waferlens.ood import auroc, msp_score
from waferlens.quant import infer, ood_drift
from waferlens.quant.ood_drift import auroc_drift_interval, clipped_logits, operating_point
from waferlens.quant.qdq import QParams, QuantizedLayer
from waferlens.wlbin import read_wlbin


def test_msp_score_does_not_saturate():
    # In float32, softmax rounds to 1 for both rows and the order is lost.
    logits = torch.tensor([[30.0, 0.0], [40.0, 0.0]])
    sure, surer = msp_score(logits)
    assert sure > surer > 0
    assert 1 - logits.softmax(1).amax(1)[0] == 0


def test_msp_score_equals_one_minus_max_softmax():
    logits = torch.randn(50, 8, generator=torch.Generator().manual_seed(0)).double() * 3
    np.testing.assert_allclose(msp_score(logits), 1 - logits.softmax(1).amax(1).numpy(), rtol=1e-9)


def test_operating_point_counts_both_sides():
    point = operating_point(np.array([0.0, 1, 2, 3]), np.array([2.0, 5]), threshold=2.0)
    assert point == {"threshold": 2.0, "known_kept": 0.75, "donut_flagged": 0.5}


def test_drift_interval_is_paired(rng):
    known, unknown = rng.normal(0, 1, 2000), rng.normal(0.5, 1, 300)
    # Same scores, so no drift at all, even though each AUROC alone is uncertain.
    lots = (np.arange(2000) // 10, np.arange(300) // 10)
    assert auroc_drift_interval((known, unknown), (known, unknown), lots, seed=0) == [0.0, 0.0]
    worse = auroc_drift_interval((known, unknown), (known, unknown - 1.0), lots, seed=0)
    drift = auroc(known, unknown - 1.0) - auroc(known, unknown)
    assert worse[0] < drift < worse[1] < 0


def test_drift_interval_resamples_whole_lots(rng):
    # Wafers of a lot move together here, so 30 lots are 30 observations, not 300.
    known = rng.normal(0, 1, 2000)
    shift = np.repeat(rng.normal(0, 1, 30), 10)
    unknown = rng.normal(0, 0.1, 300)
    changed = (known, unknown + shift)
    by_lot = (np.arange(2000), 10_000 + np.arange(300) // 10)
    by_wafer = (np.arange(2000), 10_000 + np.arange(300))
    wide = auroc_drift_interval((known, unknown), changed, by_lot, seed=0)
    narrow = auroc_drift_interval((known, unknown), changed, by_wafer, seed=0)
    assert wide[1] - wide[0] > 2 * (narrow[1] - narrow[0])


def test_report_tracks_energy_and_msp_for_every_variant(quant_run):  # noqa: F811
    ood_drift.main(["--out", str(quant_run), "--resamples", "20"])
    report, fp32_report = _load(quant_run, "quant_ood_report"), _load(quant_run, "ood_report")
    for score, old in (("energy", "energy"), ("max_softmax", "max_softmax")):
        fp32 = report["variants"]["fp32"][score]
        assert fp32["auroc"] == pytest.approx(fp32_report[old]["auroc"], abs=0.01)
        assert fp32["auroc_drift"] == 0
        assert fp32["fp32_threshold"] == fp32["refit_threshold"]
        for entry in report["variants"].values():
            assert entry[score]["auroc_drift"] == pytest.approx(entry[score]["auroc"] - fp32["auroc"])
    cached = infer.load_logits(quant_run)
    for variant, entry in report["variants"].items():
        own = np.quantile(msp_score(cached.logits[variant]["calib"]), 0.95)
        assert entry["max_softmax"]["refit_threshold"]["threshold"] == pytest.approx(own, rel=1e-12)


def _limits(layers, high):
    q = QParams(np.float32(high / 255), np.int64(0), 0, 255)
    signed = QParams(np.float32(1e6), np.int64(128), 0, 255)  # logits stay free
    return [QuantizedLayer(None, None, q if i < len(layers) - 1 else signed, "") for i in range(len(layers))]


def test_clipping_alone_leaves_values_inside_the_range_exact(quant_run):  # noqa: F811
    _, layers = read_wlbin(quant_run / "models" / "wafernet.wlbin")
    x = torch.from_numpy(np.load(quant_run / "golden" / "inputs.npy"))
    exact = torch.from_numpy(np.load(quant_run / "golden" / "logits.npy"))
    wide = clipped_logits(layers, _limits(layers, 1e6), [x])
    torch.testing.assert_close(wide, exact, atol=1e-4, rtol=0)  # no rounding is applied
    narrow = clipped_logits(layers, _limits(layers, 0.1), [x])
    assert (narrow - exact).abs().max() > 0.1
    only_last = clipped_logits(layers, _limits(layers, 0.1), [x], which={5})
    assert not torch.equal(only_last, narrow) and not torch.equal(only_last, exact)
    assert torch.equal(clipped_logits(layers, _limits(layers, 0.1), [x], which=set()), wide)


def test_report_separates_clipping_from_rounding(quant_run):  # noqa: F811
    ood_drift.main(["--out", str(quant_run), "--resamples", "5"])
    report = _load(quant_run, "quant_ood_report")
    for name in ("all_layers", "last_conv_only"):
        entry = report["fp32_with_entropy_clipping"][name]
        assert set(entry) == {"energy", "max_softmax", "accuracy"}
        assert 0 <= entry["max_softmax"]["auroc"] <= 1
