import numpy as np
import pytest
import torch

from waferlens.ood import auroc, energy_score, energy_threshold, fpr_at_id_tpr


def test_energy_matches_the_formula():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    expected = -np.log(np.exp([1.0, 2.0, 3.0]).sum())
    assert energy_score(logits).item() == pytest.approx(expected, rel=1e-6)
    expected_t2 = -2 * np.log(np.exp(np.array([1.0, 2.0, 3.0]) / 2).sum())
    assert energy_score(logits, 2.0).item() == pytest.approx(expected_t2, rel=1e-6)


def test_energy_sees_a_logit_shift_that_softmax_cannot():
    a = torch.tensor([[5.0, 1.0, 0.0]])
    b = a - 4.0
    assert torch.allclose(a.softmax(1), b.softmax(1))
    assert energy_score(b).item() == pytest.approx(energy_score(a).item() + 4.0)


def test_energy_does_not_overflow():
    assert torch.isfinite(energy_score(torch.tensor([[1000.0, -1000.0]]))).all()


def test_auroc_equals_the_pairwise_definition_with_ties(rng):
    known, unknown = rng.integers(0, 10, 50).astype(float), rng.integers(3, 14, 40).astype(float)
    pairs = [(u > k) + 0.5 * (u == k) for u in unknown for k in known]
    assert auroc(known, unknown) == pytest.approx(np.mean(pairs))


def test_auroc_extremes():
    low, high = np.arange(5.0), np.arange(10.0, 15.0)
    assert auroc(low, high) == 1.0 and auroc(high, low) == 0.0
    assert auroc(np.zeros(5), np.zeros(5)) == 0.5


def test_threshold_keeps_the_requested_share_of_known_wafers(rng):
    energy = rng.normal(size=10_000)
    assert (energy <= energy_threshold(energy, 0.95)).mean() == pytest.approx(0.95, abs=0.001)


def test_fpr_counts_unknown_wafers_that_slip_through():
    known = np.arange(100.0)  # 95% of these are at or below about 94
    unknown = np.array([0.0, 50.0, 200.0, 300.0])
    assert fpr_at_id_tpr(known, unknown, 0.95) == 0.5
