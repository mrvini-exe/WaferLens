import numpy as np
import pytest
import torch

from waferlens.calibration import expected_calibration_error, fit_temperature


def test_ece_matches_a_hand_computed_case():
    # Bin (0.6, 0.667]: mean confidence 0.65, accuracy 0.5. Bin (0.933, 1]: 0.95 and 1.0.
    conf = np.array([0.65, 0.65, 0.95, 0.95])
    correct = np.array([1, 0, 1, 1])
    assert expected_calibration_error(conf, correct, bins=15) == pytest.approx(
        0.5 * 0.15 + 0.5 * 0.05
    )


def test_ece_is_zero_when_confidence_equals_accuracy():
    conf = np.full(10, 0.7)
    assert expected_calibration_error(conf, np.array([1] * 7 + [0] * 3)) == pytest.approx(0.0)


def test_ece_counts_the_edges_zero_and_one():
    conf, correct = np.array([0.0, 1.0]), np.array([1, 0])
    assert expected_calibration_error(conf, correct) == pytest.approx(1.0)


def test_ece_keeps_neighbouring_bins_apart():
    # Errors of opposite sign in the two top bins must not cancel.
    conf, correct = np.array([0.90, 0.98]), np.array([1, 0])
    assert expected_calibration_error(conf, correct, bins=15) == pytest.approx((0.10 + 0.98) / 2)


def _calibrated_logits(n=20000):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(n, 8, generator=g) * 2
    labels = torch.multinomial(logits.softmax(1), 1, generator=g).squeeze(1)
    return logits, labels


@pytest.mark.parametrize("scale", [0.4, 1.0, 3.0])
def test_temperature_undoes_a_known_scaling(scale):
    # Labels are drawn from softmax(logits), so the right answer is `scale`.
    logits, labels = _calibrated_logits()
    assert fit_temperature(logits * scale, labels) == pytest.approx(scale, rel=0.05)


def test_temperature_lowers_ece_of_overconfident_logits():
    logits, labels = _calibrated_logits()
    hot = logits * 3

    def ece(z):
        conf, pred = z.softmax(1).max(1)
        return expected_calibration_error(conf.numpy(), (pred == labels).numpy())

    assert ece(hot / fit_temperature(hot, labels)) < 0.2 * ece(hot)
