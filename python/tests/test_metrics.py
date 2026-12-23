import numpy as np
import pytest

from waferlens.metrics import classification_report, confusion_matrix


def test_confusion_matrix_rows_are_truth():
    cm = confusion_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]), 2)
    assert cm.tolist() == [[1, 1], [0, 1]]


def test_report_matches_hand_computed_values():
    truth = np.array([0, 0, 0, 1, 1, 2])
    pred = np.array([0, 0, 1, 1, 1, 0])
    r = classification_report(truth, pred, ("a", "b", "c"))
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["per_class"]["a"]["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert r["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert r["per_class"]["c"]["recall"] == 0.0
    assert r["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0.0) / 3)


def test_always_predicting_the_majority_scores_low_macro_f1():
    truth = np.array([0] * 90 + [1] * 10)
    r = classification_report(truth, np.zeros(100, int), ("none", "defect"))
    assert r["accuracy"] == 0.9 and r["macro_f1"] < 0.5
