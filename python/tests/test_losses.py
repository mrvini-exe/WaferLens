import math

import pytest
import torch
import torch.nn.functional as F

from waferlens.losses import FocalLoss, effective_number_weights


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(0)
    return torch.randn(64, 8, generator=g) * 3, torch.randint(8, (64,), generator=g)


def test_gamma_zero_equals_weighted_cross_entropy(batch):
    logits, target = batch
    w = torch.linspace(0.5, 2.0, 8)
    assert torch.allclose(FocalLoss(w, gamma=0.0)(logits, target), F.cross_entropy(logits, target, w))


def test_value_matches_the_formula_by_hand():
    logits = torch.tensor([[math.log(3.0), 0.0]])  # p = 0.75 for class 0
    loss = FocalLoss(torch.ones(2), gamma=2.0)(logits, torch.tensor([0]))
    assert loss.item() == pytest.approx(-(0.25**2) * math.log(0.75), rel=1e-5)


def test_focusing_shrinks_easy_examples_more_than_hard_ones():
    easy, hard = torch.tensor([[4.0, 0.0]]), torch.tensor([[0.0, 4.0]])
    target = torch.tensor([0])
    ce, focal = FocalLoss(torch.ones(2), 0.0), FocalLoss(torch.ones(2), 2.0)
    assert focal(easy, target) / ce(easy, target) < 0.01
    assert focal(hard, target) / ce(hard, target) > 0.9


def test_extreme_logits_stay_finite():
    logits = torch.tensor([[200.0, -200.0], [-200.0, 200.0]], requires_grad=True)
    loss = FocalLoss(torch.ones(2), 2.0)(logits, torch.tensor([0, 0]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_weights_favour_rare_classes_and_average_to_one():
    w = effective_number_weights(torch.tensor([95000, 100, 6000]), beta=0.999)
    assert w[1] > w[2] >= w[0]
    assert w.mean().item() == pytest.approx(1.0)


def test_weights_match_the_effective_number_formula():
    counts, beta = torch.tensor([10, 1000]), 0.99
    raw = [(1 - beta) / (1 - beta**n) for n in counts.tolist()]
    expected = torch.tensor(raw) / (sum(raw) / 2)
    assert torch.allclose(effective_number_weights(counts, beta), expected)


def test_a_missing_class_is_an_error():
    with pytest.raises(ValueError, match="no training"):
        effective_number_weights(torch.tensor([5, 0]), beta=0.99)
