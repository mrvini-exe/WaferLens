import copy

import numpy as np
import pytest
import torch

from waferlens.data.encode import encode_batch
from waferlens.fold import FoldedNet, fold_conv_bn, fold_model
from waferlens.model import ConvBNReLU, WaferNetMini


@pytest.fixture(scope="module")
def x():
    g = torch.Generator().manual_seed(1)
    return encode_batch(torch.randint(3, (4, 64, 64), generator=g).to(torch.uint8))


@pytest.fixture(scope="module")
def model(x):
    """Batch-norm statistics and scales pushed away from their defaults."""
    torch.manual_seed(0)
    net = WaferNetMini().train()
    with torch.no_grad():
        for block in net.blocks:
            block.bn.weight.uniform_(0.5, 2.0)
            block.bn.bias.normal_(0, 0.5)
        for _ in range(20):
            net(x)
    return net.eval()


@pytest.mark.parametrize("stride", [1, 2])
def test_single_block_folds_exactly(stride):
    torch.manual_seed(0)
    block = ConvBNReLU(3, 8, stride).double()
    data = torch.randn(4, 3, 16, 16, dtype=torch.float64)
    block.train()
    for _ in range(5):
        block(data * 3 + 1)
    block.eval()
    weight, bias = fold_conv_bn(block.conv, block.bn)
    folded = torch.nn.functional.conv2d(data, weight, bias, stride, 1)
    assert (folded - block.bn(block.conv(data))).abs().max() < 1e-12


def test_folded_network_matches_within_1e_6_in_float64(model, x):
    # The algebra gate. Float32 rounding is checked separately below.
    reference = copy.deepcopy(model).double()
    folded = FoldedNet(fold_model(reference), dtype=torch.float64)
    with torch.no_grad():
        assert (folded(x.double()) - reference(x.double())).abs().max() < 1e-6


def test_folded_network_matches_within_1e_5_in_float32(model, x):
    with torch.no_grad():
        assert (FoldedNet(fold_model(model))(x) - model(x)).abs().max() < 1e-5


def test_folding_uses_the_running_statistics(model):
    changed = copy.deepcopy(model)
    changed.blocks[0].bn.running_mean += 1.0
    assert not np.allclose(fold_model(changed)[0].bias, fold_model(model)[0].bias)


def test_folding_refuses_training_mode(model):
    with pytest.raises(ValueError, match="eval"):
        fold_model(copy.deepcopy(model).train())


def test_layer_list_describes_the_whole_network(model):
    layers = fold_model(model)
    assert [layer.op for layer in layers] == ["conv2d"] * 6 + ["global_avg_pool", "linear"]
    assert [layer.stride for layer in layers[:6]] == [1, 2, 1, 2, 1, 2]
    assert [layer.relu for layer in layers] == [True] * 6 + [False, False]


def test_every_layer_output_can_be_captured(model, x):
    outputs = FoldedNet(fold_model(model)).layer_outputs(x)
    assert [tuple(o.shape[1:]) for o in outputs] == [
        (16, 64, 64), (32, 32, 32), (32, 32, 32), (64, 16, 16), (64, 16, 16), (128, 8, 8), (128,), (8,),
    ]  # fmt: skip
