import torch
from torch import nn

from waferlens.constants import KNOWN_CLASSES
from waferlens.model import WaferNetMini


def test_layer_shapes_match_the_architecture_doc():
    model = WaferNetMini().eval()
    shapes = []
    for block in model.blocks:
        block.register_forward_hook(lambda m, i, o: shapes.append(tuple(o.shape[1:])))
    logits = model(torch.zeros(2, 3, 64, 64))
    assert shapes == [
        (16, 64, 64), (32, 32, 32), (32, 32, 32), (64, 16, 16), (64, 16, 16), (128, 8, 8),
    ]  # fmt: skip
    assert logits.shape == (2, len(KNOWN_CLASSES))


def test_conv_weight_counts_match_the_architecture_doc():
    counts = [b.conv.weight.numel() for b in WaferNetMini().blocks]
    assert counts == [432, 4608, 9216, 18432, 36864, 73728]


def test_only_ops_the_cpp_runtime_will_support():
    leaves = {type(m) for m in WaferNetMini().modules() if not list(m.children())}
    assert leaves == {nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.Linear}


def test_convolutions_have_no_bias_because_batchnorm_has_one():
    assert all(b.conv.bias is None for b in WaferNetMini().blocks)


def test_last_block_is_the_gradient_target_for_gradcam():
    model = WaferNetMini()
    assert model.cam_layer is model.blocks[-1]
