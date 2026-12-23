"""Fold batch norm into convolutions and describe the result as a layer list.

The layer list is the single source for the ONNX file, the ``.wlbin`` file and
the golden tensors, so the three cannot disagree.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from waferlens.model import WaferNetMini


@dataclass(frozen=True)
class LayerSpec:
    """One runtime layer. Conv weights are OIHW, linear weights are (out, in)."""

    op: str  # "conv2d", "global_avg_pool" or "linear"
    in_channels: int
    out_channels: int
    kernel: int = 0
    stride: int = 0
    padding: int = 0
    relu: bool = False
    weight: np.ndarray | None = None
    bias: np.ndarray | None = None


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight and bias of one convolution equal to ``bn(conv(x))`` in eval mode.

    ``W' = W * s`` and ``b' = beta + (b - mean) * s``, where
    ``s = gamma / sqrt(var + eps)``. Computed and returned in float64, so the
    only float32 rounding is the final cast.
    """
    scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
    bias = 0.0 if conv.bias is None else conv.bias.detach().double()
    weight = conv.weight.detach().double() * scale.view(-1, 1, 1, 1)
    return weight, bn.bias.detach().double() + (bias - bn.running_mean.double()) * scale


def fold_model(model: WaferNetMini) -> list[LayerSpec]:
    """Turn a trained network into runtime layers. Keeps the model's precision."""
    if model.training:
        raise ValueError("fold_model needs eval mode: folding uses the running statistics")
    dtype = model.head.weight.dtype

    def array(t: torch.Tensor) -> np.ndarray:
        return t.detach().to(dtype).cpu().numpy().copy()

    layers = []
    for block in model.blocks:
        weight, bias = fold_conv_bn(block.conv, block.bn)
        conv = block.conv
        layers.append(
            LayerSpec(
                op="conv2d",
                in_channels=conv.in_channels,
                out_channels=conv.out_channels,
                kernel=conv.kernel_size[0],
                stride=conv.stride[0],
                padding=conv.padding[0],
                relu=True,
                weight=array(weight),
                bias=array(bias),
            )
        )
    head = model.head
    layers.append(LayerSpec("global_avg_pool", head.in_features, head.in_features))
    layers.append(
        LayerSpec(
            "linear",
            head.in_features,
            head.out_features,
            weight=array(head.weight),
            bias=array(head.bias),
        )
    )
    return layers


class FoldedNet:
    """Run a layer list with PyTorch. Reference for ONNX, C++ and golden data."""

    def __init__(self, layers: Sequence[LayerSpec], dtype: torch.dtype = torch.float32):
        self.layers = list(layers)
        self._params = [
            tuple(None if a is None else torch.from_numpy(a).to(dtype) for a in (s.weight, s.bias))
            for s in self.layers
        ]

    @torch.no_grad()
    def layer_outputs(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Output of every layer in order, after its ReLU where it has one."""
        outputs = []
        for spec, (weight, bias) in zip(self.layers, self._params):
            if spec.op == "conv2d":
                x = F.conv2d(x, weight, bias, spec.stride, spec.padding)
            elif spec.op == "global_avg_pool":
                x = x.mean(dim=(2, 3))
            elif spec.op == "linear":
                x = F.linear(x, weight, bias)
            else:
                raise ValueError(f"Unknown op {spec.op!r}")
            if spec.relu:
                x = F.relu(x)
            outputs.append(x)
        return outputs

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_outputs(x)[-1]
