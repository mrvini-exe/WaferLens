"""WaferNet-Mini: a small CNN built only from ops the C++ runtime implements."""

from __future__ import annotations

import torch
from torch import nn

from waferlens.constants import KNOWN_CLASSES

# (in_channels, out_channels, stride) for each 3x3 convolution.
BLOCK_SPECS = ((3, 16, 1), (16, 32, 2), (32, 32, 1), (32, 64, 2), (64, 64, 1), (64, 128, 2))


class ConvBNReLU(nn.Module):
    """3x3 convolution, batch norm, ReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        # Batch norm subtracts the mean and adds its own offset, so a
        # convolution bias would be redundant.
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()  # not in-place: Grad-CAM hooks need the output intact

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class WaferNetMini(nn.Module):
    """``(N, 3, 64, 64)`` one-hot wafers to ``(N, 8)`` logits.

    Downsampling uses strided convolutions instead of pooling, which keeps the
    runtime's op set to Conv, ReLU, global average pool and Linear.
    """

    def __init__(self, num_classes: int = len(KNOWN_CLASSES)):
        super().__init__()
        self.blocks = nn.Sequential(*(ConvBNReLU(*spec) for spec in BLOCK_SPECS))
        self.head = nn.Linear(BLOCK_SPECS[-1][1], num_classes)
        for block in self.blocks:
            nn.init.kaiming_normal_(block.conv.weight, mode="fan_out", nonlinearity="relu")

    @property
    def cam_layer(self) -> nn.Module:
        """Last spatial feature map (128x8x8), used by Grad-CAM."""
        return self.blocks[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(x).mean(dim=(2, 3)))
