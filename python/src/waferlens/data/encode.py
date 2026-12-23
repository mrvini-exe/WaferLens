"""Nearest-neighbour resizing and one-hot encoding of categorical wafer maps."""

from __future__ import annotations

import numpy as np
import torch

from waferlens.constants import IMAGE_SIZE


def nearest_indices(source: int, target: int) -> np.ndarray:
    """Source index for each target index, sampling at pixel centres.

    ``floor((i + 0.5) * source / target)`` in integers, so the C++ port can
    reproduce it exactly.
    """
    return (2 * np.arange(target, dtype=np.int64) + 1) * source // (2 * target)


def resize_nearest(wafer_map: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize to ``(size, size)``. Die values are copied, never averaged."""
    height, width = wafer_map.shape
    rows, cols = nearest_indices(height, size), nearest_indices(width, size)
    return wafer_map[rows[:, None], cols[None, :]]


def encode_wafer(wafer_map: np.ndarray) -> np.ndarray:
    """Native wafer map to a ``(3, 64, 64)`` float32 one-hot tensor."""
    resized = resize_nearest(wafer_map)
    return np.stack([resized == value for value in (0, 1, 2)]).astype(np.float32)


def encode_batch(maps: torch.Tensor) -> torch.Tensor:
    """``(N, H, W)`` uint8 die values to ``(N, 3, H, W)`` float32 one-hot."""
    values = torch.arange(3, dtype=maps.dtype, device=maps.device).view(1, 3, 1, 1)
    return (maps.unsqueeze(1) == values).float()
