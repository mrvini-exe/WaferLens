"""Label-preserving augmentation of categorical wafer maps, batched in torch.

Works on uint8 die values before one-hot encoding, so no transform can blend
categories. Random numbers come from a CPU generator, which keeps runs
reproducible on both CPU and GPU.
"""

from __future__ import annotations

import torch


def random_dihedral(maps: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply one of the 8 rotation/flip symmetries of a square to each map.

    These only move pixels, so no information is lost.
    """
    n = len(maps)
    turns = torch.randint(4, (n,), generator=generator).to(maps.device)
    flip = torch.randint(2, (n,), generator=generator).bool().to(maps.device)
    out = torch.where(flip[:, None, None], maps.flip(2), maps)
    rotated = out.clone()
    for k in (1, 2, 3):
        rotated = torch.where((turns == k)[:, None, None], torch.rot90(out, k, (1, 2)), rotated)
    return rotated


def rotate_nearest(maps: torch.Tensor, degrees: torch.Tensor) -> torch.Tensor:
    """Rotate each map counter-clockwise by its own angle, nearest neighbour.

    Pixels that come from outside the image become 0, which means "no die".
    """
    n, height, width = maps.shape
    if height != width:
        raise ValueError(f"Rotation expects square maps, got {height}x{width}")
    device = maps.device
    theta = torch.deg2rad(degrees.to(device, torch.float64)).view(n, 1, 1)
    axis = torch.arange(height, device=device, dtype=torch.float64) - (height - 1) / 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    # Inverse mapping: where does each output pixel come from?
    cos, sin = torch.cos(theta), torch.sin(theta)
    src_x = torch.round(cos * x - sin * y + (width - 1) / 2).long()
    src_y = torch.round(sin * x + cos * y + (height - 1) / 2).long()
    inside = (src_x >= 0) & (src_x < width) & (src_y >= 0) & (src_y < height)

    batch = torch.arange(n, device=device).view(n, 1, 1)
    out = maps[batch, src_y.clamp(0, height - 1), src_x.clamp(0, width - 1)]
    return out * inside.to(maps.dtype)


def random_rotate_nearest(
    maps: torch.Tensor, max_degrees: float, generator: torch.Generator
) -> torch.Tensor:
    """Rotate each map by an angle drawn uniformly from ``[-max, max]``."""
    degrees = (torch.rand(len(maps), generator=generator) * 2 - 1) * max_degrees
    return rotate_nearest(maps, degrees)


def augment(maps: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Training augmentation: a random symmetry, then a small rotation."""
    return random_rotate_nearest(random_dihedral(maps, generator), 10.0, generator)
