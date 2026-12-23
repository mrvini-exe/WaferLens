"""In-memory wafer tensors and batching.

The whole labelled set fits in memory as uint8 (172,950 x 64 x 64 is about
0.7 GB), so batches are sliced, augmented and encoded as tensors on the target
device. That avoids per-sample Python work and DataLoader workers.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from waferlens.constants import CLASS_TO_INDEX, KNOWN_CLASSES
from waferlens.data.augment import augment as augment_maps
from waferlens.data.encode import encode_batch, resize_nearest

OOD_LABEL = -1


@dataclass(frozen=True)
class WaferArrays:
    maps: torch.Tensor  # (N, 64, 64) uint8 die values
    labels: torch.Tensor  # (N,) int64 class index, OOD_LABEL for Donut

    def __len__(self) -> int:
        return len(self.labels)

    def to(self, device: torch.device | str) -> WaferArrays:
        return WaferArrays(self.maps.to(device), self.labels.to(device))

    def class_counts(self) -> torch.Tensor:
        known = self.labels[self.labels >= 0]
        return torch.bincount(known, minlength=len(KNOWN_CLASSES))


def build_arrays(df: pd.DataFrame) -> WaferArrays:
    """Resize every wafer once and stack the results."""
    maps = np.stack([resize_nearest(m) for m in df["wafer_map"]])
    labels = [CLASS_TO_INDEX.get(label, OOD_LABEL) for label in df["label"]]
    return WaferArrays(torch.from_numpy(maps), torch.tensor(labels, dtype=torch.int64))


def iterate_batches(
    arrays: WaferArrays,
    batch_size: int,
    generator: torch.Generator | None = None,
    augment: bool = False,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield encoded ``(x, y)`` batches. A generator turns shuffling on."""
    if augment and generator is None:
        raise ValueError("Augmentation needs a generator")
    n = len(arrays)
    order = torch.arange(n) if generator is None else torch.randperm(n, generator=generator)
    for start in range(0, n, batch_size):
        index = order[start : start + batch_size].to(arrays.maps.device)
        maps = arrays.maps[index]
        if augment:
            maps = augment_maps(maps, generator)
        yield encode_batch(maps), arrays.labels[index]
