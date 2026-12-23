"""Feed calibration wafers to the quantizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import CalibrationDataReader

from waferlens.constants import DIE_FAIL, IMAGE_SIZE
from waferlens.data.encode import encode_batch


class WaferCalibrationReader(CalibrationDataReader):
    """Yield batches from ``calib_maps.npz``, encoded exactly as in training.

    ``export`` drew these wafers from the lot-disjoint ``calib`` split, with at
    most 64 per class, so "none" does not crowd out the defect classes.

    The default batch size is 1 because the histogram calibrators stack all
    batches and fail when the last one is smaller.
    """

    def __init__(self, path: str | Path, batch_size: int = 1, input_name: str = "input"):
        with np.load(path) as archive:
            self.maps = archive["maps"]
        if self.maps.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE) or self.maps.max() > DIE_FAIL:
            raise ValueError(f"{path} does not hold (N, 64, 64) calibration maps with values 0/1/2")
        self.batch_size = batch_size
        self.input_name = input_name
        self.position = 0

    def __len__(self) -> int:
        return len(self.maps)

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.position >= len(self.maps):
            return None
        batch = self.maps[self.position : self.position + self.batch_size]
        self.position += self.batch_size
        return {self.input_name: encode_batch(torch.from_numpy(batch)).numpy()}

    def rewind(self) -> None:
        self.position = 0
