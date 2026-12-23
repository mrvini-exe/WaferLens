import numpy as np
import torch

from waferlens.constants import CLASS_TO_INDEX, KNOWN_CLASSES, OOD_CLASS
from waferlens.data.dataset import OOD_LABEL, WaferArrays, build_arrays, iterate_batches


def test_arrays_hold_resized_maps_and_label_indices(clean_frame):
    arrays = build_arrays(clean_frame)
    assert arrays.maps.shape == (len(clean_frame), 64, 64) and arrays.maps.dtype == torch.uint8
    for label, y in zip(clean_frame["label"], arrays.labels.tolist()):
        assert y == (OOD_LABEL if label == OOD_CLASS else CLASS_TO_INDEX[label])


def test_class_counts_ignore_the_open_set_class(clean_frame):
    counts = build_arrays(clean_frame).class_counts()
    expected = [(clean_frame["label"] == c).sum() for c in KNOWN_CLASSES]
    assert counts.tolist() == expected


def _numbered(n):
    maps = torch.zeros(n, 64, 64, dtype=torch.uint8)
    return WaferArrays(maps, torch.arange(n))


def test_batches_visit_every_wafer_once():
    seen = torch.cat([y for _, y in iterate_batches(_numbered(23), 5, generator=torch.Generator())])
    assert sorted(seen.tolist()) == list(range(23))
    assert seen.tolist() != list(range(23))


def test_batches_without_generator_keep_order():
    seen = torch.cat([y for _, y in iterate_batches(_numbered(23), 5)])
    assert seen.tolist() == list(range(23))


def test_batches_are_encoded(clean_frame):
    x, _ = next(iterate_batches(build_arrays(clean_frame.head(8)), 8))
    assert x.shape == (8, 3, 64, 64) and np.allclose(x.sum(1), 1.0)
