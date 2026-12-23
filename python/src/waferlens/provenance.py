"""Fingerprints that stop stages from mixing files of different runs."""

from __future__ import annotations

import hashlib

import pandas as pd
import torch


class StaleArtifactError(RuntimeError):
    """A file on disk was made from different data or a different model."""


def data_fingerprint(frame: pd.DataFrame, data_source: str) -> str:
    """Identify a split: which map is in which part, and where it came from."""
    rows = sorted(zip(frame["map_hash"], frame["split"], frame["label"]))
    return hashlib.blake2b(repr((data_source, rows)).encode(), digest_size=16).hexdigest()


def model_fingerprint(model: torch.nn.Module) -> str:
    """Identify trained weights, including batch-norm statistics."""
    digest = hashlib.blake2b(digest_size=16)
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()
