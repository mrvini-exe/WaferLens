"""Names and paths shared by the quantization stages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import onnx

METHODS = ("minmax", "percentile", "entropy")
FP32 = "fp32"
VARIANTS = (FP32, *METHODS)


def fp32_path(out: str | Path) -> Path:
    return Path(out) / "models" / "wafernet.onnx"


def int8_path(out: str | Path, method: str) -> Path:
    return Path(out) / "models" / f"wafernet_int8_{method}.onnx"


def variant_path(out: str | Path, variant: str) -> Path:
    return fp32_path(out) if variant == FP32 else int8_path(out, variant)


def load_metadata(model: onnx.ModelProto) -> dict:
    return {p.key: json.loads(p.value) for p in model.metadata_props}


def set_metadata(model: onnx.ModelProto, values: dict) -> None:
    onnx.helper.set_model_props(model, {k: json.dumps(v) for k, v in values.items()})


def graph_digest(model: onnx.ModelProto) -> str:
    """Identify what a model computes. Metadata is left out, so thresholds can
    be stored in the file later without making it look like another model."""
    graph = model.graph.SerializeToString(deterministic=True)
    return hashlib.blake2b(graph, digest_size=16).hexdigest()
