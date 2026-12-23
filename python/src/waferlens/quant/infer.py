"""Run FP32 and INT8 models over calib, test and ood_test, and cache the logits.

    python -m waferlens.quant.infer --out artifacts

Every quantization report reads this cache, so they all describe the same runs.

Also fits each model's temperature and open-set thresholds on ``calib`` and
stores them in its ONNX metadata, which is where the C++ pipeline reads them.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

from waferlens.calibration import fit_temperature
from waferlens.data.dataset import WaferArrays, build_arrays, iterate_batches
from waferlens.ood import energy_score, energy_threshold, msp_score
from waferlens.prepare import load_prepared
from waferlens.provenance import StaleArtifactError
from waferlens.quant.common import (
    FP32,
    VARIANTS,
    fp32_path,
    graph_digest,
    load_metadata,
    set_metadata,
    variant_path,
)
from waferlens.train import load_trained

SPLITS = ("calib", "test", "ood_test")
BATCH = 128


class CachedLogits(NamedTuple):
    logits: dict[str, dict[str, torch.Tensor]]  # variant, then split
    labels: dict[str, torch.Tensor]
    data_source: str


def cache_path(out: str | Path) -> Path:
    return Path(out) / "cache" / "quant_logits.npz"


def run_model(path: Path, arrays: WaferArrays, threads: int) -> np.ndarray:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    batches = [session.run(["logits"], {"input": x.numpy()})[0] for x, _ in iterate_batches(arrays, BATCH)]
    return np.concatenate(batches)


def store_operating_point(
    path: Path, logits: torch.Tensor, labels: torch.Tensor, keep_existing: bool
) -> None:
    """Fit temperature and thresholds on ``calib`` and write them into the file.

    ``keep_existing`` is for the FP32 model, whose values come from training.
    """
    model = onnx.load(path)
    fitted = {
        "temperature": fit_temperature(logits, labels),
        "energy_threshold": energy_threshold(energy_score(logits.double()).numpy()),
        "msp_threshold": energy_threshold(msp_score(logits)),
    }
    before = load_metadata(model)
    set_metadata(model, fitted | before if keep_existing else before | fitted)
    onnx.save(model, path)


def load_logits(out: str | Path) -> CachedLogits:
    """Read the cache, but only if it was made with the current model files."""
    path = cache_path(out)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python -m waferlens.quant.infer` first")
    with np.load(path) as z:
        for variant in VARIANTS:
            if str(z[f"digest/{variant}"]) != graph_digest(onnx.load(variant_path(out, variant))):
                raise StaleArtifactError(
                    f"Cached logits belong to another {variant} model. "
                    "Run `python -m waferlens.quant.infer` again."
                )
        logits = {v: {s: torch.from_numpy(z[f"{v}/{s}"]) for s in SPLITS} for v in VARIANTS}
        labels = {s: torch.from_numpy(z[f"labels/{s}"]) for s in SPLITS}
        return CachedLogits(logits, labels, str(z["data_source"]))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.quant.infer", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    prepared = load_prepared(args.out)
    load_trained(args.out, prepared)  # refuses a split the model was not trained on
    frame = prepared.frame
    arrays = {s: build_arrays(frame[frame["split"] == s]) for s in SPLITS}
    content = {"data_source": prepared.data_source}
    del frame
    content |= {f"labels/{s}": a.labels.numpy() for s, a in arrays.items()}
    fp32_digest = graph_digest(onnx.load(fp32_path(args.out)))
    for variant in VARIANTS:
        path = variant_path(args.out, variant)
        model = onnx.load(path)
        if variant != FP32 and load_metadata(model).get("fp32_digest") != fp32_digest:
            raise StaleArtifactError(f"{path} was not made from {fp32_path(args.out)}; quantize again")
        content[f"digest/{variant}"] = graph_digest(model)
        for split, data in arrays.items():
            content[f"{variant}/{split}"] = run_model(path, data, args.threads)
        store_operating_point(
            path,
            torch.from_numpy(content[f"{variant}/calib"]),
            arrays["calib"].labels,
            keep_existing=variant == FP32,
        )
        print(f"{variant}: done")
    np.savez(cache_path(args.out), **content)
    print(f"wrote {cache_path(args.out)}")


if __name__ == "__main__":
    main()
