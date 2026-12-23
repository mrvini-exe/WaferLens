"""Stage 5: fold, export and verify the model for C++.

    python -m waferlens.export --out artifacts

Writes ONNX, ``.wlbin``, golden tensors and INT8 calibration maps. Every parity
gate must pass before any model file is written.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from waferlens.constants import CLASS_TO_INDEX, KNOWN_CLASSES, OOD_CLASS
from waferlens.data.dataset import build_arrays
from waferlens.data.encode import encode_batch
from waferlens.fold import FoldedNet, fold_model
from waferlens.onnx_export import build_onnx
from waferlens.prepare import load_prepared
from waferlens.provenance import StaleArtifactError, model_fingerprint
from waferlens.reports import write_report
from waferlens.train import load_trained
from waferlens.wlbin import write_wlbin

GOLDEN_SAMPLES = 32
GOLDEN_LAYER_SAMPLES = 4  # layer outputs are large, so only the first few are kept
CALIBRATION_PER_CLASS = 64


class ParityError(RuntimeError):
    """Two versions of the network disagree by more than the allowed bound."""


def check_parity(name: str, actual: np.ndarray, expected: np.ndarray, bound: float) -> dict:
    """Return the largest absolute difference, or raise if it reaches ``bound``."""
    diff = float(np.abs(actual - expected).max())
    if not diff < bound:  # written this way so that NaN fails
        raise ParityError(f"{name}: max_abs_diff {diff:.3e} is not below {bound:.0e}")
    return {"max_abs_diff": diff, "bound": bound}


def pick_golden(test: pd.DataFrame, seed: int) -> pd.DataFrame:
    """32 test wafers, taking turns between classes so that all are covered."""
    shuffled = test.sample(frac=1, random_state=seed)
    turn = shuffled.groupby("label").cumcount()
    order = np.lexsort((shuffled["label"].map(CLASS_TO_INDEX), turn))
    if len(shuffled) < GOLDEN_SAMPLES:
        raise ValueError(f"Need {GOLDEN_SAMPLES} test wafers, found {len(shuffled)}")
    return shuffled.iloc[order[:GOLDEN_SAMPLES]]


def write_golden(
    folder: Path, net: FoldedNet, x: torch.Tensor, labels: torch.Tensor, source: str
) -> None:
    """Save inputs, logits and layer outputs as little-endian float32 ``.npy``."""
    folder.mkdir(parents=True, exist_ok=True)

    def save(name: str, tensor: torch.Tensor) -> None:
        np.save(folder / name, np.ascontiguousarray(tensor.numpy(), dtype="<f4"))

    save("inputs.npy", x)
    save("logits.npy", net(x))
    np.save(folder / "labels.npy", labels.numpy().astype("<i4"))
    entries = []
    outputs = net.layer_outputs(x[:GOLDEN_LAYER_SAMPLES])
    for i, (spec, output) in enumerate(zip(net.layers, outputs)):
        file = f"layer_{i}_{spec.op}.npy"
        save(file, output)
        entries.append({"file": file, "op": spec.op, "relu": spec.relu, "shape": list(output.shape)})
    manifest = {
        "data_source": source,
        "reference": "PyTorch CPU float32, eval mode, batch norm folded",
        "samples": len(x),
        "layer_samples": GOLDEN_LAYER_SAMPLES,
        "layers": entries,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _run_onnx(model_bytes: bytes, x: torch.Tensor) -> np.ndarray:
    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    return session.run(["logits"], {"input": x.numpy()})[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="waferlens.export", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    models = out / "models"
    prepared = load_prepared(out)
    frame, source, _ = prepared
    model, meta = load_trained(out, prepared)
    calibration = json.loads((models / "calibration.json").read_text())
    if calibration["model_fingerprint"] != model_fingerprint(model):
        raise StaleArtifactError(
            "calibration.json belongs to a different model. "
            "Run `python -m waferlens.evaluate` again."
        )

    golden = build_arrays(pick_golden(frame[frame["split"] == "test"], args.seed))
    x = encode_batch(golden.maps)
    layers = fold_model(model)
    net = FoldedNet(layers)
    metadata = {
        "data_source": source,
        "classes": list(KNOWN_CLASSES),
        "open_set_class": OOD_CLASS,
        **calibration,
        "best_epoch": meta["best_epoch"],
    }
    onnx_bytes = build_onnx(layers, {k: json.dumps(v) for k, v in metadata.items()}).SerializeToString()

    exact = copy.deepcopy(model).double()
    with torch.no_grad():
        parity = {
            "folded_vs_unfolded_float64": check_parity(
                "folded vs unfolded (float64)",
                FoldedNet(fold_model(exact), torch.float64)(x.double()).numpy(),
                exact(x.double()).numpy(),
                bound=1e-6,
            ),
            "folded_vs_unfolded_float32": check_parity(
                "folded vs unfolded (float32)", net(x).numpy(), model(x).numpy(), bound=1e-4
            ),
            "onnxruntime_vs_folded_float32": check_parity(
                "ONNX Runtime vs folded", _run_onnx(onnx_bytes, x), net(x).numpy(), bound=1e-5
            ),
        }

    (models / "wafernet.onnx").write_bytes(onnx_bytes)
    write_wlbin(
        models / "wafernet.wlbin",
        layers,
        temperature=calibration["temperature"],
        energy_threshold=calibration["energy_threshold"],
    )
    (models / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_golden(out / "golden", net, x, golden.labels, source)

    calib = frame[frame["split"] == "calib"].sample(frac=1, random_state=args.seed)
    calib_maps = build_arrays(calib.groupby("label").head(CALIBRATION_PER_CLASS)).maps.numpy()
    (out / "calibration").mkdir(exist_ok=True)
    np.savez_compressed(out / "calibration" / "calib_maps.npz", maps=calib_maps)

    report = {
        "parity": parity,
        "largest_logit": float(net(x).abs().max()),
        "parameters": sum(a.size for s in layers for a in (s.weight, s.bias) if a is not None),
        "file_bytes": {
            f.name: f.stat().st_size for f in (models / "wafernet.onnx", models / "wafernet.wlbin")
        },
        "int8_calibration_wafers": len(calib_maps),
    }
    print(f"wrote {write_report(out, 'export_report', report, source)}")
    for name, result in parity.items():
        print(f"{name}: {result['max_abs_diff']:.2e} (bound {result['bound']:.0e})")


if __name__ == "__main__":
    main()
