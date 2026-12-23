"""Quantize the FP32 model to INT8 with AMD Quark, once per calibration method.

    .venv-quark/bin/python -m waferlens.quant.quantize --out artifacts

Runs in the separate Quark environment (scripts/setup_quark_env.sh). The output
is a QDQ graph of standard ONNX operators, so any ONNX Runtime can execute it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import onnx

from waferlens.quant.common import (
    METHODS,
    fp32_path,
    graph_digest,
    int8_path,
    load_metadata,
    set_metadata,
)
from waferlens.quant.reader import WaferCalibrationReader


def build_config(method: str):
    """Quark config: uint8 activations, int8 per-channel weights, float scales.

    Activations are asymmetric because everything after a ReLU is non-negative,
    and a symmetric range would never use half of its codes.
    """
    from quark.onnx import QConfig
    from quark.onnx.quantization.config.spec import (
        CalibMethod,
        Int8Spec,
        QLayerConfig,
        QuantGranularity,
        UInt8Spec,
    )

    calibration = {
        "minmax": CalibMethod.MinMax,
        "percentile": CalibMethod.Percentile,
        "entropy": CalibMethod.Entropy,
    }[method]
    return QConfig(
        global_config=QLayerConfig(
            activation=UInt8Spec(calibration_method=calibration),
            weight=Int8Spec(
                calibration_method=CalibMethod.MinMax, quant_granularity=QuantGranularity.Channel
            ),
        ),
    )


def quantize(source: Path, target: Path, calibration_maps: Path, method: str) -> None:
    from quark.onnx import ModelQuantizer

    reader = WaferCalibrationReader(calibration_maps)
    ModelQuantizer(build_config(method)).quantize_model(str(source), str(target), reader)

    model, original = onnx.load(target), onnx.load(source)
    # Temperature and thresholds describe the FP32 logits. `quant.infer` fits
    # new ones for each INT8 model.
    kept = ("data_source", "classes", "open_set_class")
    metadata = {k: v for k, v in load_metadata(original).items() if k in kept}
    metadata |= {
        "fp32_digest": graph_digest(original),
        "calibration_method": method,
        "calibration_wafers": len(reader),
        "quark_version": version("amd-quark"),
    }
    set_metadata(model, metadata)
    onnx.checker.check_model(model)
    onnx.save(model, target)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.quant.quantize", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args(argv)
    maps = Path(args.out) / "calibration" / "calib_maps.npz"
    for method in METHODS:
        target = int8_path(args.out, method)
        quantize(fp32_path(args.out), target, maps, method)
        print(f"wrote {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
