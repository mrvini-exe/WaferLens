"""Compare FP32 and INT8 models: accuracy, calibration and file size.

    python -m waferlens.quant.report --out artifacts
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from waferlens.calibration import expected_calibration_error, fit_temperature
from waferlens.constants import KNOWN_CLASSES
from waferlens.metrics import classification_report
from waferlens.quant.common import FP32, VARIANTS, fp32_path, variant_path
from waferlens.quant.infer import load_logits
from waferlens.reports import write_report


def ece(logits: torch.Tensor, labels: torch.Tensor) -> float:
    confidence, pred = logits.softmax(1).max(1)
    return expected_calibration_error(confidence.numpy(), (pred == labels).numpy())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.quant.report", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args(argv)
    cached = load_logits(args.out)
    labels = cached.labels["test"]
    fp32_pred = cached.logits[FP32]["test"].argmax(1)
    fp32_right = fp32_pred == labels
    fp32_temperature = fit_temperature(cached.logits[FP32]["calib"], cached.labels["calib"])

    variants = {}
    for name in VARIANTS:
        logits = cached.logits[name]["test"]
        pred = logits.argmax(1)
        right = pred == labels
        temperature = fit_temperature(cached.logits[name]["calib"], cached.labels["calib"])
        scores = classification_report(labels.numpy(), pred.numpy(), KNOWN_CLASSES)
        calib_pred = cached.logits[name]["calib"].argmax(1)
        on_calib = classification_report(
            cached.labels["calib"].numpy(), calib_pred.numpy(), KNOWN_CLASSES
        )
        size = variant_path(args.out, name).stat().st_size
        variants[name] = {
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
            "calib_macro_f1": on_calib["macro_f1"],  # for choosing a model without using test
            "f1_per_class": {c: s["f1"] for c, s in scores["per_class"].items()},
            "ece": {
                "uncalibrated": ece(logits, labels),
                "fp32_temperature": ece(logits / fp32_temperature, labels),
                "refit_temperature": ece(logits / temperature, labels),
            },
            "temperature": temperature,
            "vs_fp32": {
                "predictions_changed": int((pred != fp32_pred).sum()),
                "wrong_to_right": int((right & ~fp32_right).sum()),
                "right_to_wrong": int((~right & fp32_right).sum()),
            },
            "file_bytes": size,
            "size_ratio": fp32_path(args.out).stat().st_size / size,
        }
    payload = {"test_wafers": len(labels), "calib_wafers": len(cached.labels["calib"]), "variants": variants}
    print(f"wrote {write_report(args.out, 'quant_report', payload, cached.data_source)}")
    for name, v in variants.items():
        print(
            f"{name:10s} acc={v['accuracy']:.4f} f1={v['macro_f1']:.4f} "
            f"ece={v['ece']['uncalibrated']:.4f}->{v['ece']['refit_temperature']:.4f} "
            f"calib_f1={v['calib_macro_f1']:.4f} "
            f"changed={v['vs_fp32']['predictions_changed']} bytes={v['file_bytes']}"
        )


if __name__ == "__main__":
    main()
