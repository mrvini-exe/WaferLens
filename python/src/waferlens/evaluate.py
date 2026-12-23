"""Stage 3: test metrics, calibration and open-set detection.

    python -m waferlens.evaluate --out artifacts

The temperature and the energy threshold are fitted on ``calib`` only, then
applied to ``test`` and ``ood_test``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from waferlens.calibration import expected_calibration_error, fit_temperature
from waferlens.constants import KNOWN_CLASSES
from waferlens.data.dataset import build_arrays
from waferlens.metrics import classification_report
from waferlens.ood import auroc, energy_score, energy_threshold, fpr_at_id_tpr, max_softmax_score
from waferlens.prepare import load_prepared
from waferlens.provenance import model_fingerprint
from waferlens.reports import write_report
from waferlens.train import load_trained, predict_logits


def _ece(logits: torch.Tensor, labels: torch.Tensor) -> float:
    confidence, pred = logits.softmax(1).max(1)
    return expected_calibration_error(confidence.numpy(), (pred == labels).numpy())


def _separation(known: np.ndarray, unknown: np.ndarray, is_defect: np.ndarray) -> dict:
    return {
        "auroc": auroc(known, unknown),
        "auroc_vs_defects_only": auroc(known[is_defect], unknown),
        "fpr_at_95_tpr": fpr_at_id_tpr(known, unknown, 0.95),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="waferlens.evaluate", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    models = Path(args.out) / "models"
    prepared = load_prepared(args.out)
    frame, source, _ = prepared
    model, _ = load_trained(args.out, prepared)
    model.to(args.device)

    arrays = {s: build_arrays(frame[frame["split"] == s]) for s in ("calib", "test", "ood_test")}
    logits = {s: predict_logits(model, a) for s, a in arrays.items()}
    labels = arrays["test"].labels

    # Fit on calib, report on test.
    temperature = fit_temperature(logits["calib"], arrays["calib"].labels)
    threshold = energy_threshold(energy_score(logits["calib"]).numpy())

    eval_report = {
        "test": classification_report(labels.numpy(), logits["test"].argmax(1).numpy(), KNOWN_CLASSES),
        "calibration": {
            "temperature": temperature,
            "ece_before": _ece(logits["test"], labels),
            "ece_after": _ece(logits["test"] / temperature, labels),
        },
    }

    energy = {s: energy_score(logits[s]).numpy() for s in ("test", "ood_test")}
    softmax = {s: max_softmax_score(logits[s]).numpy() for s in ("test", "ood_test")}
    is_defect = labels.numpy() != KNOWN_CLASSES.index("none")
    kept = energy["test"] <= threshold
    ood_report = {
        "energy_threshold": threshold,
        "donut_wafers": len(energy["ood_test"]),
        "donut_flagged": float((energy["ood_test"] > threshold).mean()),
        "known_kept": float(kept.mean()),
        "known_kept_per_class": {
            name: float(kept[labels.numpy() == i].mean()) for i, name in enumerate(KNOWN_CLASSES)
        },
        "donut_predicted_as": {
            name: int((logits["ood_test"].argmax(1) == i).sum()) for i, name in enumerate(KNOWN_CLASSES)
        },
        "energy": _separation(energy["test"], energy["ood_test"], is_defect),
        "max_softmax": _separation(softmax["test"], softmax["ood_test"], is_defect),
    }

    saved = {
        "temperature": temperature,
        "energy_threshold": threshold,
        "model_fingerprint": model_fingerprint(model),
    }
    (models / "calibration.json").write_text(json.dumps(saved, indent=2) + "\n")
    for name, report in (("eval_report", eval_report), ("ood_report", ood_report)):
        print(f"wrote {write_report(args.out, name, report, source)}")
    print(
        f"macro_f1={eval_report['test']['macro_f1']:.4f}  "
        f"ece={eval_report['calibration']['ece_before']:.4f}->"
        f"{eval_report['calibration']['ece_after']:.4f}  "
        f"donut_auroc={ood_report['energy']['auroc']:.4f}"
    )


if __name__ == "__main__":
    main()
