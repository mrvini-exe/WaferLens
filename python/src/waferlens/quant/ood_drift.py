"""How INT8 changes open-set detection, for the energy and max-softmax scores.

    python -m waferlens.quant.ood_drift --out artifacts

Accuracy depends only on which logit is largest. An open-set threshold depends
on the actual value of a score, so it can move even when accuracy does not.
Thresholds are fitted on ``calib``; Donut is only ever measured.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import onnx
import torch

from waferlens.constants import KNOWN_CLASSES, OOD_CLASS
from waferlens.data.dataset import build_arrays, iterate_batches
from waferlens.fold import FoldedNet, LayerSpec
from waferlens.ood import auroc, energy_score, energy_threshold, fpr_at_id_tpr, msp_score
from waferlens.prepare import load_prepared
from waferlens.quant.common import FP32, VARIANTS, int8_path
from waferlens.quant.infer import SPLITS, load_logits
from waferlens.quant.qdq import QuantizedLayer, read_quantized_layers
from waferlens.reports import write_report
from waferlens.wlbin import read_wlbin


def _energy(logits: torch.Tensor) -> np.ndarray:
    return energy_score(logits.double()).numpy()


SCORES = {"energy": _energy, "max_softmax": msp_score}


def operating_point(known: np.ndarray, unknown: np.ndarray, threshold: float) -> dict:
    return {
        "threshold": threshold,
        "known_kept": float((known <= threshold).mean()),
        "donut_flagged": float((unknown > threshold).mean()),
    }


def auroc_drift_interval(
    reference: tuple[np.ndarray, np.ndarray],
    changed: tuple[np.ndarray, np.ndarray],
    seed: int,
    resamples: int = 200,
) -> list[float]:
    """95% bootstrap interval of ``auroc(changed) - auroc(reference)``.

    Both models score the same resampled wafers, so the noise they share
    cancels and only the drift remains.
    """
    rng = np.random.default_rng(seed)
    drifts = []
    for _ in range(resamples):
        k = rng.integers(0, len(reference[0]), len(reference[0]))
        u = rng.integers(0, len(reference[1]), len(reference[1]))
        drifts.append(auroc(changed[0][k], changed[1][u]) - auroc(reference[0][k], reference[1][u]))
    return [float(q) for q in np.quantile(drifts, [0.025, 0.975])]


def clipped_logits(
    layers: Sequence[LayerSpec],
    quantized: Sequence[QuantizedLayer],
    batches: Iterable[torch.Tensor],
) -> torch.Tensor:
    """FP32 logits with every layer output limited to its INT8 range, unrounded.

    INT8 does two things to an activation: it rounds, and it clips. This keeps
    only the clipping.
    """
    out = []
    for x in batches:
        for spec, q in zip(layers, quantized, strict=True):
            x = FoldedNet([spec])(x)
            zero, scale = int(q.output.zero_point), float(q.output.scale)
            x = x.clamp((q.output.low - zero) * scale, (q.output.high - zero) * scale)
        out.append(x)
    return torch.cat(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.quant.ood_drift", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=200)
    args = parser.parse_args(argv)
    cached = load_logits(args.out)
    labels = cached.labels["test"].numpy()
    is_defect = labels != KNOWN_CLASSES.index("none")
    scores = {
        name: {v: {s: score(cached.logits[v][s]) for s in SPLITS} for v in VARIANTS}
        for name, score in SCORES.items()
    }

    variants: dict[str, dict] = {v: {} for v in VARIANTS}
    for name, by_variant in scores.items():
        base = by_variant[FP32]
        base_auroc = auroc(base["test"], base["ood_test"])
        base_threshold = energy_threshold(base["calib"])
        for variant, s in by_variant.items():
            value = auroc(s["test"], s["ood_test"])
            refit = energy_threshold(s["calib"])
            variants[variant][name] = {
                "auroc": value,
                "auroc_drift": value - base_auroc,
                "auroc_drift_95ci": auroc_drift_interval(
                    (base["test"], base["ood_test"]),
                    (s["test"], s["ood_test"]),
                    args.seed,
                    args.resamples,
                ),
                "auroc_vs_defects_only": auroc(s["test"][is_defect], s["ood_test"]),
                "fpr_at_95_tpr": fpr_at_id_tpr(s["test"], s["ood_test"], 0.95),
                "mean_abs_score_change": float(np.abs(s["test"] - base["test"]).mean()),
                "fp32_threshold": operating_point(s["test"], s["ood_test"], base_threshold),
                "refit_threshold": operating_point(s["test"], s["ood_test"], refit),
                "calib_kept_after_refit": float((s["calib"] <= refit).mean()),
            }

    # Why the energy score fails: compare its typical value per class.
    fp32_energy = scores["energy"][FP32]
    medians = {c: float(np.median(fp32_energy["test"][labels == i])) for i, c in enumerate(KNOWN_CLASSES)}
    medians[OOD_CLASS] = float(np.median(fp32_energy["ood_test"]))
    # Is a change caused by clipping or by rounding? Entropy clips hardest.
    _, layers = read_wlbin(Path(args.out) / "models" / "wafernet.wlbin")
    limits = read_quantized_layers(onnx.load(int8_path(args.out, "entropy")))
    frame = load_prepared(args.out).frame
    clipped = {}
    for split in ("test", "ood_test"):
        arrays = build_arrays(frame[frame["split"] == split])
        clipped[split] = clipped_logits(layers, limits, (x for x, _ in iterate_batches(arrays, 256)))
    ablation: dict = {
        name: {"auroc": auroc(score(clipped["test"]), score(clipped["ood_test"]))}
        for name, score in SCORES.items()
    }
    ablation["accuracy"] = float((clipped["test"].argmax(1).numpy() == labels).mean())

    payload = {
        "test_wafers": len(labels),
        "donut_wafers": len(fp32_energy["ood_test"]),
        "bootstrap_resamples": args.resamples,
        "fp32_median_energy": medians,
        "variants": variants,
        "fp32_with_entropy_clipping": ablation,
    }
    print(f"wrote {write_report(args.out, 'quant_ood_report', payload, cached.data_source)}")
    for variant, entry in variants.items():
        for name, e in entry.items():
            low, high = e["auroc_drift_95ci"]
            print(
                f"{variant:10s} {name:11s} auroc={e['auroc']:.4f} drift={e['auroc_drift']:+.4f} "
                f"[{low:+.4f}, {high:+.4f}] kept={e['refit_threshold']['known_kept']:.4f} "
                f"flagged={e['refit_threshold']['donut_flagged']:.4f}"
            )
    print(f"FP32 with only Entropy's clipping: {ablation}")


if __name__ == "__main__":
    main()
