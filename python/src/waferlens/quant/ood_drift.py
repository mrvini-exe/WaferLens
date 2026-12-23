"""How INT8 changes open-set detection, for the energy and max-softmax scores.

    python -m waferlens.quant.ood_drift --out artifacts

Accuracy depends only on which logit is largest. An open-set threshold depends
on the actual value of a score, so it can move even when accuracy does not.
Thresholds are fitted on ``calib``; Donut is only ever measured.
"""

from __future__ import annotations

import argparse
from collections.abc import Collection, Iterable, Sequence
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
    lots: tuple[np.ndarray, np.ndarray],
    seed: int,
    resamples: int = 200,
) -> list[float]:
    """95% bootstrap interval of ``auroc(changed) - auroc(reference)``.

    Both models score the same resampled wafers, so the noise they share
    cancels and only the drift remains. Whole lots are drawn, because wafers of
    one lot are alike and do not count as independent observations.
    """
    rng = np.random.default_rng(seed)
    names, index = np.unique(np.concatenate(lots), return_inverse=True)
    known_lot, unknown_lot = index[: len(lots[0])], index[len(lots[0]) :]
    drifts = []
    for _ in range(resamples):
        drawn = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        k = np.repeat(np.arange(len(known_lot)), drawn[known_lot])
        u = np.repeat(np.arange(len(unknown_lot)), drawn[unknown_lot])
        drifts.append(auroc(changed[0][k], changed[1][u]) - auroc(reference[0][k], reference[1][u]))
    return [float(q) for q in np.quantile(drifts, [0.025, 0.975])]


def clipped_logits(
    layers: Sequence[LayerSpec],
    quantized: Sequence[QuantizedLayer],
    batches: Iterable[torch.Tensor],
    which: Collection[int] | None = None,
) -> torch.Tensor:
    """FP32 logits with layer outputs limited to their INT8 range, unrounded.

    INT8 does two things to an activation: it rounds, and it clips. This keeps
    only the clipping, in all layers or in those listed in ``which``.
    """
    out = []
    for x in batches:
        for i, (spec, q) in enumerate(zip(layers, quantized, strict=True)):
            x = FoldedNet([spec])(x)
            if which is not None and i not in which:
                continue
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
    frame = load_prepared(args.out).frame
    parts = {s: frame[frame["split"] == s] for s in ("test", "ood_test")}
    lots = (parts["test"]["lot_name"].to_numpy(), parts["ood_test"]["lot_name"].to_numpy())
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
                    lots,
                    args.seed,
                    args.resamples,
                ),
                "auroc_vs_none_only": auroc(s["test"][~is_defect], s["ood_test"]),
                "auroc_vs_defects_only": auroc(s["test"][is_defect], s["ood_test"]),
                "fpr_at_95_tpr": fpr_at_id_tpr(s["test"], s["ood_test"], 0.95),
                "mean_abs_score_change": float(np.abs(s["test"] - base["test"]).mean()),
                "fp32_threshold": operating_point(s["test"], s["ood_test"], base_threshold),
                "refit_threshold": operating_point(s["test"], s["ood_test"], refit),
                "calib_kept_after_refit": float((s["calib"] <= refit).mean()),
            }

    # Why the scores behave as they do: typical values per class.
    fp32_energy = scores["energy"][FP32]
    top = {v: {s: cached.logits[v][s].amax(1).numpy() for s in parts} for v in VARIANTS}

    def medians(values: dict) -> dict:
        by_class = {c: float(np.median(values["test"][labels == i])) for i, c in enumerate(KNOWN_CLASSES)}
        return by_class | {OOD_CLASS: float(np.median(values["ood_test"]))}

    # Is a change caused by clipping or by rounding? Entropy clips hardest.
    _, layers = read_wlbin(Path(args.out) / "models" / "wafernet.wlbin")
    limits = read_quantized_layers(onnx.load(int8_path(args.out, "entropy")))
    last_conv = max(i for i, spec in enumerate(layers) if spec.op == "conv2d")
    arrays = {s: build_arrays(part) for s, part in parts.items()}
    ablation: dict[str, dict] = {}
    for name, which in (("all_layers", None), ("last_conv_only", {last_conv})):
        clipped = {
            s: clipped_logits(layers, limits, (x for x, _ in iterate_batches(a, 256)), which)
            for s, a in arrays.items()
        }
        ablation[name] = {
            key: {"auroc": auroc(score(clipped["test"]), score(clipped["ood_test"]))}
            for key, score in SCORES.items()
        }
        ablation[name]["accuracy"] = float((clipped["test"].argmax(1).numpy() == labels).mean())

    payload = {
        "test_wafers": len(labels),
        "donut_wafers": len(fp32_energy["ood_test"]),
        "bootstrap_resamples": args.resamples,
        "bootstrap_unit": "lot",
        "fp32_median_energy": medians(fp32_energy),
        "median_top_logit": {v: medians(top[v]) for v in VARIANTS},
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
    for name, entry in ablation.items():
        print(f"FP32 with Entropy's clipping, {name}: {entry}")


if __name__ == "__main__":
    main()
