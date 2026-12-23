"""Stage 4: Grad-CAM figure and shortcut audit.

    python -m waferlens.explain --out artifacts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from waferlens.audit import SPATIAL_CLASSES, shortcut_audit
from waferlens.constants import CLASS_TO_INDEX, KNOWN_CLASSES, OOD_CLASS
from waferlens.data.dataset import WaferArrays, build_arrays
from waferlens.data.encode import encode_batch, resize_nearest
from waferlens.gradcam import grad_cam
from waferlens.model import WaferNetMini
from waferlens.prepare import load_prepared
from waferlens.reports import write_report
from waferlens.train import load_checkpoint, predict_logits

WAFER_COLORS = ListedColormap(["#ffffff", "#d5dae0", "#1f3a5f"])  # no die, pass, fail


def cam_focus(cam: torch.Tensor, maps: torch.Tensor) -> float:
    """Mean heat on failing dies over mean heat on all dies.

    1 means the heatmap ignores failures; above 1 means it favours them.
    """
    on_fail = cam[maps == 2].mean()
    on_wafer = cam[maps > 0].mean()
    return float(on_fail / on_wafer) if on_wafer > 0 else 0.0


def draw_gradcam(model: WaferNetMini, frame, device: str, path: Path, columns: int = 3) -> None:
    """One row per class, Donut last: wafers beside their heatmaps."""
    names = [n for n in (*KNOWN_CLASSES, OOD_CLASS) if (frame["label"] == n).any()]
    fig, axes = plt.subplots(
        len(names), 2 * columns, figsize=(2.1 * columns * 2, 2.25 * len(names)), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for row, name in enumerate(names):
        maps = build_arrays(frame[frame["label"] == name].head(columns)).maps
        x = encode_batch(maps.to(device))
        cams = grad_cam(model, x).cpu()
        with torch.no_grad():
            predicted = model(x).argmax(1).tolist()
        for i in range(len(maps)):
            left, right = axes[row, 2 * i], axes[row, 2 * i + 1]
            left.imshow(maps[i].numpy(), cmap=WAFER_COLORS, vmin=0, vmax=2, interpolation="nearest")
            left.set_title(f"true: {name}", fontsize=8)
            right.imshow(maps[i].numpy(), cmap=WAFER_COLORS, vmin=0, vmax=2, interpolation="nearest")
            right.imshow(cams[i].numpy(), cmap="magma", vmin=0, vmax=1, alpha=0.6)
            right.set_title(f"pred: {KNOWN_CLASSES[predicted[i]]}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="waferlens.explain", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--per-class", type=int, default=500, help="most test wafers per class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    frame, source = load_prepared(args.out)
    model, _ = load_checkpoint(Path(args.out) / "models" / "wafernet.pth")
    model.to(args.device)

    held_out = frame[frame["split"].isin(("test", "ood_test"))].sample(frac=1, random_state=args.seed)
    figure = Path(args.out) / "reports" / "gradcam.png"
    draw_gradcam(model, held_out, args.device, figure)

    test = held_out[held_out["split"] == "test"].groupby("label").head(args.per_class)
    labels = test["label"].map(CLASS_TO_INDEX).to_numpy()

    def predict(wafers) -> np.ndarray:
        maps = torch.from_numpy(np.stack([resize_nearest(w) for w in wafers]))
        arrays = WaferArrays(maps, torch.zeros(len(maps), dtype=torch.int64))
        return predict_logits(model, arrays).argmax(1).numpy()

    report = shortcut_audit(predict, list(test["wafer_map"]), labels, args.seed)
    report["gradcam_focus"] = {}
    for name in SPATIAL_CLASSES:
        maps = build_arrays(test[test["label"] == name].head(64)).maps.to(args.device)
        target = torch.full((len(maps),), CLASS_TO_INDEX[name])
        report["gradcam_focus"][name] = cam_focus(grad_cam(model, encode_batch(maps), target), maps)

    print(f"wrote {figure}\nwrote {write_report(args.out, 'shortcut_report', report, source)}")
    print(
        f"spatial_retention={report['spatial_retention']}  "
        f"control_retention={report['control_retention']}"
    )


if __name__ == "__main__":
    main()
