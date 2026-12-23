"""Stage 2: train WaferNet-Mini and keep the best validation epoch.

    python -m waferlens.train --out artifacts --epochs 30
"""

from __future__ import annotations

import argparse
import copy
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from waferlens.constants import KNOWN_CLASSES
from waferlens.data.dataset import WaferArrays, build_arrays, iterate_batches
from waferlens.losses import FocalLoss, effective_number_weights
from waferlens.metrics import classification_report
from waferlens.model import WaferNetMini
from waferlens.prepare import Prepared, load_prepared
from waferlens.provenance import StaleArtifactError
from waferlens.reports import write_report


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 256
    max_lr: float = 3e-3
    weight_decay: float = 1e-4
    focal_gamma: float = 2.0
    class_beta: float = 0.999
    seed: int = 42


@dataclass(frozen=True)
class TrainResult:
    model: WaferNetMini  # best epoch, eval mode, on CPU
    history: list[dict]
    best_epoch: int
    best_val_macro_f1: float


@torch.no_grad()
def predict_logits(model: torch.nn.Module, arrays: WaferArrays, batch_size: int = 256) -> torch.Tensor:
    """Logits for every wafer, in order, on the CPU. Leaves the model in eval mode."""
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(x.to(device)).cpu() for x, _ in iterate_batches(arrays, batch_size)])


def fit(
    train: WaferArrays,
    val: WaferArrays,
    config: TrainConfig,
    device: str,
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Train with focal loss, AdamW and a one-cycle schedule."""
    for name, arrays in (("train", train), ("val", val)):
        if (arrays.labels < 0).any():
            raise ValueError(f"The {name} split contains open-set (Donut) wafers")

    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model = WaferNetMini().to(device)
    train, val = train.to(device), val.to(device)
    criterion = FocalLoss(
        effective_number_weights(train.class_counts(), config.class_beta), config.focal_gamma
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.max_lr, weight_decay=config.weight_decay
    )
    # A small final batch gives noisy batch-norm statistics, so it is dropped.
    steps = max(1, len(train) // config.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.max_lr, epochs=config.epochs, steps_per_epoch=steps
    )
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    val_truth = val.labels.cpu().numpy()
    history, best_state, best = [], None, {"val_macro_f1": -1.0, "epoch": 0}
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        batches = iterate_batches(train, config.batch_size, generator, augment=True)
        for _, (x, y) in zip(range(steps), batches):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.split(":")[0], enabled=use_amp):
                logits = model(x)
            loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.detach()

        pred = predict_logits(model, val).argmax(1).numpy()
        scores = classification_report(val_truth, pred, KNOWN_CLASSES)
        entry = {
            "epoch": epoch,
            "train_loss": total.item() / steps,
            "val_macro_f1": scores["macro_f1"],
            "val_accuracy": scores["accuracy"],
            "seconds": round(time.perf_counter() - started, 2),
        }
        history.append(entry)
        log("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items()))
        if entry["val_macro_f1"] > best["val_macro_f1"]:
            best, best_state = entry, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return TrainResult(model.cpu().eval(), history, best["epoch"], best["val_macro_f1"])


def save_checkpoint(
    path: str | Path, result: TrainResult, config: TrainConfig, data_fingerprint: str
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "config": asdict(config),
        "classes": list(KNOWN_CLASSES),
        "best_epoch": result.best_epoch,
        "best_val_macro_f1": result.best_val_macro_f1,
        "data_fingerprint": data_fingerprint,
    }
    torch.save({"state_dict": result.model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str | Path) -> tuple[WaferNetMini, dict]:
    """Load a checkpoint on the CPU in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["meta"]["classes"] != list(KNOWN_CLASSES):
        raise ValueError(f"{path} was trained with a different class order")
    model = WaferNetMini()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint["meta"]


def load_trained(out: str | Path, prepared: Prepared) -> tuple[WaferNetMini, dict]:
    """Load the checkpoint in ``out``, but only if it was trained on this split.

    With any other split, wafers it was trained on could now be test wafers.
    """
    model, meta = load_checkpoint(Path(out) / "models" / "wafernet.pth")
    if meta["data_fingerprint"] != prepared.fingerprint:
        raise StaleArtifactError(
            "wafernet.pth was trained on a different split of the data. "
            "Run `python -m waferlens.train` again."
        )
    return model, meta


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(prog="waferlens.train", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--max-lr", type=float, default=defaults.max_lr)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, max_lr=args.max_lr, seed=args.seed
    )
    prepared = load_prepared(args.out)
    frame, source, _ = prepared
    train, val = (build_arrays(frame[frame["split"] == s]) for s in ("train", "val"))
    print(f"training on {len(train)} wafers, validating on {len(val)}, device={args.device}")
    result = fit(train, val, config, args.device)
    save_checkpoint(Path(args.out) / "models" / "wafernet.pth", result, config, prepared.fingerprint)
    report = {
        "config": asdict(config),
        "device": args.device,
        "best_epoch": result.best_epoch,
        "best_val_macro_f1": result.best_val_macro_f1,
        "history": result.history,
    }
    print(f"wrote {write_report(args.out, 'train_report', report, source)}")


if __name__ == "__main__":
    main()
