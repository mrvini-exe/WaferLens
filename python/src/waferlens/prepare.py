"""Stage 1: load, deduplicate, split and cache the labelled wafers.

    python -m waferlens.prepare --data LSWMD.pkl --out artifacts
    python -m waferlens.prepare --synthetic --out /tmp/smoke
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from waferlens.data.dedup import deduplicate
from waferlens.data.loader import load_lswmd, normalize_frame
from waferlens.data.splits import split_by_lot, split_report
from waferlens.data.synthetic import make_synthetic_lswmd
from waferlens.provenance import data_fingerprint
from waferlens.reports import write_report


class Prepared(NamedTuple):
    frame: pd.DataFrame
    data_source: str
    fingerprint: str  # changes whenever any wafer changes split


def cache_path(out: str | Path) -> Path:
    return Path(out) / "cache" / "wafers.pkl"


def load_prepared(out: str | Path) -> Prepared:
    """Return the split table cached by this stage."""
    path = cache_path(out)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python -m waferlens.prepare` first")
    cached = pd.read_pickle(path)
    frame, source = cached["frame"], cached["data_source"]
    return Prepared(frame, source, data_fingerprint(frame, source))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="waferlens.prepare", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="path to LSWMD.pkl")
    source.add_argument("--synthetic", action="store_true", help="smoke test on fake wafers")
    parser.add_argument("--out", help="output folder (default: artifacts; required with --synthetic)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low-memory", action="store_true", help="slower, for machines under 8 GB")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.synthetic and not args.out:
        parser.error("--synthetic needs --out, to keep fake results away from artifacts/")
    out = args.out or "artifacts"

    if args.synthetic:
        frame, source = normalize_frame(make_synthetic_lswmd(seed=args.seed)), "synthetic"
    else:
        frame, source = load_lswmd(args.data, args.low_memory), "wm811k"
    unique, dedup = deduplicate(frame)
    split = split_by_lot(unique, seed=args.seed)

    path = cache_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"frame": split, "data_source": source}, path)
    report = {"seed": args.seed, "dedup": asdict(dedup), "splits": split_report(split)}
    print(f"wrote {write_report(out, 'data_report', report, source)}")
    print(split.groupby("split")["label"].value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
