"""Benchmark the C++ ONNX Runtime pipeline: FP32 against INT8 at 1, 2 and 4 threads.

    python -m waferlens.ort_bench --out artifacts --int8 percentile

Needs a Release build of cpp/bench/ort_bench.cpp. There are two ways to spend
threads, and both are measured: more workers that each run one wafer
(throughput), or more threads inside one inference (latency).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from waferlens.quant.common import FP32, METHODS, variant_path
from waferlens.reports import write_report

THREADS = ((1, 1), (2, 1), (4, 1), (1, 2), (1, 4))  # (workers, threads inside each inference)


class Config(NamedTuple):
    model: str
    workers: int
    intra: int


def measure(program: Path, model: Path, maps: Path, config: Config, wafers: int) -> dict:
    command = [
        str(program), "--model", str(model), "--maps", str(maps), "--workers", str(config.workers),
        "--intra", str(config.intra), "--wafers", str(wafers),
    ]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0 or "not a Release build" in done.stderr:
        raise RuntimeError(f"{' '.join(command)} failed: {done.stderr.strip()}")
    return json.loads(done.stdout)


def run_grid(
    configs: Sequence[Config],
    repeats: int,
    seed: int,
    measure: Callable[[Config], dict],
    burn_in: int = 0,
) -> dict[Config, list[dict]]:
    """Run every configuration once per round, in a new random order each round.

    Back-to-back repeats would let a warming CPU favour whatever runs first. The
    first ``burn_in`` rounds are thrown away: a cool laptop CPU boosts for some
    seconds before it settles at its power limit.
    """
    results: dict[Config, list[dict]] = {c: [] for c in configs}
    rng = random.Random(seed)
    for number in range(burn_in + repeats):
        for config in rng.sample(list(configs), len(configs)):
            result = measure(config)
            if number >= burn_in:
                results[config].append(result)
    return results


def _spread(values: list[float]) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def summarize(runs: list[dict]) -> dict:
    """Median over the repeats, with the range next to it."""
    summary: dict = {}
    for name in ("service_ms", "queue_wait_ms"):
        summary[name] = {k: _spread([r[name][k] for r in runs]) for k in ("p50", "p95", "p99")}
    for name in ("wafers_per_second", "peak_rss_mib"):
        summary[name] = _spread([r[name] for r in runs])
    return summary


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def system_info() -> dict:
    cpuinfo = _read("/proc/cpuinfo") or ""
    names = [line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if "model name" in line]
    return {
        "cpu": names[0] if names else "unknown",
        "logical_cpus": os.cpu_count(),
        "governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "load_average_before": os.getloadavg()[0],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.ort_bench", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--program", type=Path, default=Path("build-release/cpp/ort_bench"))
    parser.add_argument("--int8", choices=METHODS, required=True)
    parser.add_argument("--wafers", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--burn-in", type=int, default=2, help="rounds to throw away")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    out = Path(args.out)
    system = system_info()

    # Real wafers in a format the C++ program reads.
    maps = out / "cache" / "bench_maps.npy"
    maps.parent.mkdir(parents=True, exist_ok=True)
    np.save(maps, np.load(out / "calibration" / "calib_maps.npz")["maps"])

    configs = [Config(m, w, i) for m in (FP32, args.int8) for w, i in THREADS]
    results = run_grid(
        configs,
        args.repeats,
        args.seed,
        lambda c: measure(args.program, variant_path(out, c.model), maps, c, args.wafers),
        args.burn_in,
    )
    rows = [
        {"model": c.model, "workers": c.workers, "intra_op_threads": c.intra, **summarize(runs)}
        for c, runs in results.items()
    ]
    source = json.loads((out / "models" / "metadata.json").read_text())["data_source"]
    payload = {
        "system": system,
        "wafers_per_run": args.wafers,
        "repeats": args.repeats,
        "burn_in_rounds": args.burn_in,
        "batch_size": 1,
        "queue_capacity": 32,
        "results": rows,
    }
    print(f"wrote {write_report(out, 'ort_bench', payload, source)}")
    for r in rows:
        s = r["service_ms"]
        print(
            f"{r['model']:10s} workers={r['workers']} intra={r['intra_op_threads']} "
            f"p50={s['p50']['median']:.3f} p95={s['p95']['median']:.3f} p99={s['p99']['median']:.3f} ms "
            f"{r['wafers_per_second']['median']:.0f}/s rss={r['peak_rss_mib']['median']:.1f} MiB"
        )


if __name__ == "__main__":
    main()
