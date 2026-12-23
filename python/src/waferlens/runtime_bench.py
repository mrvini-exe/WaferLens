"""Benchmark the custom C++ runtime against ONNX Runtime and PyTorch.

    python -m waferlens.runtime_bench --out artifacts

Writes ``runtime_bench.json`` (latency, thread scaling, hardware counters) and
``roofline.json`` (measured machine limits and each layer's place under them).
Needs a Release build and ``perf``.

The laptop is not idle, so every run also measures how much CPU time *other*
processes used meanwhile. Disturbed runs are thrown away and repeated. If the
machine does not calm down in time, the least disturbed run is kept, and the
report counts it as disturbed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from waferlens.fold import LayerSpec
from waferlens.ort_bench import system_info
from waferlens.reports import write_report
from waferlens.wlbin import read_wlbin

LADDER = (
    "naive", "ijk", "ikj_scalar", "ikj", "blocked", "simd", "fused",
    "int8_reference", "int8_packed", "int8_simd", "ort_fp32", "ort_int8", "torch_fp32",
)  # fmt: skip
SCALED = ("fused", "int8_simd", "ort_fp32", "ort_int8", "torch_fp32")
THREADS = (2, 4, 8)
# By default an idle OpenMP thread spins for a long time. If another process takes
# a core, the spinning threads then block the one that still has work. We limit
# the spinning for our kernels; DEFAULT_SPIN shows what happens without it.
SPIN_LIMIT = {"GOMP_SPINCOUNT": "1000"}
DEFAULT_SPIN = "fused_default_spin"
EVENTS = {
    "cycles": "cycles",
    "instructions": "instructions",
    "l1d_loads": "L1-dcache-loads",
    "l1d_load_misses": "L1-dcache-load-misses",
    "llc_loads": "LLC-loads",
    "llc_load_misses": "LLC-load-misses",
    "task_clock_ms": "task-clock",
}


class Config(NamedTuple):
    kernel: str
    threads: int


def _cpu_seconds() -> tuple[float, float]:
    """CPU time used by the whole machine, and by our finished children."""
    fields = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    busy = sum(fields) - fields[3] - fields[4]  # idle and iowait
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return busy / os.sysconf("SC_CLK_TCK"), usage.ru_utime + usage.ru_stime


def run_measured(command: Sequence[str], env: dict[str, str] | None = None) -> tuple[subprocess.CompletedProcess, float]:
    """Run ``command`` and return how many CPUs other processes kept busy meanwhile."""
    machine, ours = _cpu_seconds()
    start = time.monotonic()
    done = subprocess.run(command, capture_output=True, text=True, env=os.environ | (env or {}))
    wall = time.monotonic() - start
    machine2, ours2 = _cpu_seconds()
    if done.returncode != 0 or "not a Release build" in done.stderr:
        raise RuntimeError(f"{' '.join(command)} failed: {done.stderr.strip()}")
    return done, max(0.0, (machine2 - machine) - (ours2 - ours)) / wall


def current_load(seconds: float = 0.2) -> float:
    """CPUs in use right now, while we do nothing ourselves."""
    before, start = _cpu_seconds()[0], time.monotonic()
    time.sleep(seconds)
    return (_cpu_seconds()[0] - before) / (time.monotonic() - start)


def quiet(measure: Callable[[], tuple[dict, float]], limit: float, patience: float) -> dict:
    """Repeat ``measure`` until other processes use at most ``limit`` CPUs.

    After ``patience`` seconds the least disturbed result is returned.
    """
    deadline = time.monotonic() + patience
    best: dict | None = None
    while True:
        # Looking first is cheaper than a wasted run.
        if current_load() <= limit or time.monotonic() > deadline:
            result, others = measure()
            if best is None or others < best["other_cpus"]:
                best = result | {"other_cpus": others, "disturbed": others > limit}
            if others <= limit or time.monotonic() > deadline:
                return best


def parse_perf(text: str) -> dict[str, float]:
    """Counters of ``perf stat -x,``. Fails if an event was missing or not always counted."""
    names = {event: name for name, event in EVENTS.items()}
    counters = {}
    for line in text.splitlines():
        fields = line.split(",")
        if len(fields) < 5 or fields[2] not in names:
            continue
        if not fields[0].replace(".", "").isdigit():
            raise RuntimeError(f"perf could not count {fields[2]}: {fields[0]}")
        if float(fields[4]) < 99:
            raise RuntimeError(f"perf counted {fields[2]} only {fields[4]}% of the time")
        counters[names[fields[2]]] = float(fields[0])
    if missing := EVENTS.keys() - counters.keys():
        raise RuntimeError(f"perf did not report {sorted(missing)}")
    return counters


def derive(counters: dict[str, float], inferences: int, macs: int) -> dict[str, float]:
    per = {f"{k}_per_inference": v / inferences for k, v in counters.items() if k != "task_clock_ms"}
    return per | {
        "ipc": counters["instructions"] / counters["cycles"],
        "ghz": counters["cycles"] / counters["task_clock_ms"] / 1e6,
        "cycles_per_mac": counters["cycles"] / inferences / macs,
        "l1d_miss_rate": counters["l1d_load_misses"] / counters["l1d_loads"],
    }


class LayerCost(NamedTuple):
    name: str
    macs: int
    weights: int
    inputs: int
    outputs: int


def layer_costs(layers: Sequence[LayerSpec], size: int) -> list[LayerCost]:
    """Work and data of each convolution and linear layer, in elements."""
    costs = []
    for i, layer in enumerate(layers):
        inputs = layer.in_channels * size * size
        if layer.op == "conv2d":
            size = (size + 2 * layer.padding - layer.kernel) // layer.stride + 1
        elif layer.op == "global_avg_pool":
            size = 1
            continue
        outputs = layer.out_channels * size * size
        weights = layer.weight.size
        costs.append(LayerCost(f"{i}_{layer.op}", weights * size * size, weights, inputs, outputs))
    return costs


def _spread(values: list[float]) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def summarize(config: Config, runs: list[dict], macs: int) -> dict:
    p50 = _spread([r["latency_us"]["p50"] for r in runs])
    return {
        "kernel": config.kernel,
        "threads": config.threads,
        "latency_us": {k: _spread([r["latency_us"][k] for r in runs]) for k in ("min", "p50", "p95", "p99")},
        "gmacs_per_second": macs / p50["median"] / 1e3,
        "layer_us": [statistics.median(v) for v in zip(*(r["layer_us_p50"] for r in runs))],
        "other_cpus": _spread([r["other_cpus"] for r in runs]),
        "disturbed_runs": sum(r["disturbed"] for r in runs),
    }


def roofline(probes: dict[int, dict], rows: list[dict], costs: list[LayerCost], ops: list[str]) -> dict:
    """Place each layer of the fastest one-thread kernels under the measured limits."""
    points = []
    for row in rows:
        if row["threads"] != 1 or not row["layer_us"]:
            continue
        integer = row["kernel"].startswith("int8")
        for cost, us in zip(costs, (t for t, op in zip(row["layer_us"], ops) if op != "global_avg_pool")):
            size = 1 if integer else 4
            # Data that must enter or leave the caches at least once. Work is
            # counted as 2 operations per multiply-accumulate in both cases.
            traffic = (cost.inputs + cost.weights + cost.outputs) * size
            points.append({
                "kernel": row["kernel"], "layer": cost.name, "macs": cost.macs,
                "ops_per_byte": 2 * cost.macs / traffic, "gops": 2 * cost.macs / us / 1e3,
            })  # fmt: skip
    ridges = {
        str(t): {
            f"{level}_ops_per_byte": p["fp32_avx2_gflops"] / p[f"{level}_gbs"]
            for level in ("l1", "l2", "l3", "dram_read")
        }
        for t, p in probes.items()
    }
    return {"machine": {str(t): p for t, p in probes.items()}, "fp32_ridge_points": ridges, "layers": points}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.runtime_bench", description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--build", type=Path, default=Path("build-release/cpp"))
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--seconds", type=float, default=0.5)
    parser.add_argument("--quiet-limit", type=float, default=0.8, help="CPUs other processes may use")
    parser.add_argument("--patience", type=float, default=20, help="seconds to wait for a quiet moment, per run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    system = system_info()
    layers = read_wlbin(args.out / "models" / "wafernet.wlbin")[1]
    costs = layer_costs(layers, 64)
    macs = sum(c.macs for c in costs)

    def command(c: Config) -> list[str]:
        common = ["--threads", str(c.threads), "--seconds", str(args.seconds)]
        if c.kernel == "torch_fp32":
            return [sys.executable, "-m", "waferlens.torch_bench", "--out", str(args.out), *common]
        kernel = "fused" if c.kernel == DEFAULT_SPIN else c.kernel
        return [str(args.build / "runtime_bench"), "--kernel", kernel, "--models", str(args.out / "models"),
                "--inputs", str(args.out / "golden" / "inputs.npy"), *common]  # fmt: skip

    def spin(c: Config) -> dict[str, str]:
        return SPIN_LIMIT if c.kernel.startswith(("fused", "int8")) and c.kernel != DEFAULT_SPIN else {}

    def timed(cmd: list[str], env: dict[str, str] | None = None) -> tuple[dict, float]:
        done, others = run_measured(cmd, env)
        return json.loads(done.stdout), others

    def counted(cmd: list[str]) -> tuple[dict, float]:
        with tempfile.TemporaryDirectory() as folder:
            control, ack = f"{folder}/control", f"{folder}/ack"
            os.mkfifo(control)
            os.mkfifo(ack)
            done, others = run_measured(
                ["perf", "stat", "-D", "-1", "--control", f"fifo:{control},{ack}", "-x,", "-e",
                 ",".join(EVENTS.values()), *cmd, "--perf-control", f"{control},{ack}"]
            )  # fmt: skip
            return derive(parse_perf(done.stderr), json.loads(done.stdout)["inferences"], macs), others

    configs = [Config(k, 1) for k in LADDER] + [Config(k, t) for k in SCALED for t in THREADS]
    configs.append(Config(DEFAULT_SPIN, 8))
    runs: dict[Config, list[dict]] = {c: [] for c in configs}
    counters: dict[Config, list[dict]] = {c: [] for c in configs if c.threads == 1 and c.kernel != "torch_fp32"}
    probes: dict[int, list[dict]] = {1: [], 4: []}
    rng = random.Random(args.seed)
    for number in range(args.rounds + 1):  # the first round warms the machine up
        for c in rng.sample(configs, len(configs)):
            result = quiet(lambda: timed(command(c), spin(c)), args.quiet_limit, args.patience)
            if number > 0:
                runs[c].append(result)
        if number > 0 and number % 2 == 1:
            for c in counters:
                counters[c].append(quiet(lambda: counted(command(c)), args.quiet_limit, args.patience))
            for t in probes:
                probe = [str(args.build / "roofline_probe"), "--threads", str(t)]
                probes[t].append(quiet(lambda: timed(probe), args.quiet_limit, args.patience))
        print(f"round {number} of {args.rounds} done", flush=True)

    rows = [summarize(c, r, macs) for c, r in runs.items()]
    for row in rows:
        if found := counters.get(Config(row["kernel"], row["threads"])):
            row["perf"] = {k: statistics.median(r[k] for r in found) for k in found[0] if k != "disturbed"}
    source = json.loads((args.out / "models" / "metadata.json").read_text())["data_source"]
    protocol = {
        "system": system,
        "rounds": args.rounds,
        "seconds_per_run": args.seconds,
        "quiet_limit_cpus": args.quiet_limit,
        "macs_per_inference": macs,
        "openmp_environment": SPIN_LIMIT,
        "batch_size": 1,
    }
    print(f"wrote {write_report(args.out, 'runtime_bench', protocol | {'results': rows}, source)}")
    # Interference only slows a probe down, so the best of the rounds is the limit.
    best = {t: {k: max(r[k] for r in p) for k in p[0] if k not in ("other_cpus", "disturbed")} for t, p in probes.items()}
    limits = roofline(best, rows, costs, [layer.op for layer in layers])
    print(f"wrote {write_report(args.out, 'roofline', {'system': system} | limits, source)}")
    for row in rows:
        perf = row.get("perf", {})
        print(f"{row['kernel']:15s} t={row['threads']} p50={row['latency_us']['p50']['median']:9.1f} us "
              f"({row['latency_us']['p50']['min']:.0f}-{row['latency_us']['p50']['max']:.0f}) "
              f"{row['gmacs_per_second']:6.1f} GMAC/s ipc={perf.get('ipc', np.nan):.2f} "
              f"ghz={perf.get('ghz', np.nan):.2f} cyc/mac={perf.get('cycles_per_mac', np.nan):.3f} "
              f"others={row['other_cpus']['median']:.2f} disturbed={row['disturbed_runs']}")  # fmt: skip


if __name__ == "__main__":
    main()
