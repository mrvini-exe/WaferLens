"""Time PyTorch on the CPU the way runtime_bench.cpp times our kernels.

    python -m waferlens.torch_bench --out artifacts --threads 1 --seconds 1

Runs the folded network, so PyTorch does exactly the same convolutions.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from waferlens.fold import FoldedNet
from waferlens.wlbin import read_wlbin


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.torch_bench", description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    net = FoldedNet(read_wlbin(args.out / "models" / "wafernet.wlbin")[1])
    inputs = torch.from_numpy(np.load(args.out / "golden" / "inputs.npy")).split(1)
    latency: list[float] = []
    with torch.inference_mode():
        for budget, keep in ((args.seconds / 5, False), (args.seconds, True)):  # warm-up first
            start = now = time.perf_counter()
            i = 0
            while now - start < budget or i < 3:
                net(inputs[i % len(inputs)])
                end = time.perf_counter()
                if keep:
                    latency.append((end - now) * 1e6)
                now, i = end, i + 1
    p50, p95, p99 = np.percentile(latency, [50, 95, 99], method="inverted_cdf")
    values = {"min": min(latency), "p50": p50, "p95": p95, "p99": p99}
    print(json.dumps({"inferences": len(latency), "latency_us": values, "layer_us_p50": []}))


if __name__ == "__main__":
    main()
