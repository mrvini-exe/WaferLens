import json

import numpy as np
import pytest

from waferlens import runtime_bench as bench
from waferlens.fold import LayerSpec

PERF = """1000,,cycles,5,100.00,,
2500,,instructions,5,100.00,,
400,,L1-dcache-loads,5,100.00,,
100,,L1-dcache-load-misses,5,100.00,,
7,,LLC-loads,5,100.00,,
3,,LLC-load-misses,5,100.00,,
0.5,msec,task-clock,5,100.00,,
"""


def test_perf_counters_are_parsed_and_normalized():
    counters = bench.parse_perf("some warning\n" + PERF)
    result = bench.derive(counters, inferences=10, macs=20)
    assert result["ipc"] == 2.5
    assert result["cycles_per_mac"] == 5
    assert result["l1d_miss_rate"] == 0.25
    assert result["llc_load_misses_per_inference"] == 0.3
    assert result["ghz"] == pytest.approx(1000 / 0.5e-3 / 1e9)


@pytest.mark.parametrize(
    "bad", [PERF.replace("400,", "<not supported>,"), PERF.replace("5,100.00", "5,45.00", 1), PERF.split("7,,")[0]]
)
def test_incomplete_counters_are_refused(bad):
    with pytest.raises(RuntimeError):
        bench.parse_perf(bad)


def test_disturbed_runs_are_repeated(monkeypatch):
    before = iter([9.0, 0.1, 0.1, 0.1])  # busy at first: wait instead of measuring
    monkeypatch.setattr(bench, "current_load", lambda: next(before))
    runs = iter([({"value": 1}, 3.0), ({"value": 2}, 0.9), ({"value": 3}, 0.2)])
    result = bench.quiet(lambda: next(runs), limit=0.5, patience=60)
    assert result == {"value": 3, "other_cpus": 0.2, "disturbed": False}


def test_a_run_that_stays_disturbed_says_so(monkeypatch):
    monkeypatch.setattr(bench, "current_load", lambda: 3.0)
    result = bench.quiet(lambda: ({"value": 1}, 3.0), limit=0.5, patience=-1)
    assert result == {"value": 1, "other_cpus": 3.0, "disturbed": True}


def test_other_processes_are_noticed():
    import subprocess
    import sys

    def burn(seconds):
        return [sys.executable, "-c", f"import time\nend = time.time() + {seconds}\nwhile time.time() < end: pass"]

    _, alone = bench.run_measured(burn(0.6))
    other = subprocess.Popen(burn(5))
    try:
        _, disturbed = bench.run_measured(burn(0.6))
    finally:
        other.kill()
        other.wait()
    # Our own child does not count, the other process does.
    assert disturbed > 0.5 and disturbed > alone + 0.2


def test_layer_costs_match_the_architecture_table():
    w = np.zeros((16, 3, 3, 3), np.float32)
    layers = [
        LayerSpec("conv2d", 3, 16, 3, 2, 1, True, w, np.zeros(16)),
        LayerSpec("global_avg_pool", 16, 16, 0, 0, 0, False, None, None),
        LayerSpec("linear", 16, 8, 0, 0, 0, False, np.zeros((8, 16)), np.zeros(8)),
    ]
    conv, linear = bench.layer_costs(layers, 64)
    assert conv == ("0_conv2d", 432 * 32 * 32, 432, 3 * 64 * 64, 16 * 32 * 32)
    assert linear == ("2_linear", 128, 128, 16, 8)


def test_roofline_points_use_the_element_size():
    cost = bench.LayerCost("0_conv2d", 1000, 10, 20, 20)
    rows = [{"kernel": k, "threads": 1, "layer_us": [2.0, 9.0]} for k in ("fused", "int8_simd")]
    probe = {"fp32_avx2_gflops": 100, "l1_gbs": 200, "l2_gbs": 100, "l3_gbs": 50, "dram_read_gbs": 20}
    result = bench.roofline({1: probe}, rows, [cost], ["conv2d", "global_avg_pool"])
    fp32, int8 = result["layers"]
    assert fp32["ops_per_byte"] == 2000 / (50 * 4) and int8["ops_per_byte"] == 2000 / 50
    assert fp32["gops"] == 1.0  # 2000 operations in 2 us
    assert result["fp32_ridge_points"]["1"]["dram_read_ops_per_byte"] == 5


def test_torch_reference_reports_the_same_fields(smoke_run, tmp_path, capsys):
    import shutil

    from waferlens import export, torch_bench

    out = tmp_path / "run"
    shutil.copytree(smoke_run, out)
    export.main(["--out", str(out)])
    capsys.readouterr()
    torch_bench.main(["--out", str(out), "--seconds", "0.05"])
    result = json.loads(capsys.readouterr().out)
    assert result["inferences"] >= 3
    assert 0 < result["latency_us"]["min"] <= result["latency_us"]["p50"] <= result["latency_us"]["p99"]
