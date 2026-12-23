import json
import stat

import numpy as np
import pytest

from waferlens import ort_bench
from waferlens.ort_bench import Config, run_grid, summarize


def _sample(p50, rate, rss):
    return {
        "wafers": 10,
        "wafers_per_second": rate,
        "service_ms": {"mean": p50, "p50": p50, "p95": 2 * p50, "p99": 3 * p50, "max": 4 * p50},
        "queue_wait_ms": {"mean": 1, "p50": 1, "p95": 1, "p99": 1, "max": 1},
        "peak_rss_mib": rss,
    }


def test_summary_is_the_median_run_with_its_spread():
    out = summarize([_sample(1.0, 100, 30), _sample(9.0, 10, 32), _sample(2.0, 90, 31)])
    # One disturbed run must not move the result, but it must stay visible.
    assert out["service_ms"]["p50"] == {"median": 2.0, "min": 1.0, "max": 9.0}
    assert out["service_ms"]["p99"]["median"] == 6.0
    assert out["wafers_per_second"] == {"median": 90, "min": 10, "max": 100}
    assert out["peak_rss_mib"]["median"] == 31


def test_grid_interleaves_repeats_so_that_drift_hits_every_config():
    order = []

    def fake(config):
        order.append(config)
        return _sample(1.0, 1.0, 1.0)

    configs = [Config("fp32", 1, 1), Config("minmax", 1, 1)]
    results = run_grid(configs, repeats=3, seed=0, measure=fake)
    assert [len(r) for r in results.values()] == [3, 3]
    for start in (0, 2, 4):
        assert set(order[start : start + 2]) == set(configs)


def test_burn_in_rounds_are_measured_but_not_reported():
    calls = iter(range(100))
    results = run_grid(
        [Config("fp32", 1, 1)], repeats=2, seed=0, measure=lambda c: next(calls), burn_in=3
    )
    assert list(results.values()) == [[3, 4]]


def test_main_writes_a_report(tmp_path):
    (tmp_path / "calibration").mkdir()
    np.savez(tmp_path / "calibration" / "calib_maps.npz", maps=np.zeros((2, 64, 64), np.uint8))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "metadata.json").write_text('{"data_source": "synthetic"}')
    program = tmp_path / "ort_bench"
    program.write_text(f"#!/bin/sh\necho '{json.dumps(_sample(1.0, 5.0, 3.0))}'\n")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    ort_bench.main(["--out", str(tmp_path), "--program", str(program), "--repeats", "2", "--int8", "minmax"])
    report = json.loads((tmp_path / "reports" / "ort_bench.json").read_text())
    assert report["data_source"] == "synthetic"
    assert {(r["model"], r["workers"], r["intra_op_threads"]) for r in report["results"]} == {
        (m, w, i) for m in ("fp32", "minmax") for w, i in ((1, 1), (2, 1), (4, 1), (1, 2), (1, 4))
    }
    assert report["system"]["cpu"]


def test_a_failing_run_stops_the_benchmark(tmp_path):
    program = tmp_path / "ort_bench"
    program.write_text("#!/bin/sh\necho broken >&2\nexit 1\n")
    program.chmod(0o755)
    with pytest.raises(RuntimeError, match="broken"):
        ort_bench.measure(program, tmp_path / "m.onnx", tmp_path / "x.npy", Config("fp32", 1, 1), 1)
