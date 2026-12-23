import numpy as np
import onnx
import onnxruntime as ort
import pytest

from test_quant_reports import _load, quant_run  # noqa: F401  (fixture)
from waferlens.quant import sqnr
from waferlens.quant.common import METHODS, int8_path
from waferlens.quant.qdq import QParams, fake_quant, read_quantized_layers
from waferlens.quant.sqnr import run_quantized, sqnr_db
from waferlens.wlbin import read_wlbin


def test_sqnr_of_known_noise():
    signal = np.full(1000, 10.0)
    assert sqnr_db(signal, signal + 0.1) == pytest.approx(40.0)  # 20 log10(10 / 0.1)
    assert sqnr_db(signal, signal) is None  # no noise at all, rather than infinity in JSON


def test_each_bit_is_worth_six_decibels(rng):
    x = rng.uniform(0, 1, 100_000)

    def quantized(bits):
        q = QParams(np.float32(1 / (2**bits - 1)), np.int64(0), 0, 2**bits - 1)
        return sqnr_db(x, fake_quant(x, q))

    assert quantized(8) - quantized(7) == pytest.approx(6.02, abs=0.2)


def test_fake_quant_rounds_half_to_even_and_clips():
    q = QParams(np.float32(1.0), np.int64(0), 0, 255)
    np.testing.assert_array_equal(fake_quant(np.array([0.5, 1.5, -3.0, 300.0]), q), [0, 2, 0, 255])


@pytest.mark.parametrize("method", METHODS)
def test_our_model_of_the_int8_graph_matches_onnxruntime(quant_run, method):  # noqa: F811
    # If scales were read from the wrong tensors, the isolated numbers would be
    # meaningless. Quantizing every layer must reproduce the real INT8 logits.
    path = int8_path(quant_run, method)
    x = np.load(quant_run / "golden" / "inputs.npy")
    real = ort.InferenceSession(str(path)).run(["logits"], {"input": x})[0]
    fp32 = np.load(quant_run / "golden" / "logits.npy")
    _, layers = read_wlbin(quant_run / "models" / "wafernet.wlbin")
    quantized = read_quantized_layers(onnx.load(path))
    ours = run_quantized(layers, quantized, x, range(len(layers)))[-1]
    assert np.abs(ours - real).max() < 0.35 * np.abs(real - fp32).max()


def test_report_lists_every_layer_and_ranks_them(quant_run):  # noqa: F811
    sqnr.main(["--out", str(quant_run)])
    report = _load(quant_run, "quant_sqnr_report")
    for entry in report["variants"].values():
        assert [r["layer"] for r in entry["layers"]] == [f"{i}_{op}" for i, op in enumerate(
            ["conv2d"] * 6 + ["global_avg_pool", "linear"])]
        ranked = entry["most_sensitive_first"]
        by_name = {r["layer"]: r["logits_db_if_only_this_layer"] for r in entry["layers"]}
        assert [by_name[n] for n in ranked] == sorted(by_name[n] for n in ranked)
        # One layer alone cannot do more harm than the first layer's own error allows.
        assert entry["layers"][0]["cumulative_db"] == pytest.approx(entry["layers"][0]["isolated_db"], abs=1.0)
