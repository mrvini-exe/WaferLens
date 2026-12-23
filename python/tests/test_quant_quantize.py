"""Runs in .venv-quark only: `.venv-quark/bin/python -m pytest python/tests/test_quant_*.py`."""

import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

pytest.importorskip("quark.onnx", reason="needs the AMD Quark environment (.venv-quark)")

from waferlens.data.encode import encode_batch  # noqa: E402
from waferlens.fold import fold_model  # noqa: E402
from waferlens.model import WaferNetMini  # noqa: E402
from waferlens.onnx_export import build_onnx  # noqa: E402
from waferlens.quant import quantize  # noqa: E402
from waferlens.quant.common import METHODS, graph_digest, int8_path, load_metadata  # noqa: E402


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("quant")
    for folder in ("models", "calibration"):
        (out / folder).mkdir()
    torch.manual_seed(0)
    model = build_onnx(fold_model(WaferNetMini().eval()), {"data_source": json.dumps("synthetic"), "temperature": "0.5"})
    onnx.save(model, out / "models" / "wafernet.onnx")
    maps = np.random.default_rng(0).integers(0, 3, (48, 64, 64), dtype=np.uint8)
    np.savez(out / "calibration" / "calib_maps.npz", maps=maps)
    quantize.main(["--out", str(out)])
    return out, encode_batch(torch.from_numpy(maps[:8])).numpy()


def _parameters(model):
    """(scale, zero point) arrays by the tensor they quantize."""
    values = {i.name: onnx.numpy_helper.to_array(i) for i in model.graph.initializer}
    return {
        n.input[0]: (values[n.input[1]], values[n.input[2]])
        for n in model.graph.node
        if n.op_type in ("QuantizeLinear", "DequantizeLinear") and n.input[1] in values
    }


@pytest.mark.parametrize("method", METHODS)
def test_int8_model_runs_on_plain_onnxruntime(run, method):
    out, x = run
    session = ort.InferenceSession(str(int8_path(out, method)), providers=["CPUExecutionProvider"])
    logits = session.run(["logits"], {"input": x})[0]
    reference = ort.InferenceSession(str(out / "models" / "wafernet.onnx")).run(["logits"], {"input": x})[0]
    assert logits.shape == reference.shape == (8, 8)
    assert np.isfinite(logits).all()
    assert not np.array_equal(logits, reference)


@pytest.mark.parametrize("method", METHODS)
def test_int8_model_uses_only_standard_operators(run, method):
    # A custom AMD operator would tie the C++ build to Quark's own library.
    model = onnx.load(int8_path(run[0], method))
    assert {n.domain for n in model.graph.node} <= {"", "ai.onnx"}
    assert {"QuantizeLinear", "DequantizeLinear", "Conv", "Gemm"} <= {n.op_type for n in model.graph.node}


@pytest.mark.parametrize("method", METHODS)
def test_weights_are_per_channel_int8_and_activations_uint8(run, method):
    model = onnx.load(int8_path(run[0], method))
    names = {i.name: i for i in model.graph.initializer}
    weights = [i for n, i in names.items() if "weight" in n and i.data_type == onnx.TensorProto.INT8 and len(i.dims) > 1]
    assert len(weights) == 7
    params = _parameters(model)
    for weight in weights:
        scale, zero = params[weight.name]
        assert scale.shape == (weight.dims[0],), weight.name
        assert not zero.any(), "weights must be symmetric"
        assert onnx.numpy_helper.to_array(weight).min() >= -127
    activations = [z.dtype for name, (_, z) in params.items() if name not in names]
    assert activations and set(activations) == {np.dtype(np.uint8)}


def test_methods_choose_different_ranges(run):
    scales = {}
    for method in METHODS:
        params = _parameters(onnx.load(int8_path(run[0], method)))
        scales[method] = tuple(float(s) for n, (s, z) in sorted(params.items()) if z.dtype == np.uint8)
    assert len(set(scales.values())) == len(METHODS)


@pytest.mark.parametrize("method", METHODS)
def test_int8_model_names_its_source(run, method):
    out, _ = run
    props = load_metadata(onnx.load(int8_path(out, method)))
    assert props["fp32_digest"] == graph_digest(onnx.load(out / "models" / "wafernet.onnx"))
    assert props["calibration_method"] == method
    assert props["data_source"] == "synthetic"
    assert "temperature" not in props, "that value belongs to the FP32 logits"
