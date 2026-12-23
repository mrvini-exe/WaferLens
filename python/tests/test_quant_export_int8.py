import numpy as np
import onnx
import onnxruntime as ort
import pytest

from test_quant_reports import quant_run  # noqa: F401
from waferlens.quant import export_int8
from waferlens.quant.common import int8_path


def integer_forward(layers, x):
    """The arithmetic the C++ runtime must do, in NumPy: integers, then one rounding per layer."""
    first = layers[0]
    q = np.clip(np.rint(x / first.in_scale) + first.in_zero, 0, 255).astype(np.int64)
    for layer in layers:
        centred = q - layer.in_zero
        if layer.op == "GlobalAveragePool":
            total = centred.sum(axis=(1, 2))
            scale = layer.in_scale / (layer.out_scale * np.float32(q[0].size))
        else:
            scale = layer.in_scale * layer.weight_scale / layer.out_scale
            w = layer.weight.astype(np.int64)
            if layer.op == "Gemm":
                total = w @ centred + layer.bias
            else:
                p, k, s = layer.padding, layer.kernel, layer.stride
                padded = np.pad(centred, ((0, 0), (p, p), (p, p)))
                windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(1, 2))[:, ::s, ::s]
                total = np.einsum("oikl,ihwkl->ohw", w, windows) + layer.bias[:, None, None]
                scale = scale[:, None, None]
        assert np.abs(total).max() < 2**31
        q = np.clip(np.rint(total.astype(np.float32) * scale) + layer.out_zero, 0, 255).astype(np.int64)
    return (q - layers[-1].out_zero) * layers[-1].out_scale


def test_integer_arithmetic_reproduces_onnx_runtime_exactly(quant_run):  # noqa: F811
    path = int8_path(quant_run, "minmax")
    layers = export_int8.read_integer_layers(onnx.load(path))
    inputs = np.load(quant_run / "golden" / "inputs.npy")[:4]
    expected = ort.InferenceSession(str(path)).run(["logits"], {"input": inputs})[0]
    actual = np.stack([integer_forward(layers, x) for x in inputs])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def test_file_has_the_documented_layout(quant_run):  # noqa: F811
    export_int8.main(["--out", str(quant_run), "--method", "minmax"])
    blob = export_int8.int8_file(quant_run, "minmax").read_bytes()
    header = export_int8._HEADER.unpack_from(blob)
    assert header[0] == b"WLINT8\0\0" and header[1:7] == (1, 8, 3, 64, 64, 8)
    layers = export_int8.read_integer_layers(onnx.load(int8_path(quant_run, "minmax")))
    offset = header[9]
    assert len(blob) == offset + header[10]
    for i, layer in enumerate(layers):
        record = export_int8._RECORD.unpack_from(blob, 64 + 64 * i)
        if layer.weight is None:
            continue
        assert all(at % 64 == 0 for at in record[10:])
        stored = np.frombuffer(blob, "<i1", layer.weight.size, offset + record[10])
        np.testing.assert_array_equal(stored.reshape(layer.weight.shape), layer.weight)
        bias = np.frombuffer(blob, "<i4", layer.bias.size, offset + record[12])
        np.testing.assert_array_equal(bias, layer.bias)


def test_asymmetric_weights_are_refused(quant_run):  # noqa: F811
    model = onnx.load(int8_path(quant_run, "minmax"))
    for tensor in model.graph.initializer:
        if "weight_zero_point" in tensor.name:
            zero = onnx.numpy_helper.to_array(tensor).copy()
            tensor.CopyFrom(onnx.numpy_helper.from_array(zero + np.int8(1), tensor.name))
    with pytest.raises(ValueError, match="symmetric"):
        export_int8.read_integer_layers(model)
