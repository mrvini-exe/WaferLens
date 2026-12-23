import struct

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from numpy.lib.stride_tricks import sliding_window_view

from waferlens.data.encode import encode_batch
from waferlens.fold import FoldedNet, LayerSpec, fold_model
from waferlens.model import WaferNetMini
from waferlens.onnx_export import build_onnx
from waferlens.wlbin import read_wlbin, write_wlbin


@pytest.fixture(scope="module")
def layers():
    torch.manual_seed(0)
    return fold_model(WaferNetMini().eval())


@pytest.fixture(scope="module")
def x():
    g = torch.Generator().manual_seed(1)
    return encode_batch(torch.randint(3, (3, 64, 64), generator=g).to(torch.uint8))


@pytest.fixture(scope="module")
def expected(layers, x):
    return FoldedNet(layers)(x).numpy()


# --- ONNX ---------------------------------------------------------------


def test_onnx_graph_is_valid_and_has_only_expected_ops(layers):
    model = build_onnx(layers, {"temperature": "1.5"})
    onnx.checker.check_model(model, full_check=True)
    assert [n.op_type for n in model.graph.node] == (
        ["Conv", "Relu"] * 6 + ["GlobalAveragePool", "Flatten", "Gemm"]
    )
    assert {p.key: p.value for p in model.metadata_props} == {"temperature": "1.5"}


def test_onnxruntime_matches_pytorch(layers, x, expected):
    session = ort.InferenceSession(build_onnx(layers).SerializeToString())
    assert np.abs(session.run(None, {"input": x.numpy()})[0] - expected).max() < 1e-5
    one = session.run(None, {"input": x[:1].numpy()})[0]  # the batch size is dynamic
    assert np.abs(one - expected[:1]).max() < 1e-5


# --- wlbin --------------------------------------------------------------


@pytest.fixture
def wlbin(layers, tmp_path):
    path = tmp_path / "net.wlbin"
    write_wlbin(path, layers, temperature=1.25, energy_threshold=-3.5)
    return path


def test_wlbin_round_trip_is_bit_exact(wlbin, layers):
    header, loaded = read_wlbin(wlbin)
    assert header["temperature"] == 1.25 and header["energy_threshold"] == -3.5
    assert header["num_classes"] == 8 and header["input_shape"] == (3, 64, 64)
    assert len(loaded) == len(layers)
    for a, b in zip(loaded, layers):
        assert (a.op, a.in_channels, a.out_channels, a.stride, a.relu) == (
            b.op, b.in_channels, b.out_channels, b.stride, b.relu,
        )  # fmt: skip
        for left, right in ((a.weight, b.weight), (a.bias, b.bias)):
            assert (left is None and right is None) or np.array_equal(left, right)


def test_wlbin_bytes_follow_the_documented_layout(wlbin, layers):
    # Parsed by hand from ARCHITECTURE.md, as the C++ reader will do it.
    blob = wlbin.read_bytes()
    assert blob[:8] == b"WLBIN\0\0\0"
    version, count = struct.unpack_from("<II", blob, 8)
    assert (version, count) == (1, 8)
    payload, payload_bytes = struct.unpack_from("<QQ", blob, 40)
    assert payload == 64 + 8 * 64 and payload + payload_bytes == len(blob)
    for i in range(count):
        record = struct.unpack_from("<8I4Q", blob, 64 + 64 * i)
        w_off, w_count, b_off, _ = record[8:]
        assert w_off % 64 == 0 and b_off % 64 == 0
        if w_count:
            weight = np.frombuffer(blob, "<f4", w_count, payload + w_off)
            assert np.array_equal(weight, layers[i].weight.ravel())


def test_wlbin_pads_tensors_whose_size_is_not_a_multiple_of_64(tmp_path):
    # Every WaferNet-Mini tensor before the last happens to need no padding.
    rng = np.random.default_rng(0)
    weights = [rng.normal(size=(n, 3)).astype(np.float32) for n in (5, 7)]
    odd = [LayerSpec("linear", 3, len(w), weight=w, bias=w[:, 0]) for w in weights]
    write_wlbin(tmp_path / "odd.wlbin", odd, 1.0, 0.0)
    blob = (tmp_path / "odd.wlbin").read_bytes()
    for i in range(2):
        weight_offset, _, bias_offset, _ = struct.unpack_from("<4Q", blob, 64 + 64 * i + 32)
        assert weight_offset % 64 == 0 and bias_offset % 64 == 0
    for loaded, w in zip(read_wlbin(tmp_path / "odd.wlbin")[1], weights):
        assert np.array_equal(loaded.weight, w) and np.array_equal(loaded.bias, w[:, 0])


def test_plain_numpy_can_run_the_file(wlbin, x, expected):
    # Proves the file holds everything a runtime without PyTorch needs.
    header, loaded = read_wlbin(wlbin)
    for sample, want in zip(x.numpy(), expected):
        a = sample
        for layer in loaded:
            if layer.op == "conv2d":
                padded = np.pad(a, ((0, 0), (layer.padding,) * 2, (layer.padding,) * 2))
                windows = sliding_window_view(padded, (layer.kernel, layer.kernel), (1, 2))
                windows = windows[:, :: layer.stride, :: layer.stride]
                a = np.einsum("oikl,ihwkl->ohw", layer.weight, windows) + layer.bias[:, None, None]
            elif layer.op == "global_avg_pool":
                a = a.mean((1, 2))
            else:
                a = layer.weight @ a + layer.bias
            if layer.relu:
                a = np.maximum(a, 0)
        assert np.abs(a - want).max() < 1e-5


def test_wlbin_detects_a_flipped_bit(wlbin):
    blob = bytearray(wlbin.read_bytes())
    blob[-1] ^= 1
    wlbin.write_bytes(blob)
    with pytest.raises(ValueError, match="CRC"):
        read_wlbin(wlbin)


def test_wlbin_rejects_truncated_and_foreign_files(wlbin, tmp_path):
    (tmp_path / "short.wlbin").write_bytes(wlbin.read_bytes()[:1000])
    with pytest.raises(ValueError, match="truncated"):
        read_wlbin(tmp_path / "short.wlbin")
    (tmp_path / "other.wlbin").write_bytes(b"\x7fELF" + bytes(500))
    with pytest.raises(ValueError, match="magic"):
        read_wlbin(tmp_path / "other.wlbin")
