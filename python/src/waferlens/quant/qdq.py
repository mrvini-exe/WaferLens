"""Read quantization parameters out of a QDQ graph and emulate them in NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import onnx
from onnx import numpy_helper

LAYER_OPS = ("Conv", "GlobalAveragePool", "Gemm")


class QParams(NamedTuple):
    scale: np.ndarray
    zero_point: np.ndarray
    low: int
    high: int


@dataclass(frozen=True)
class QuantizedLayer:
    weight: np.ndarray | None  # int8 weights multiplied back to float
    bias: np.ndarray | None
    output: QParams | None  # None if the output stays float
    output_tensor: str  # the output as later layers see it


def fake_quant(x: np.ndarray, q: QParams) -> np.ndarray:
    """Round to the INT8 grid and back. ONNX rounds halves to even, as NumPy does."""
    code = np.clip(np.rint(x / q.scale) + q.zero_point, q.low, q.high)
    return (code - q.zero_point) * q.scale


def read_quantized_layers(model: onnx.ModelProto) -> list[QuantizedLayer]:
    """One entry per Conv, GlobalAveragePool and Gemm, in graph order."""
    nodes = model.graph.node
    constants = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    producer = {o: n for n in nodes for o in n.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def constant_input(name: str) -> np.ndarray:
        if name in constants:
            return constants[name]
        node = producer[name]  # DequantizeLinear(codes, scale, zero point)
        codes, scale = constants[node.input[0]], constants[node.input[1]]
        zero = constants[node.input[2]] if len(node.input) > 2 else np.zeros((), codes.dtype)
        if scale.size > 1:  # per channel, along axis 0
            shape = (-1,) + (1,) * (codes.ndim - 1)
            scale, zero = scale.reshape(shape), zero.reshape(shape)
        return (codes.astype(np.float64) - zero) * scale

    def follow(name: str) -> tuple[QParams | None, str]:
        for node in consumers.get(name, []):
            if node.op_type == "Relu":
                return follow(node.output[0])
            if node.op_type == "QuantizeLinear":
                scale, zero = constants[node.input[1]], constants[node.input[2]]
                limits = np.iinfo(zero.dtype)
                q = QParams(scale, zero.astype(np.int64), limits.min, limits.max)
                return q, consumers[node.output[0]][0].output[0]
        return None, name

    layers = []
    for node in nodes:
        if node.op_type not in LAYER_OPS:
            continue
        weight, bias = (constant_input(n) for n in node.input[1:3]) if len(node.input) > 1 else (None, None)
        layers.append(QuantizedLayer(weight, bias, *follow(node.output[0])))
    return layers
