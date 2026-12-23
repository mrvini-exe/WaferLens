"""Write a Quark INT8 model as ``.wlint8`` for the custom C++ runtime.

    python -m waferlens.quant.export_int8 --out artifacts --method minmax

The file holds the integers of the ONNX file unchanged: int8 weights, int32
biases, scales and zero points. Its layout is in docs/ARCHITECTURE.md, section 9.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from waferlens.constants import IMAGE_SIZE
from waferlens.quant.common import METHODS, int8_path, load_metadata
from waferlens.quant.qdq import LAYER_OPS

MAGIC = b"WLINT8\0\0"
VERSION = 1
ALIGNMENT = 64
_HEADER = struct.Struct("<8s6I2f2QIf")
_RECORD = struct.Struct("<6I2i2f3Q")
_OP_CODES = {"Conv": 1, "GlobalAveragePool": 2, "Gemm": 3}  # as in .wlbin
assert _HEADER.size == _RECORD.size == 64


@dataclass(frozen=True)
class IntegerLayer:
    op: str
    in_scale: np.float32
    in_zero: int
    out_scale: np.float32
    out_zero: int
    weight: np.ndarray | None = None  # int8
    weight_scale: np.ndarray | None = None  # float32, one per output channel
    bias: np.ndarray | None = None  # int32, scale in_scale * weight_scale
    kernel: int = 0
    stride: int = 0
    padding: int = 0


def int8_file(out: str | Path, method: str) -> Path:
    return Path(out) / "models" / f"wafernet_int8_{method}.wlint8"


def read_integer_layers(model: onnx.ModelProto) -> list[IntegerLayer]:
    nodes = model.graph.node
    constants = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    producer = {o: n for n in nodes for o in n.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def activation(node: onnx.NodeProto) -> tuple[np.float32, int]:
        scale, zero = constants[node.input[1]], constants[node.input[2]]
        if zero.dtype != np.uint8 or scale.size != 1:
            raise ValueError("activations must be uint8 with one scale per tensor")
        return np.float32(scale.reshape(())), int(zero.reshape(()))

    def output_of(node: onnx.NodeProto) -> tuple[np.float32, int]:
        following = consumers[node.output[0]]
        if following[0].op_type == "Relu":
            following = consumers[following[0].output[0]]
        if len(following) != 1 or following[0].op_type != "QuantizeLinear":
            raise ValueError(f"the output of {node.op_type} is not quantized")
        return activation(following[0])

    layers = []
    for node in nodes:
        if node.op_type not in LAYER_OPS:
            continue
        source = producer[node.input[0]]
        while source.op_type in ("Flatten", "Reshape"):
            source = producer[source.input[0]]
        scales = (*activation(source), *output_of(node))
        if node.op_type == "GlobalAveragePool":
            layers.append(IntegerLayer(node.op_type, *scales))
            continue
        w, b = producer[node.input[1]], producer[node.input[2]]
        weight, weight_scale, weight_zero = (constants[n] for n in w.input)
        bias, bias_scale = constants[b.input[0]], constants[b.input[1]]
        weight_scale = np.broadcast_to(weight_scale.reshape(-1), weight.shape[:1])
        if weight.dtype != np.int8 or np.any(weight_zero) or bias.dtype != np.int32:
            raise ValueError("weights must be symmetric int8 and biases int32")
        if not np.allclose(bias_scale, scales[0] * weight_scale, rtol=1e-5, atol=0):
            raise ValueError("bias scale is not input scale times weight scale")
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        kernel = stride = padding = 0
        if node.op_type == "Conv":
            kernel, stride, padding = (attributes[k][0] for k in ("kernel_shape", "strides", "pads"))
            if any(len(set(attributes[k])) != 1 for k in ("kernel_shape", "strides", "pads")):
                raise ValueError("only square, symmetric convolutions are supported")
        elif attributes.get("transB") != 1:
            raise ValueError("Gemm must have transB = 1")
        layers.append(
            IntegerLayer(node.op_type, *scales, weight, weight_scale, bias, kernel, stride, padding)
        )
    return layers


def write_int8(path: str | Path, layers: Sequence[IntegerLayer], metadata: dict) -> None:
    payload, records = bytearray(), bytearray()

    def append(array: np.ndarray | None, dtype: str) -> int:
        payload.extend(bytes(-len(payload) % ALIGNMENT))
        offset = len(payload)
        if array is not None:
            payload.extend(np.ascontiguousarray(array, dtype=dtype).tobytes())
        return offset

    channels = first = layers[0].weight.shape[1]
    for layer in layers:
        inputs = channels
        channels = inputs if layer.weight is None else layer.weight.shape[0]
        # fmt: off
        records += _RECORD.pack(
            _OP_CODES[layer.op], inputs, channels, layer.kernel, layer.stride, layer.padding,
            layer.in_zero, layer.out_zero, layer.in_scale, layer.out_scale,
            append(layer.weight, "<i1"), append(layer.weight_scale, "<f4"), append(layer.bias, "<i4"),
        )
        # fmt: on
    header = _HEADER.pack(
        MAGIC, VERSION, len(layers), first, IMAGE_SIZE, IMAGE_SIZE, channels,
        metadata["temperature"], metadata["energy_threshold"],
        _HEADER.size + len(records), len(payload), zlib.crc32(payload), metadata["msp_threshold"],
    )  # fmt: skip
    Path(path).write_bytes(header + records + payload)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.quant.export_int8", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--method", choices=METHODS, default="minmax")
    args = parser.parse_args(argv)
    model = onnx.load(int8_path(args.out, args.method))
    path = int8_file(args.out, args.method)
    write_int8(path, read_integer_layers(model), load_metadata(model))
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
