"""Read and write ``.wlbin``, the weight file of the custom C++ runtime.

The byte layout is specified in docs/ARCHITECTURE.md, section 6. Every tensor
starts on a 64-byte boundary, so a mapped file supports aligned SIMD loads.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from waferlens.constants import IMAGE_SIZE
from waferlens.fold import LayerSpec

MAGIC = b"WLBIN\0\0\0"
VERSION = 1
ALIGNMENT = 64
_HEADER = struct.Struct("<8s6I2f2Q2I")
_RECORD = struct.Struct("<8I4Q")
_OP_CODES = {"conv2d": 1, "global_avg_pool": 2, "linear": 3}
_OP_NAMES = {code: name for name, code in _OP_CODES.items()}
assert _HEADER.size == _RECORD.size == 64


def write_wlbin(
    path: str | Path, layers: Sequence[LayerSpec], temperature: float, energy_threshold: float
) -> None:
    """Write folded layers and the calibration values to ``path``."""
    payload, records = bytearray(), bytearray()

    def append(array: np.ndarray | None) -> tuple[int, int]:
        payload.extend(bytes(-len(payload) % ALIGNMENT))
        if array is None:
            return len(payload), 0
        offset = len(payload)
        payload.extend(np.ascontiguousarray(array, dtype="<f4").tobytes())
        return offset, array.size

    for layer in layers:
        # fmt: off
        records += _RECORD.pack(
            _OP_CODES[layer.op], layer.in_channels, layer.out_channels,
            layer.kernel, layer.stride, layer.padding, int(layer.relu), 0,
            *append(layer.weight), *append(layer.bias),
        )
        # fmt: on
    header = _HEADER.pack(
        MAGIC,
        VERSION,
        len(layers),
        layers[0].in_channels,
        IMAGE_SIZE,
        IMAGE_SIZE,
        layers[-1].out_channels,
        temperature,
        energy_threshold,
        _HEADER.size + len(records),
        len(payload),
        zlib.crc32(payload),
        0,
    )
    Path(path).write_bytes(header + records + payload)


def read_wlbin(path: str | Path) -> tuple[dict, list[LayerSpec]]:
    """Read a file back and verify it. Mirrors what the C++ loader must do."""
    blob = Path(path).read_bytes()
    if blob[:8] != MAGIC:
        raise ValueError(f"{path}: wrong magic, not a .wlbin file")
    if len(blob) < _HEADER.size:
        raise ValueError(f"{path}: truncated header")
    # fmt: off
    (_, version, count, channels, height, width, classes, temperature, threshold,
     payload_offset, payload_bytes, crc, _) = _HEADER.unpack_from(blob)
    # fmt: on
    if version != VERSION:
        raise ValueError(f"{path}: unsupported version {version}")
    if len(blob) != payload_offset + payload_bytes:
        raise ValueError(f"{path}: truncated or oversized file")
    payload = blob[payload_offset:]
    if zlib.crc32(payload) != crc:
        raise ValueError(f"{path}: payload CRC mismatch, the file is corrupt")

    def tensor(offset: int, size: int, shape: tuple[int, ...]) -> np.ndarray | None:
        return np.frombuffer(payload, "<f4", size, offset).reshape(shape).copy() if size else None

    layers = []
    for i in range(count):
        op, c_in, c_out, kernel, stride, padding, relu, _, *extents = _RECORD.unpack_from(
            blob, _HEADER.size + i * _RECORD.size
        )
        name = _OP_NAMES[op]
        shape = (c_out, c_in, kernel, kernel) if name == "conv2d" else (c_out, c_in)
        weight = tensor(extents[0], extents[1], shape)
        bias = tensor(extents[2], extents[3], (c_out,))
        layers.append(
            LayerSpec(name, c_in, c_out, kernel, stride, padding, bool(relu), weight, bias)
        )
    header = {
        "input_shape": (channels, height, width),
        "num_classes": classes,
        "temperature": temperature,
        "energy_threshold": threshold,
    }
    return header, layers
