"""Read LSWMD.pkl without holding its two gigabytes of wafer maps in memory.

The normal loader keeps every map, including the 79% without a label, and needs
more memory than a small laptop has. Here each large uint8 array becomes a
``MapRef``, its position in the file, and the caller reads only the maps it wants.
"""

from __future__ import annotations

import mmap
import pickle
import struct
from pathlib import Path
from typing import NamedTuple

import numpy as np


class _Bytes(NamedTuple):
    offset: int
    length: int


class MapRef(NamedTuple):
    """A uint8 array that is still on disk. LSWMD stores its maps in "F" order."""

    offset: int
    shape: tuple[int, ...]
    order: str

    def read(self, blob) -> np.ndarray:
        flat = np.frombuffer(blob, np.uint8, int(np.prod(self.shape)), self.offset)
        return flat.reshape(self.shape, order=self.order).copy()


class _PendingArray:
    """Stands in for an ndarray until its state shows where the data is."""

    __slots__ = ("subtype", "memo_key")

    def __init__(self, subtype):
        self.subtype = subtype
        self.memo_key = None


def _pending(subtype, _shape, _typecode):
    return _PendingArray(subtype)


class _Memo(dict):
    """Unpickler memo that tells a pending array which key it is stored under."""

    def __setitem__(self, key, value):
        if isinstance(value, _PendingArray):
            value.memo_key = key
        super().__setitem__(key, value)


class _LazyUnpickler(pickle._Unpickler):
    """Pure-Python unpickler, because the C one offers no hook for strings."""

    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, blob):
        super().__init__(blob, encoding="latin-1")
        self._blob = blob
        self.memo = _Memo()

    def find_class(self, module, name):
        if name == "_reconstruct" and module.startswith("numpy"):
            return _pending
        return super().find_class(module, name)

    def load_binstring(self):
        (length,) = struct.unpack("<i", self.read(4))
        self.append(_Bytes(self._blob.tell(), length))
        self._blob.seek(length, 1)

    dispatch[pickle.BINSTRING[0]] = load_binstring

    def load_build(self):
        if not isinstance(self.stack[-2], _PendingArray):
            if isinstance(self.stack[-1], _Bytes):
                raise pickle.UnpicklingError("long string where object state was expected")
            super().load_build()
            return
        version, shape, dtype, fortran, data = self.stack.pop()
        pending = self.stack[-1]
        if isinstance(data, _Bytes) and dtype == np.uint8:
            self._resolve(pending, MapRef(data.offset, shape, "F" if fortran else "C"))
            return
        if isinstance(data, _Bytes):
            data = self._blob[data.offset : data.offset + data.length]
        array = np.ndarray.__new__(pending.subtype, (0,), np.uint8)
        array.__setstate__((version, shape, dtype, fortran, data))
        self._resolve(pending, array)

    dispatch[pickle.BUILD[0]] = load_build

    def _resolve(self, pending, value):
        # Later references go through the memo, so it needs the real value too.
        self.stack[-1] = value
        if pending.memo_key is not None:
            self.memo[pending.memo_key] = value


def read_lazy_pickle(path: str | Path):
    """Unpickle ``path`` with large uint8 arrays left on disk as ``MapRef``."""
    with Path(path).open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as blob:
            return _LazyUnpickler(blob).load()


def materialize(column, path: str | Path) -> list[np.ndarray]:
    """Read the arrays behind every ``MapRef`` in ``column``."""
    with Path(path).open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as blob:
            return [m.read(blob) if isinstance(m, MapRef) else m for m in column]
