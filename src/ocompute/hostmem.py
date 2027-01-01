"""Host memory for the private copies of a call's arguments, and for what a card sends back.

A new block of memory is handed out page by page as it is touched, which takes longer than
filling it. So blocks are kept and used again. Once a card is in use they are page-locked too:
it then reads and writes them itself, several times faster than through the driver's own small
buffer. Locking is slow, so a size gets such a block only after one like it has come back.
"""
from __future__ import annotations

import math
import os
import threading
import weakref
from typing import Callable, Iterable

import numpy as np

LEAST = 1 << 20  # bytes: smaller arrays are quick anyway
KEEP = 256 << 20  # bytes of unused blocks held on to
MOST = 1 << 30  # bytes of blocks in all. Page-locked memory is lost to the rest of the machine


def _reset() -> None:
    global _lock, _free, _seen, _total, _unused, _kind, _make, _address
    _lock = threading.RLock()  # entered again if Python collects garbage while it is held
    _free = {}  # size -> blocks
    _seen = set()  # sizes that are asked for again and again
    _total = _unused = 0
    _kind, _make = "heap", lambda size: np.empty(size, np.uint8)
    _address = lambda block: block.ctypes.data


def _forked() -> None:
    """In a child process, which has no card and may not unlock what its parent has locked."""
    _lost.append(_free)
    _reset()


_lost = []
_reset()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forked)


def use(kind: str, make: Callable, address: Callable) -> None:
    """Take new blocks from `make`; `address` says where one starts."""
    global _kind, _make, _address
    with _lock:
        if kind != _kind:
            drop()
            _kind, _make, _address = kind, make, address


def drop() -> None:
    """Give unused blocks back to the system."""
    global _total, _unused
    with _lock:
        _total, _unused = _total - _unused, 0
        _free.clear()


def _back(kind: str, size: int, block, pid: int) -> None:
    global _total, _unused
    if pid != os.getpid():
        return _lost.append(block)
    with _lock:
        if kind == _kind and _unused + size <= KEEP:
            _free.setdefault(size, []).append(block)
            _unused += size
        else:
            _total -= size


class _Held:
    """Memory in use. The array made from this, and every view of that, keeps it alive."""

    def __init__(self, at: int, shape, dtype: np.dtype):
        self.__array_interface__ = {"version": 3, "data": (at, False), "shape": shape, "typestr": dtype.str}


def new(shape, dtype) -> np.ndarray:
    """`np.empty`, if it is large in a block that comes back here once no array refers to it."""
    global _total, _unused
    shape, dtype = (shape,) if isinstance(shape, int) else tuple(shape), np.dtype(dtype)
    n = math.prod(shape) * dtype.itemsize
    if not LEAST <= n <= KEEP:
        return np.empty(shape, dtype)
    step = 1 << max(12, n.bit_length() - 3)  # a few sizes, so that blocks fit again
    size = -(-n // step) * step
    with _lock:
        if had := _free.get(size):
            block = had.pop()
            _unused -= size
        else:
            if _total + size > MOST:
                drop()
            try:
                block = _make(size) if size in _seen and _total + size <= MOST else None
            except Exception:  # no more may be locked
                block = None
            if block is None:
                a = np.empty(shape, dtype)
                if len(_seen) < 1000:
                    weakref.finalize(a, _seen.add, size).atexit = False
                return a
            _total += size
        kind, at = _kind, _address(block)
    held = _Held(at, shape, dtype)
    weakref.finalize(held, _back, kind, size, block, os.getpid()).atexit = False
    return np.asarray(held)


class Inputs(list):
    """The arguments of one call. Those in `lent` are still the caller's own arrays: whoever reads one first
    may make the private copy on the way, as the CUDA back end does, and the runtime makes the rest."""

    def __init__(self, xs: Iterable[np.ndarray], lent: Iterable[int]):
        super().__init__(xs)
        self.lent = {*lent}


def lends(a: np.ndarray) -> bool:
    """Whether it may pay to leave the copying of `a` to who reads it."""
    return a.nbytes >= LEAST and a.flags.c_contiguous
