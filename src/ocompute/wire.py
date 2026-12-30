"""Frames for arrays between processes: a JSON header, then raw bytes. No pickle."""
from __future__ import annotations

import json
import struct

import numpy as np

DTYPES = {"uint8": np.uint8, "uint32": np.uint32, "int32": np.int32, "int64": np.int64, "uint64": np.uint64, "float16": np.float16, "float32": np.float32, "float64": np.float64}
MAX_FRAME = 8 << 30


def pack(head: dict, arrays=()) -> bytes:
    arrays = [np.ascontiguousarray(a).reshape(np.shape(a)) for a in arrays]
    h = json.dumps({**head, "arrays": [{"dtype": a.dtype.name, "shape": list(a.shape)} for a in arrays]}).encode()
    return b"".join([struct.pack("<I", len(h)), h, *[a.tobytes() for a in arrays]])


def unpack(data: bytes) -> tuple[dict, list[np.ndarray]]:
    if len(data) < 4 or (n := struct.unpack_from("<I", data)[0]) > len(data) - 4:
        raise ValueError("truncated frame")
    head = json.loads(data[4:4 + n])
    out, at = [], 4 + n
    for a in head.pop("arrays"):
        t, shape = DTYPES[a["dtype"]], tuple(int(s) for s in a["shape"])
        size = 1
        for s in shape:
            if s < 0:
                raise ValueError("negative dimension")
            size *= s
        end = at + size * np.dtype(t).itemsize
        if end > len(data):
            raise ValueError("truncated frame")
        out.append(np.frombuffer(data[at:end], t).reshape(shape))
        at = end
    return head, out


def read(f) -> tuple[dict, list[np.ndarray]] | None:
    """One length-prefixed frame from a stream, or None at its end."""
    n = f.read(8)
    if not n:
        return None
    if len(n) < 8 or (size := struct.unpack("<Q", n)[0]) > MAX_FRAME:
        raise ValueError("this is not an ocompute stream")
    data = f.read(size)
    if len(data) < size:
        raise ValueError("the stream ended inside a frame")
    return unpack(data)


def write(f, head: dict, arrays=()) -> None:
    data = pack(head, arrays)
    f.write(struct.pack("<Q", len(data)))
    f.write(data)
    f.flush()
