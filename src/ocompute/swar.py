"""64-way SWAR: a u1 graph rewritten, IR to IR, onto u64 bit-planes.

The last axis is packed 64 elements to a word. Any backend that has u64 can
run the result, so this is a rewrite and not a backend.
"""
from __future__ import annotations

import numpy as np

from . import ir
from .ir import Graph, Node, i32, u1, u64

W = 64
ONES = 2**64 - 1
_OPS = {"input", "const", "and", "or", "xor", "not", "eq", "select", "broadcast", "roll", "loop", "proj"}


def packable(g: Graph) -> bool:
    lanes = {s[-1] for d, s in g.inputs if d == u1 and s}
    if len(lanes) != 1 or (n := lanes.pop()) % W:
        return False
    return _ok(g, n) and all(o.shape and o.shape[-1] == n for o in g.outputs)


def _uniform(x: Node) -> bool:
    return x.op == "const" and x.size == 1


def _ok(g: Graph, n: int) -> bool:
    if any(d not in (u1, i32) for d, _ in g.inputs):
        return False
    for x in g.nodes:
        if x.op == "input" and x.dtype == i32:
            return False  # the loop counter is used
        if x.op not in _OPS or x.dtype != u1:
            return False
        if x.op == "broadcast" and not (_uniform(x.args[0]) or (x.args[0].shape and x.args[0].shape[-1] == n)):
            return False
        if x.op != "broadcast" and not _uniform(x) and (not x.shape or x.shape[-1] != n):
            return False
        if x.body is not None and not _ok(x.body, n):
            return False
    return True


def _shape(s):
    return (*s[:-1], s[-1] // W) if s else s


def pack(a: np.ndarray) -> np.ndarray:
    bits = np.packbits(np.ascontiguousarray(a), axis=-1, bitorder="little")
    return np.ascontiguousarray(bits).view(np.uint64)


def unpack(a: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.ascontiguousarray(a).view(np.uint8), axis=-1, bitorder="little")


def rewrite(g: Graph) -> Graph:
    memo: dict[str, Node] = {}
    for x in g.nodes:
        a = [memo[y.hash] for y in x.args]
        if x.op == "input":
            r = ir.input_(x.attr("index"), u64, _shape(x.shape))
        elif x.op == "const":
            r = ir.const(ONES if x.data.reshape(-1)[0] else 0, u64) if x.size == 1 else ir.const(pack(x.data), u64)
        elif x.op == "broadcast":
            r = ir.broadcast(a[0], _shape(x.shape))
        elif x.op == "eq":
            r = ~(a[0] ^ a[1])
        elif x.op == "select":
            r = (a[0] & a[1]) | (~a[0] & a[2])
        elif x.op == "roll":
            s, ax = x.attr("shift"), x.attr("axis")
            if ax < len(x.shape) - 1:
                r = ir.roll(a[0], s, ax)
            else:
                q, b = divmod(s, W)
                r = ir.roll(a[0], q, ax)
                if b:
                    r = (r << b) | (ir.roll(a[0], q + 1, ax) >> (W - b))
        elif x.op == "loop":
            body = rewrite(x.body)
            r = ir._mk("loop", a, u64, a[0].shape, body=body, steps=x.attr("steps"), carry=x.attr("carry"))
        elif x.op == "proj":
            r = ir._mk("proj", a, u64, _shape(x.shape), index=x.attr("index"))
        else:
            r = {"and": lambda: a[0] & a[1], "or": lambda: a[0] | a[1], "xor": lambda: a[0] ^ a[1], "not": lambda: ~a[0]}[x.op]()
        memo[x.hash] = r
    outs = tuple(ir.broadcast(memo[o.hash], _shape(o.shape)) for o in g.outputs)
    return Graph(tuple((u64, _shape(s)) if d == u1 else (d, s) for d, s in g.inputs), outs)
