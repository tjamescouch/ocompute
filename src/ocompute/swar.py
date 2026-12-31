"""64-way SWAR: a u1 graph rewritten, IR to IR, onto u64 bit-planes.

The last axis is packed 64 elements to a word. Any backend that has u64 can
run the result, so this is a rewrite and not a backend. A count of bits, such as
the neighbours of a Life cell, is an i32 that is held as planes too: one for each
binary digit it can have, lowest first.
"""
from __future__ import annotations

import functools

import numpy as np

from . import ir
from .ir import Graph, Node, i32, u1, u64

W = 64
ONES = 2**64 - 1
_OPS = {"input", "const", "and", "or", "xor", "not", "eq", "select", "broadcast", "roll", "loop", "proj"}
_COUNT_OPS = {"const", "cast", "add", "broadcast", "roll"}  # ops that may give a count


def packable(g: Graph) -> bool:
    lanes = {s[-1] for d, s in g.inputs if d == u1 and s}
    if len(lanes) != 1 or (n := lanes.pop()) % W:
        return False
    return _ok(g, n) and all(o.dtype == u1 and o.shape and o.shape[-1] == n for o in g.outputs)


def _uniform(x: Node) -> bool:
    return x.op == "const" and x.size == 1


def _ok(g: Graph, n: int) -> bool:
    if any(d not in (u1, i32) for d, _ in g.inputs):
        return False
    tops = _tops(g)
    for x in g.nodes:
        if x.op == "input" and x.dtype == i32:
            return False  # the loop counter is used
        if x.dtype == i32:
            if x.op not in _COUNT_OPS or not 0 <= tops[x.hash] < 2**31:
                return False
        elif x.dtype != u1 or not (x.op in _OPS or (x.op in ("lt", "cast") and x.args[0].dtype == i32)):
            return False
        if x.op == "loop" and any(a.dtype != u1 for a in x.args):
            return False
        if x.op == "broadcast" and not (_uniform(x.args[0]) or (x.args[0].shape and x.args[0].shape[-1] == n)):
            return False
        if x.op != "broadcast" and not _uniform(x) and (not x.shape or x.shape[-1] != n):
            return False
        if x.body is not None and not _ok(x.body, n):
            return False
    return True


def _tops(g: Graph) -> dict[str, int]:
    """The most each count can come to, or -1 where that is not known."""
    top: dict[str, int] = {}
    for x in g.nodes:
        a = [top.get(y.hash, -1) for y in x.args]
        if x.dtype != i32:
            t = 1
        elif x.op == "const":
            t = int(x.data.reshape(-1)[0]) if x.size == 1 else -1
        elif min(a, default=-1) < 0:
            t = -1
        else:
            t = sum(a)
        top[x.hash] = t
    return top


def _roll(a: Node, s: int, ax: int, last: bool) -> Node:
    if not last:
        return ir.roll(a, s, ax)
    q, b = divmod(s, W)
    r = ir.roll(a, q, ax)
    return (r << b) | (ir.roll(a, q + 1, ax) >> (W - b)) if b else r


def _add(a: list[Node], b: list[Node], width: int) -> list[Node]:
    out, carry = [], None
    for k in range(width):
        in_ = [p for p in (*a[k:k + 1], *b[k:k + 1], carry) if p is not None]
        if len(in_) == 3:
            half = in_[0] ^ in_[1]
            out.append(half ^ in_[2])
            carry = (in_[0] & in_[1]) | (half & in_[2])
        else:
            out.append(in_[0] ^ in_[1] if len(in_) == 2 else in_[0])
            carry = in_[0] & in_[1] if len(in_) == 2 else None
    return out


def _compare(op: str, a: list[Node], b: list[Node]) -> Node:
    zero = ir.broadcast(ir.const(0, u64), a[0].shape)
    r = ~zero if op == "eq" else zero
    for k in range(max(len(a), len(b))):
        x, y = (p[k] if k < len(p) else zero for p in (a, b))
        r = r & ~(x ^ y) if op == "eq" else (~x & y) | (~(x ^ y) & r)
    return r


def _shape(s):
    return (*s[:-1], s[-1] // W) if s else s


def pack(a: np.ndarray) -> np.ndarray:
    bits = np.packbits(np.ascontiguousarray(a), axis=-1, bitorder="little")
    return np.ascontiguousarray(bits).view(np.uint64)


def unpack(a: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.ascontiguousarray(a).view(np.uint8), axis=-1, bitorder="little")


def rewrite(g: Graph) -> Graph:
    memo: dict = {}  # a plane, or for a count the list of its planes
    tops = _tops(g)
    for x in g.nodes:
        a = [memo[y.hash] for y in x.args]
        if x.dtype == i32 or (x.op in ("eq", "lt", "cast") and x.args[0].dtype == i32):
            digits = max(1, tops[x.hash].bit_length())
            if x.op == "const":
                r = [ir.broadcast(ir.const(ONES if int(x.data.reshape(-1)[0]) >> k & 1 else 0, u64), x.shape) for k in range(digits)]
            elif x.op == "cast":
                r = [a[0]] if x.dtype == i32 else functools.reduce(lambda p, q: p | q, a[0])
            elif x.op == "add":
                r = _add(a[0], a[1], digits)
            elif x.op == "broadcast":
                r = [ir.broadcast(p, _shape(x.shape)) for p in a[0]]
            elif x.op == "roll":
                r = [_roll(p, x.attr("shift"), x.attr("axis"), x.attr("axis") == len(x.shape) - 1) for p in a[0]]
            else:
                r = _compare(x.op, a[0], a[1])
        elif x.op == "input":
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
            r = _roll(a[0], x.attr("shift"), x.attr("axis"), x.attr("axis") == len(x.shape) - 1)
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
