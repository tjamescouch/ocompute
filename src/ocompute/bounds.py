"""How far rounding alone can move an answer.

`bounds` walks a graph once in f64 and carries, beside each value, a bound on
the error a correct target may have made by then, given the precision each node
is really computed in. A decision (a comparison, an argmin, a cast to an
integer) that the error could tip is marked, and so is all that follows it.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .interp import eval_op
from .ir import SEMIRINGS, UNARY_REAL, VIEWS, DType, Graph, Node, f64, u1

DEPTH = 4096  # the emitter sums in chunks, so error grows no further than this
LIBM = 64  # units in the last place granted to exp, log and the rest


class Bound(NamedTuple):
    v: np.ndarray  # the value: f64 for a real, storage form otherwise
    e: np.ndarray  # |a correct target's value - v| is at most this
    tipped: np.ndarray  # a decision above could have gone the other way


def _unit(d: DType) -> tuple[float, float, float]:
    i = np.finfo(d.storage)
    return float(i.eps) / 2, float(i.tiny), float(i.max)  # GPUs flush what is below `tiny`


def _exact(v) -> Bound:
    return Bound(v, np.zeros(np.shape(v)), np.zeros(np.shape(v), bool))


def _op(n: Node, d: DType, *args) -> np.ndarray:
    return eval_op(Node(n.op, n.args, d, n.shape, n.attrs), list(args))


def _real(d: DType, v, e, tipped) -> Bound:
    top = _unit(d)[2]
    over = np.isfinite(v) & ~(np.abs(v) + e <= top)
    e = np.where(over | ~np.isfinite(v), np.inf, e)
    return Bound(v, e, np.broadcast_to(tipped, np.shape(v)) | over)


def _round(d: DType, v, k=1.0):
    u, tiny, _ = _unit(d)
    return k * u * np.abs(v) + tiny


def _some(x):
    return np.where(np.isfinite(x), np.abs(x), 0.0)


def _summed(d: DType, v, e, tipped, mass) -> Bound:
    """A sum whose finite terms come to `mass`, signs aside. If that is past the
    top, a partial sum may overflow or not depending on the order of adding."""
    r = _real(d, v, e, tipped)
    risky = ~(mass <= _unit(d)[2])
    return Bound(r.v, np.where(risky, np.inf, r.e), r.tipped | risky)


def _near(a: Bound, b: Bound):
    e = a.e + b.e
    gap = np.abs(a.v.astype(np.float64) - b.v.astype(np.float64))
    return (e > 0) & ~(gap > e)


def _unary(n: Node, a: Bound) -> Bound:
    op, d = n.op, n.dtype
    v = a.v if op == "neg" else np.abs(a.v) if op == "abs" else getattr(np, op)(a.v)
    if op == "neg":
        return _real(d, -a.v, a.e, a.tipped)
    if op == "abs":
        return _real(d, v, a.e, a.tipped)
    if op == "exp":
        e = np.abs(v) * np.expm1(a.e)
    elif op == "log":
        e = np.where(a.v > a.e, a.e / (a.v - a.e), np.where(a.e > 0, np.inf, 0.0))
    elif op == "sqrt":
        e = np.where(a.v > a.e, a.e / (v + np.sqrt(np.abs(a.v - a.e)) + 1e-300), np.sqrt(a.e))
    elif op == "tanh":
        e = a.e * (1 - np.tanh(np.maximum(np.abs(a.v) - a.e, 0)) ** 2)
    else:  # sin, cos: reducing a large argument costs its own rounding
        e = a.e + 4 * _unit(d)[0] * np.abs(a.v)
    return _real(d, v, e + _round(d, v, LIBM), a.tipped)


def _mul(a: Bound, b: Bound):
    return np.abs(a.v) * b.e + np.abs(b.v) * a.e + a.e * b.e


def _binary(n: Node, a: Bound, b: Bound) -> Bound:
    op, d = n.op, n.dtype
    t = a.tipped | b.tipped
    if op in ("eq", "lt"):
        near = _near(a, b)
        return Bound(_op(n, u1, a.v, b.v), near.astype(float), near | t)
    v = _op(n, f64, a.v, b.v)
    if op in ("min", "max"):
        return _real(d, v, np.maximum(a.e, b.e), t)
    if op in ("add", "sub"):
        e = a.e + b.e
    elif op == "mul":
        e = _mul(a, b)
    else:
        room = np.abs(b.v) - b.e
        e = np.where(room > 0, (a.e + np.abs(v) * b.e) / np.where(room > 0, room, 1), np.where(b.e > 0, np.inf, 0.0))
    return _real(d, v, e + _round(d, v, 2), t)


def _cast(n: Node, a: Bound) -> Bound:
    s, d = n.args[0].dtype, n.dtype
    v = _op(n, d, a.v)
    if d.kind == "float":
        v = _op(n, f64, a.v)
        e = a.e / (1 << s.param) if s.kind == "fixed" else a.e
        return _real(d, v, e + _round(d, v), a.tipped)
    if s.kind != "float":
        return _unknown(v, a)
    if d.kind == "bool":
        gap = ((a.e > 0) & ~(np.abs(a.v) > a.e)).astype(float)
    else:
        lo, hi = (_op(n, d, np.where(np.isfinite(x), x, a.v)).astype(np.float64) for x in (a.v - a.e, a.v + a.e))
        gap = np.where(np.isinf(a.e), np.inf, np.abs(hi - lo))
    return Bound(v, gap, a.tipped | (gap > 0))


def _unknown(v, *args: Bound) -> Bound:
    """An exact operation: exact while its operands are, unknown after."""
    if not any(a.e.any() for a in args):
        t = args[0].tipped if len(args) == 1 and args[0].tipped.shape == np.shape(v) else np.full(np.shape(v), any(a.tipped.any() for a in args))
        return Bound(v, np.zeros(np.shape(v)), t)
    if v.dtype == np.uint8 and all(a.e.shape == np.shape(v) for a in args):
        bad = np.maximum.reduce([a.e for a in args]) > 0
        return Bound(v, bad.astype(float), bad)
    if all(a.e.shape == np.shape(v) for a in args):
        bad = np.maximum.reduce([a.e for a in args]) > 0
        return Bound(v, np.where(bad, np.inf, 0.0), bad)
    return Bound(v, np.full(np.shape(v), np.inf), np.full(np.shape(v), True))


def _reduce(n: Node, a: Bound) -> Bound:
    op, d, ax = n.attr("reducer"), n.dtype, n.attr("axes")
    if d.kind != "float":
        v = _op(n, d, a.v)
        if not a.e.any():
            return _exact(v)
        bad = (a.e > 0).any(axis=ax)
        return Bound(v, np.where(bad, 1.0 if d == u1 else np.inf, 0.0), bad)
    v, t = _op(n, f64, a.v), a.tipped.any(axis=ax)
    if op in ("min", "max"):
        return _real(d, v, a.e.max(axis=ax), t)
    k = min(a.v.size // max(v.size, 1), DEPTH)
    if op == "add":
        return _summed(d, v, a.e.sum(axis=ax) + _round(d, np.abs(a.v).sum(axis=ax), k), t, _some(a.v).sum(axis=ax))
    big = np.prod(np.abs(a.v) + a.e, axis=ax)
    return _real(d, v, big - np.prod(np.abs(a.v), axis=ax) + _round(d, big, 2 * k), t)


def _arg(n: Node, a: Bound) -> Bound:
    v, ax = _op(n, n.dtype, a.v), n.attr("axis")
    best = lambda x: np.take_along_axis(x, np.expand_dims(v, ax).astype(np.int64), ax)  # noqa: E731
    e = a.e + best(a.e)
    gap = np.abs(a.v.astype(np.float64) - best(a.v).astype(np.float64))
    rival = (e > 0) & ~(gap > e)
    np.put_along_axis(rival, np.expand_dims(v, ax).astype(np.int64), False, ax)
    bad = rival.any(axis=ax)
    return Bound(v, np.where(bad, np.inf, 0.0), bad)


def _contract(n: Node, a: Bound, b: Bound) -> Bound:
    d = n.dtype
    if d.kind != "float":
        return _unknown(_op(n, d, a.v, b.v), a, b)
    plus, times = SEMIRINGS[n.attr("semiring")]
    v, K = _op(n, f64, a.v, b.v), a.v.shape[1]
    A, B = np.abs(a.v), np.abs(b.v)
    if (plus, times) == ("add", "mul"):
        e = A @ b.e + a.e @ B + a.e @ b.e + _round(d, A @ B, K + 1)
        return _summed(d, v, e, a.tipped.any(axis=1)[:, None] | b.tipped.any(axis=0)[None], _some(a.v) @ _some(b.v))
    else:
        rows = []
        for x, ex, ax in zip(a.v, a.e, A):
            if times == "add":
                t = ex[:, None] + b.e + _round(d, x[:, None] + b.v)
            elif times == "mul":
                t = ax[:, None] * b.e + ex[:, None] * B + ex[:, None] * b.e + _round(d, ax[:, None] * B)
            else:
                t = np.maximum(ex[:, None], b.e)
            rows.append(t.max(axis=0))
        e = np.stack(rows)
    t = a.tipped.any(axis=1)[:, None] | b.tipped.any(axis=0)[None]
    return _real(d, v, e, t)


def _node(n: Node, a: list[Bound]) -> Bound:
    op, d = n.op, n.dtype
    real = d.kind == "float"
    if op == "const":
        return _exact(n.data.astype(np.float64) if real else n.data)
    if op in VIEWS:
        return Bound(_op(n, f64 if real else d, *[x.v for x in a]), _op(n, f64, *[x.e for x in a]), _op(n, u1, *[x.tipped for x in a]).astype(bool))
    if op == "select":
        c, x, y = a
        v = _op(n, f64 if real else d, c.v, x.v, y.v)
        gap = np.abs(x.v.astype(np.float64) - y.v.astype(np.float64)) + np.maximum(x.e, y.e)
        gap = np.where(np.isnan(gap), np.inf, gap)
        return Bound(v, np.where(c.e > 0, gap, np.where(c.v, x.e, y.e)), (c.e > 0) | c.tipped | np.where(c.v, x.tipped, y.tipped))
    if op == "take":
        x, i = a
        dt = f64 if real else d
        if i.e.any():
            v = _op(n, dt, x.v, i.v)
            return Bound(v, np.full(v.shape, np.inf), np.full(v.shape, True))
        return Bound(_op(n, dt, x.v, i.v), _op(n, f64, x.e, i.v), _op(n, u1, x.tipped, i.v).astype(bool))
    if op == "cast":
        return _cast(n, a[0])
    if op == "reduce":
        return _reduce(n, a[0])
    if op in ("argmin", "argmax"):
        return _arg(n, a[0])
    if op == "contract":
        return _contract(n, *a)
    if op in ("eq", "lt") or (real and len(a) == 2):
        return _binary(n, *a)
    if real:
        assert op in UNARY_REAL | {"neg", "abs"}, op
        return _unary(n, a[0])
    return _unknown(_op(n, d, *[x.v for x in a]), *a)


def _walk(g: Graph, inputs: list[Bound]) -> list[Bound]:
    env: dict[str, object] = {}
    for n in g.nodes:
        if n.op == "input":
            r = inputs[n.attr("index")]
        elif n.op == "loop":
            a, k = [env[x.hash] for x in n.args], n.attr("carry")
            r = a[:k]
            for t in range(n.attr("steps")):
                r = _walk(n.body, [_exact(np.asarray(t, np.int32)), *r, *a[k:]])
        elif n.op == "proj":
            r = env[n.args[0].hash][n.attr("index")]
        else:
            r = _node(n, [env[x.hash] for x in n.args])
        env[n.hash] = r
    return [env[o.hash] for o in g.outputs]


def bounds(g: Graph, inputs: list[np.ndarray]) -> list[Bound]:
    """One `Bound` per output, for inputs in storage form."""
    with np.errstate(all="ignore"):
        return _walk(g, [_exact(x.astype(np.float64) if d.kind == "float" else x) for x, (d, _) in zip(inputs, g.inputs)])
