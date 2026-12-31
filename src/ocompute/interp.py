"""The reference oracle: evaluates a graph with numpy, one node at a time.

It shares no code with the kernel emitter, so agreement between the two is
evidence. Slow and plain on purpose.
"""
from __future__ import annotations

import numpy as np

from . import memory
from .ir import SEMIRINGS, DType, Graph, Node


def _wrap(x: np.ndarray, d: DType) -> np.ndarray:
    """Two's-complement wrap of int64 values into a fixed-point word."""
    m = 1 << d.bits
    y = np.mod(x, m)
    return np.where(y >= m // 2, y - m, y).astype(np.int32)


def _powmod(a, e: int, p: int):
    r, b = np.ones_like(a), a % p
    while e:
        if e & 1:
            r = r * b % p
        b, e = b * b % p, e >> 1
    return r


def _ufunc2(op: str, d: DType, a, b):
    if d.kind == "gf" and op in ("add", "sub", "mul"):
        x, y, p = a.astype(np.uint64), b.astype(np.uint64), np.uint64(d.param)
        r = {"add": lambda: x + y, "sub": lambda: x + p - y, "mul": lambda: x * y}[op]()
        return (r % p).astype(np.uint32)
    if d.kind == "fixed" and op in ("add", "sub", "mul"):
        x, y = a.astype(np.int64), b.astype(np.int64)
        r = {"add": lambda: x + y, "sub": lambda: x - y, "mul": lambda: (x * y) >> d.param}[op]()
        return _wrap(r, d)
    with np.errstate(all="ignore"):
        if op == "min":
            return np.minimum(a, b)  # NaN wins, whichever side it is on
        if op == "max":
            return np.maximum(a, b)
        f = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
             "and": np.bitwise_and, "or": np.bitwise_or, "xor": np.bitwise_xor,
             "eq": np.equal, "lt": np.less}[op]
        return f(a, b)


def _reduce(op: str, d: DType, a: np.ndarray, axes) -> np.ndarray:
    keep = [i for i in range(a.ndim) if i not in axes]
    x = a.transpose([*axes, *keep]).reshape(-1, *[a.shape[i] for i in keep])
    if d.kind == "float" and op == "add":
        return x.sum(axis=0, dtype=np.float64).astype(a.dtype)
    while len(x) > 1:  # pairwise, so it is vectorized for every carrier
        h = len(x) // 2
        y = _ufunc2(op, d, x[:h], x[h:2 * h])
        x = np.concatenate([y, x[2 * h:]]) if len(x) % 2 else y
    return x[0]


def _saturate(x: np.ndarray, d: DType) -> np.ndarray:
    """A whole f64 value to the word that `d` has, saturating at the ends; NaN to 0."""
    signed = d.kind != "uint"
    lo, hi = (-(1 << (d.bits - 1)), (1 << (d.bits - 1)) - 1) if signed else (0, (1 << d.bits) - 1)
    low, high = x <= float(lo), x >= float(hi + 1)
    r = np.where(low | high | np.isnan(x), 0.0, x).astype(d.storage)
    return np.where(low, d.storage.type(lo), np.where(high, d.storage.type(hi), r))


def _cast(a, src: DType, d: DType):
    if src.kind == "fixed":
        a = a.astype(np.float64) / (1 << src.param)
    if d.kind == "bool":
        return (a != 0).astype(np.uint8)
    if d.kind == "gf":
        return np.mod(a.astype(np.int64) if src.kind == "int" else a.astype(np.uint64), d.param).astype(np.uint32)
    if d.kind == "fixed":
        if a.dtype.kind != "f":
            return _wrap(np.left_shift(a.astype(np.int64), d.param), d)
        x = np.floor(a.astype(np.float64) * (1 << d.param))
        return _saturate(x, d) if src.kind == "float" else _wrap(x.astype(np.int64), d)
    if d.kind in ("int", "uint") and a.dtype.kind == "f":
        return _saturate(np.trunc(a.astype(np.float64)), d)
    return a.astype(d.storage)


def eval_op(n: Node, a: list[np.ndarray]) -> np.ndarray:
    d = n.dtype
    src = n.args[0].dtype if n.args else d
    op = n.op
    if op == "const":
        r = n.data
    elif op in ("add", "sub", "mul", "div", "min", "max", "and", "or", "xor", "eq", "lt"):
        r = _ufunc2(op, src, a[0], a[1])
    elif op in ("exp", "log", "sqrt", "sin", "cos", "tanh"):
        with np.errstate(all="ignore"):
            r = getattr(np, op)(a[0])
    elif op == "neg":
        r = _ufunc2("sub", d, np.zeros_like(a[0]), a[0]) if d.kind in ("gf", "fixed") else -a[0]
    elif op == "abs":
        r = _wrap(np.abs(a[0].astype(np.int64)), d) if d.kind == "fixed" else np.abs(a[0])
    elif op == "not":
        r = 1 - a[0] if d.kind == "bool" else ~a[0]
    elif op == "inv":
        r = _powmod(a[0].astype(np.uint64), d.param - 2, d.param)
    elif op == "shl":
        r = np.left_shift(a[0], a[0].dtype.type(n.attr("n")))
    elif op == "shr":
        r = np.right_shift(a[0], a[0].dtype.type(n.attr("n")))
    elif op == "cast":
        with np.errstate(all="ignore"):
            r = _cast(a[0], src, d)
    elif op == "select":
        r = np.where(a[0], a[1], a[2])
    elif op == "broadcast":
        r = np.broadcast_to(a[0], n.shape)
    elif op == "reshape":
        r = a[0].reshape(n.shape)
    elif op == "transpose":
        r = a[0].transpose(n.attr("perm"))
    elif op == "roll":
        r = np.roll(a[0], n.attr("shift"), n.attr("axis"))
    elif op == "slice":
        r = a[0][tuple(slice(s, s + st * (k - 1) + 1, st) for s, st, k in zip(n.attr("starts"), n.attr("steps"), n.shape))]
    elif op == "concat":
        r = np.concatenate(a, n.attr("axis"))
    elif op == "take":
        ax = n.attr("axis")
        r = np.take(a[0], np.clip(a[1], 0, a[0].shape[ax] - 1), axis=ax)
    elif op == "reduce":
        r = _reduce(n.attr("reducer"), d, a[0], n.attr("axes"))
    elif op in ("argmin", "argmax"):
        r = getattr(np, op)(a[0], axis=n.attr("axis"))
    elif op == "contract":
        plus, times = SEMIRINGS[n.attr("semiring")]
        x, y = a
        if d.kind == "float" and (plus, times) == ("add", "mul"):
            with np.errstate(all="ignore"):
                r = x @ y
        else:
            r = np.stack([_reduce(plus, d, _ufunc2(times, d, row[:, None], y), (0,)) for row in x])
    else:
        raise NotImplementedError(op)
    return np.asarray(r).astype(d.storage, copy=False)


def evaluate(g: Graph, inputs: list[np.ndarray]) -> list[np.ndarray]:
    """Inputs and outputs are in storage form (see DType.encode)."""
    env: dict[str, object] = {}
    for n in g.nodes:
        memory.checkpoint()
        if n.op == "input":
            v = inputs[n.attr("index")]
        elif n.op == "loop":
            args, k = [env[a.hash] for a in n.args], n.attr("carry")
            state, caps = args[:k], args[k:]
            for t in range(n.attr("steps")):
                state = evaluate(n.body, [np.asarray(t, np.int32), *state, *caps])
            v = state
        elif n.op == "proj":
            v = env[n.args[0].hash][n.attr("index")]
        else:
            v = eval_op(n, [env[a.hash] for a in n.args])
        env[n.hash] = v
    return [np.asarray(env[o.hash]) for o in g.outputs]
