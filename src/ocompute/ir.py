"""Hardware-neutral intermediate representation.

A graph is an immutable DAG of `Node`s. Every node has a carrier (`DType`), a
shape, and a content hash; nothing in here knows about devices. Arithmetic is
overloaded on `Node`, so tracing a function is just calling it on inputs.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import json
import math
import operator
import os
import threading
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable, Iterable, Sequence

import numpy as np


class IRError(TypeError):
    """The program is not expressible, or is ill-typed. Always names the construct."""


# ---------------------------------------------------------------- carriers


@dataclass(frozen=True)
class DType:
    """A carrier: how a value is stored, and what + and * mean on it."""

    kind: str  # "float" | "int" | "uint" | "bool" | "gf" | "fixed"
    bits: int
    param: int = 0  # the modulus of gf, the fraction bits of fixed

    @cached_property
    def name(self) -> str:
        if self.kind == "gf":
            return f"gf({self.param})"
        if self.kind == "fixed":
            return f"q({self.bits - self.param},{self.param})"
        return {"float": "f", "int": "i", "uint": "u", "bool": "u"}[self.kind] + str(self.bits)

    @cached_property
    def storage(self) -> np.dtype:
        if self.kind == "bool":
            return np.dtype(np.uint8)
        if self.kind == "gf":
            return np.dtype(np.uint32)
        if self.kind == "fixed":
            return np.dtype(np.int32)
        return np.dtype(f"{self.name[0]}{self.bits // 8}")

    @property
    def exact(self) -> bool:
        return self.kind != "float"

    def __repr__(self) -> str:
        return self.name

    def encode(self, value, new=np.empty) -> np.ndarray:
        """A host array of its own in this carrier's storage, made by `new` if it is large; refuses lossy conversion."""
        a = np.asarray(value)
        if a.dtype.kind not in "biuf":
            raise IRError(f"{self} cannot hold a value of type {type(value).__name__ if a.dtype.kind == 'O' else a.dtype}")
        if self.kind == "bool":
            if a.dtype != bool and not np.isin(a, (0, 1)).all():
                raise IRError("u1 input holds values other than 0 and 1")
            return _copy(a.view(np.uint8), new) if a.dtype == bool and _clean(a) else a.astype(np.uint8)
        if self.kind == "gf":
            if a.dtype.kind not in "iub":
                raise IRError(f"{self} input must be integers, got {a.dtype}")
            if a.dtype == np.uint32 and a.size and a.max() < self.param:
                return _copy(a, new)
            return np.mod(a, self.param).astype(np.uint32)
        if self.kind == "fixed":
            scaled = np.rint(np.asarray(a, np.float64) * (1 << self.param))
            top = 1 << (self.bits - 1)
            if (scaled >= top).any() or (scaled < -top).any():
                raise IRError(f"input does not fit in {self}")
            return scaled.astype(np.int32)
        if self.kind in ("int", "uint"):
            if a.dtype.kind not in "iub":
                raise IRError(f"{self} input must be integers, got {a.dtype}")
            info = np.iinfo(self.storage)
            if a.size and (int(a.min()) < info.min or int(a.max()) > info.max):
                raise IRError(f"input does not fit in {self}")
        return _copy(a, new) if a.dtype == self.storage else a.astype(self.storage)

    def holds(self, a: np.ndarray) -> bool:
        """Whether every storage word in `a` is a value of this carrier."""
        if self.kind == "bool":
            return bool((a <= 1).all())
        if self.kind == "gf":
            return bool((a < self.param).all())
        if self.kind == "fixed":
            top = 1 << (self.bits - 1)
            return bool(((a >= -top) & (a < top)).all())
        return True

    def decode(self, a: np.ndarray) -> np.ndarray:
        """The value a caller sees: bools for u1, reals for fixed point."""
        if self.kind == "bool":
            return a.view(bool) if _clean(a) else a.astype(bool)
        if self.kind == "fixed":
            return a.astype(np.float64) / (1 << self.param)
        return a


f16, f32, f64 = (DType("float", b) for b in (16, 32, 64))
i32, i64, u32, u64 = DType("int", 32), DType("int", 64), DType("uint", 32), DType("uint", 64)
u1 = DType("bool", 1)


def _clean(a: np.ndarray) -> bool:
    """Whether these bytes are all 0 or 1, as numpy's own bools are."""
    return a.size == 0 or a.view(np.uint8).max() <= 1


def _copy(a: np.ndarray, new=np.empty) -> np.ndarray:
    """A copy of `a` in an array made by `new`, by several threads if that is worth starting them."""
    if a.nbytes < 1 << 20:
        return a.astype(a.dtype)
    a = np.ascontiguousarray(a)
    out, k = new(a.shape, a.dtype), min(4, os.cpu_count() or 1) if a.nbytes >= 1 << 24 else 1
    x, y = a.reshape(-1), out.reshape(-1)
    cuts = [x.size * i // k for i in range(k + 1)]
    ts = [threading.Thread(target=np.copyto, args=(y[i:j], x[i:j])) for i, j in zip(cuts[1:], cuts[2:])]
    for t in ts:
        t.start()
    np.copyto(y[:cuts[1]], x[:cuts[1]])
    for t in ts:
        t.join()
    return out


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for q in (2, 3, 5, 7):
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7):  # deterministic below 3.2e9
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def gf(p: int) -> DType:
    """The prime field GF(p), p < 2^31."""
    if not (2 <= p < 2**31 and _is_prime(p)):
        raise IRError(f"gf({p}): the modulus must be a prime below 2^31")
    return DType("gf", 32, p)


def fixed(m: int, n: int) -> DType:
    """Signed Q(m, n): m integer bits (sign included), n fraction bits, wrapping."""
    if m < 1 or n < 0 or m + n > 32:
        raise IRError(f"q({m},{n}): needs m >= 1, n >= 0, m + n <= 32")
    return DType("fixed", m + n, n)


def dtype_of(name: str) -> DType:
    for d in (f16, f32, f64, i32, i64, u32, u64, u1):
        if d.name == name:
            return d
    if name.startswith("gf("):
        return gf(int(name[3:-1]))
    if name.startswith("q("):
        m, n = name[2:-1].split(",")
        return fixed(int(m), int(n))
    raise IRError(f"unknown carrier {name!r}")


def infer_dtype(a: np.ndarray) -> DType:
    d = _CARRIERS.get(a.dtype.str[1:])
    if d is None:
        raise IRError(f"no carrier for numpy dtype {a.dtype}; pass oc.array(x, dtype)")
    return d


_CARRIERS = {"f2": f16, "f4": f32, "f8": f64, "i4": i32, "i8": i64, "u4": u32, "u8": u64, "b1": u1}


# ---------------------------------------------------------------- semirings

# name -> (plus, times). One combinator (`contract`) covers all of them.
SEMIRINGS = {
    "plus_times": ("add", "mul"),
    "min_plus": ("min", "add"),
    "max_plus": ("max", "add"),
    "max_min": ("max", "min"),
    "min_max": ("min", "max"),
    "max_times": ("max", "mul"),
    "or_and": ("or", "and"),
    "xor_and": ("xor", "and"),
}

UNARY_REAL = {"exp", "log", "sqrt", "sin", "cos", "tanh"}
UNARY = UNARY_REAL | {"neg", "abs", "not", "inv", "shl", "shr", "cast"}
BINARY = {"add", "sub", "mul", "div", "min", "max", "and", "or", "xor", "eq", "lt"}
ELEMENTWISE = UNARY | BINARY | {"select"}
VIEWS = {"broadcast", "reshape", "transpose", "roll", "slice", "concat"}
COMMUTATIVE = {"add", "mul", "min", "max", "and", "or", "xor", "eq"}
REDUCERS = {"add", "mul", "min", "max", "and", "or", "xor"}

_OPS_BY_KIND = {
    "float": {"add", "sub", "mul", "div", "min", "max", "eq", "lt", "neg", "abs"} | UNARY_REAL,
    "int": {"add", "sub", "mul", "min", "max", "eq", "lt", "neg", "abs", "and", "or", "xor", "not", "shl", "shr"},
    "uint": {"add", "sub", "mul", "min", "max", "eq", "lt", "and", "or", "xor", "not", "shl", "shr"},
    "bool": {"and", "or", "xor", "not", "eq"},
    "gf": {"add", "sub", "mul", "neg", "inv", "eq"},
    "fixed": {"add", "sub", "mul", "min", "max", "eq", "lt", "neg", "abs"},
}


def _check_op(op: str, d: DType) -> None:
    if op not in _OPS_BY_KIND[d.kind]:
        raise IRError(f"{op!r} is not defined on {d}")


# ---------------------------------------------------------------- nodes


@dataclass(frozen=True, eq=False, init=False)
class Node:
    op: str
    args: tuple["Node", ...]
    dtype: DType
    shape: tuple[int, ...]
    attrs: tuple = ()  # sorted (key, value) pairs
    data: np.ndarray | None = field(default=None, repr=False)  # for const
    body: "Graph | None" = field(default=None, repr=False)  # for loop

    __array_ufunc__ = None  # numpy defers to our operators

    def __init__(self, op, args, dtype, shape, attrs=(), data=None, body=None):
        d = self.__dict__  # past the frozen `__setattr__`, in half the time that dataclass's own takes
        d["op"], d["args"], d["dtype"], d["shape"], d["attrs"], d["data"], d["body"] = op, args, dtype, shape, attrs, data, body

    def attr(self, key):
        return dict(self.attrs)[key]

    @cached_property
    def hash(self) -> str:
        head, args = repr((self.op, self.dtype.name, self.shape, self.attrs)).encode(), b""
        for a in self.args:
            args += bytes.fromhex(a.hash)
        if self.data is None and self.body is None:
            return hashlib.sha256(head + args).hexdigest()
        h = hashlib.sha256(head)
        if self.data is not None:
            h.update(np.ascontiguousarray(self.data))
        if self.body is not None:
            h.update(self.body.hash.encode())
        h.update(args)
        return h.hexdigest()

    @cached_property
    def same(self):
        """The one real value that a constant has everywhere, or None."""
        if self.op == "broadcast":
            return self.args[0].same
        if self.op != "const" or self.data is None:
            return None
        v = self.dtype.decode(self.data)
        return v.flat[0].item() if (v == v.flat[0]).all() else None

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def T(self) -> "Node":
        return transpose(self)

    def __bool__(self):
        raise IRError("a traced value has no truth value; use oc.where for data-dependent choice")

    def __array__(self, *a, **k):
        raise IRError("a traced value was passed to numpy; use the ocompute function instead")

    def __add__(self, o): return binary("add", self, o)
    def __radd__(self, o): return binary("add", o, self)
    def __sub__(self, o): return binary("sub", self, o)
    def __rsub__(self, o): return binary("sub", o, self)
    def __mul__(self, o): return binary("mul", self, o)
    def __rmul__(self, o): return binary("mul", o, self)
    def __truediv__(self, o): return divide(self, o)
    def __rtruediv__(self, o): return divide(o, self)
    def __and__(self, o): return binary("and", self, o)
    def __rand__(self, o): return binary("and", o, self)
    def __or__(self, o): return binary("or", self, o)
    def __ror__(self, o): return binary("or", o, self)
    def __xor__(self, o): return binary("xor", self, o)
    def __rxor__(self, o): return binary("xor", o, self)
    def __neg__(self): return unary("neg", self)
    def __invert__(self): return unary("not", self)
    def __lshift__(self, n): return unary("shl", self, n=int(n))
    def __rshift__(self, n): return unary("shr", self, n=int(n))
    def __lt__(self, o): return binary("lt", self, o)
    def __gt__(self, o): return binary("lt", o, self)
    def __le__(self, o): return _at_most(self, o)
    def __ge__(self, o): return _at_most(o, self)
    def __eq__(self, o): return binary("eq", self, o)
    def __ne__(self, o): return ~binary("eq", self, o)
    __hash__ = object.__hash__  # nodes are told apart by identity here, by content in `hash`

    def sum(self, axis=None) -> "Node":
        return reduce("add", self, axis)

    def min(self, axis=None) -> "Node":
        return reduce("min", self, axis)

    def max(self, axis=None) -> "Node":
        return reduce("max", self, axis)

    def __matmul__(self, o): return contract(self, o)
    def __rmatmul__(self, o): return contract(o, self)

    def __pow__(self, n: int):
        if not isinstance(n, int) or n < 0:
            raise IRError("** takes a constant non-negative integer")
        out, base = None, self
        while n:
            if n & 1:
                out = base if out is None else out * base
            base, n = (base * base if n > 1 else base), n >> 1
        return const(1, self.dtype) if out is None else out

    def __getitem__(self, idx):
        return _index(self, idx)


def _mk(op, args, dtype, shape, body=None, data=None, **attrs) -> Node:
    if 0 in shape:
        raise IRError(f"{op}: empty shapes are not supported, got {tuple(shape)}")
    return Node(op, tuple(args), dtype, tuple(map(int, shape)), tuple(sorted(attrs.items())) if attrs else (), data, body)


def input_(i: int, dtype: DType, shape: Sequence[int]) -> Node:
    return _mk("input", (), dtype, shape, index=i)


def const(value, dtype: DType | None = None) -> Node:
    if isinstance(value, Node):
        return value
    if type(value) in (int, float, bool):
        return _number(value, dtype, str(value))
    a = np.asarray(value)
    dtype = dtype or infer_dtype(a)
    data = np.ascontiguousarray(dtype.encode(a)).reshape(a.shape)
    if a.size > 4096 and (words := data.reshape(-1).view(f"u{data.itemsize}")).max() == words.min():
        # One word throughout: nothing to hash, store or load.
        return broadcast(_mk("const", (), dtype, (), data=data.reshape(-1)[:1].reshape(()).copy()), a.shape)
    return _mk("const", (), dtype, a.shape, data=data)


@functools.lru_cache(1024, typed=True)
def _number(value, dtype: DType | None, text: str) -> Node:
    """One node for each Python number. `text` tells -0.0 from 0.0."""
    n = const(np.asarray(value), dtype)
    n.data.flags.writeable = False  # every graph with this number shares it
    return n


def _lift(a, b) -> tuple[Node, Node]:
    if not isinstance(a, Node):
        a = const(a, b.dtype)
    if not isinstance(b, Node):
        b = const(b, a.dtype)
    if a.dtype != b.dtype:
        raise IRError(f"carriers differ: {a.dtype} and {b.dtype}; cast one explicitly")
    if a.shape == b.shape:
        return a, b
    try:
        shape = np.broadcast_shapes(a.shape, b.shape)
    except ValueError as e:
        raise IRError(str(e)) from None
    return broadcast(a, shape), broadcast(b, shape)


def _fold(op: str, args: Sequence[Node], dtype, attrs) -> Node | None:
    """Fold small exact constants with the reference interpreter."""
    if args[0].op == "const" and all(a.op == "const" for a in args) and args[0].size <= 4096 and all(a.dtype.exact for a in args) and dtype.exact:
        from .interp import eval_op

        n = _mk(op, args, dtype, args[0].shape, **attrs)
        return _mk("const", (), dtype, n.shape, data=np.ascontiguousarray(eval_op(n, [a.data for a in args])).reshape(n.shape))
    return None


def unary(op: str, a: Node, **attrs) -> Node:
    _check_op(op, a.dtype)
    if op in ("shl", "shr"):
        n = attrs["n"]
        if not 0 <= n < a.dtype.bits:
            raise IRError(f"shift by {n} is outside {a.dtype}")
        if n == 0:
            return a
    if op in ("not", "neg") and a.op == op:
        return a.args[0]
    f = _fold(op, [a], a.dtype, attrs)
    return _mk(op, (a,), a.dtype, a.shape, **attrs) if f is None else f


def binary(op: str, a, b) -> Node:
    a, b = _lift(a, b)
    d = a.dtype
    _check_op(op, d)
    if op in COMMUTATIVE and a.hash > b.hash:
        a, b = b, a
    out = u1 if op in ("eq", "lt") else d
    if (f := _fold(op, [a, b], out, {})) is not None:
        return f
    # Identities. x*0 -> 0 only where it is exact (not for floats: nan, -0).
    for x, y in ((a, b), (b, a)):
        if (c := y.same) is None:
            continue
        if op == "mul" and c == 1:
            return x
        if op == "mul" and d.exact and c == 0:
            return y
        if op in ("add", "xor", "or") and d.exact and c == 0:
            return x
        if op == "and" and c == 0:
            return y
        if d.kind == "bool" and c == 1:
            if op == "and":
                return x
            if op == "or":
                return y
            if op == "xor":
                return ~x
    if op == "sub" and d.exact and b.same == 0:
        return a
    if a.hash == b.hash:
        if op in ("and", "or", "min", "max"):
            return a
        if op in ("xor", "sub") and d.exact:
            return broadcast(const(0, d), a.shape)
    return _mk(op, (a, b), out, a.shape)


def _at_most(a, b) -> Node:
    """a <= b. Not `~(b < a)` on reals, where NaN is neither above nor below."""
    a, b = _lift(a, b)
    return binary("lt", a, b) | binary("eq", a, b) if a.dtype.kind == "float" else ~binary("lt", b, a)


def divide(a, b) -> Node:
    a, b = _lift(a, b)
    if a.dtype.kind == "gf":
        return a * unary("inv", b)
    return binary("div", a, b)


def equal(a, b) -> Node:
    return binary("eq", a, b)


def where(c: Node, a, b) -> Node:
    if c.dtype != u1:
        raise IRError(f"where: the condition must be u1, got {c.dtype}")
    a, b = _lift(a, b)
    if c.shape != a.shape:
        shape = np.broadcast_shapes(c.shape, a.shape)
        c, a, b = (broadcast(x, shape) for x in (c, a, b))
    if a.hash == b.hash:
        return a
    return _mk("select", (c, a, b), a.dtype, a.shape)


def cast(a: Node, d: DType) -> Node:
    if a.dtype == d:
        return a
    if "fixed" in (a.dtype.kind, d.kind) and "gf" in (a.dtype.kind, d.kind):
        raise IRError(f"no cast from {a.dtype} to {d}")
    if d.kind == "gf" and a.dtype.kind not in ("int", "uint", "bool"):
        raise IRError(f"no cast from {a.dtype} to {d}")
    f = _fold("cast", [a], d, {})
    return _mk("cast", (a,), d, a.shape) if f is None else f


# ---------------------------------------------------------------- shape operations


def broadcast(a: Node, shape: Sequence[int]) -> Node:
    shape = tuple(map(int, shape))
    if a.shape == shape:
        return a
    try:
        ok = (not a.shape and min(shape) > 0) or np.broadcast_shapes(a.shape, shape) == shape
    except ValueError:
        ok = False
    if not ok:
        raise IRError(f"cannot broadcast {a.shape} to {shape}")
    if a.op == "broadcast":
        a = a.args[0]
    return _mk("broadcast", (a,), a.dtype, shape)


def reshape(a: Node, shape: Sequence[int]) -> Node:
    shape = list([shape] if isinstance(shape, int) else shape)
    if -1 in shape:
        i = shape.index(-1)
        rest = math.prod(s for s in shape if s != -1)
        shape[i] = a.size // max(rest, 1)
    if math.prod(shape) != a.size:
        raise IRError(f"cannot reshape {a.shape} to {tuple(shape)}")
    if tuple(shape) == a.shape:
        return a
    if a.op == "reshape":
        return reshape(a.args[0], shape)
    return _mk("reshape", (a,), a.dtype, shape)


def transpose(a: Node, perm: Sequence[int] | None = None) -> Node:
    perm = tuple(reversed(range(a.ndim))) if perm is None else tuple(p % a.ndim for p in perm)
    if sorted(perm) != list(range(a.ndim)):
        raise IRError(f"transpose: {perm} is not a permutation of {a.ndim} axes")
    if perm == tuple(range(a.ndim)):
        return a
    if a.op == "transpose":
        inner = a.attr("perm")
        return transpose(a.args[0], [inner[p] for p in perm])
    return _mk("transpose", (a,), a.dtype, [a.shape[p] for p in perm], perm=perm)


def _axis(a: Node, axis: int) -> int:
    if not -a.ndim <= axis < a.ndim:
        raise IRError(f"axis {axis} is outside a {a.ndim}-dimensional value")
    return axis % a.ndim


def roll(a: Node, shift: int, axis: int = -1) -> Node:
    axis = _axis(a, axis)
    shift = int(shift) % a.shape[axis]
    if a.op == "roll" and a.attr("axis") == axis:
        return roll(a.args[0], shift + a.attr("shift"), axis)
    return a if shift == 0 else _mk("roll", (a,), a.dtype, a.shape, shift=shift, axis=axis)


def concat(xs: Sequence[Node], axis: int = 0) -> Node:
    xs = list(xs)
    axis = _axis(xs[0], axis)
    for x in xs[1:]:
        same = x.ndim == xs[0].ndim and all(s == t for i, (s, t) in enumerate(zip(x.shape, xs[0].shape)) if i != axis)
        if x.dtype != xs[0].dtype or not same:
            raise IRError("concat: carriers and other axes must match")
    shape = list(xs[0].shape)
    shape[axis] = sum(x.shape[axis] for x in xs)
    return xs[0] if len(xs) == 1 else _mk("concat", xs, xs[0].dtype, shape, axis=axis)


def stack(xs: Sequence[Node], axis: int = 0) -> Node:
    axis %= xs[0].ndim + 1
    return concat([reshape(x, x.shape[:axis] + (1,) + x.shape[axis:]) for x in xs], axis)


def _index(a: Node, idx) -> Node:
    idx = idx if isinstance(idx, tuple) else (idx,)
    if Ellipsis in [i for i in idx if not isinstance(i, Node)]:
        k = next(j for j, i in enumerate(idx) if i is Ellipsis)
        idx = idx[:k] + (slice(None),) * (a.ndim - len(idx) + 1) + idx[k + 1:]
    if len(idx) > a.ndim:
        raise IRError("too many indices")
    idx = idx + (slice(None),) * (a.ndim - len(idx))
    if any(isinstance(i, Node) for i in idx):
        if not isinstance(idx[0], Node) or any(not isinstance(i, slice) or i != slice(None) for i in idx[1:]):
            raise IRError("a traced index is supported on the first axis only; use oc.take")
        return take(a, idx[0], 0)
    starts, steps, shape, keep = [], [], [], []
    for i, n in zip(idx, a.shape):
        if isinstance(i, slice):
            s, e, st = i.indices(n)
            if st < 1:
                raise IRError("negative slice steps are not supported")
            starts.append(s), steps.append(st), shape.append(len(range(s, e, st))), keep.append(True)
        else:
            if not -n <= int(i) < n:
                raise IRError(f"index {i} is out of range for an axis of {n}")
            starts.append(int(i) % n), steps.append(1), shape.append(1), keep.append(False)
    out = a
    if tuple(shape) != a.shape:
        out = _mk("slice", (a,), a.dtype, shape, starts=tuple(starts), steps=tuple(steps))
    return reshape(out, [s for s, k in zip(shape, keep) if k])


def take(a: Node, i, axis: int = 0) -> Node:
    """a[i] along `axis`, i traced; indices are clamped into range."""
    axis = _axis(a, axis)
    i = const(i)
    if i.dtype == i64:  # clamped first, so that narrowing loses nothing
        i = cast(binary("max", binary("min", i, a.shape[axis] - 1), 0), i32)
    if i.dtype != i32:
        raise IRError(f"take: indices must be i32 or i64, got {i.dtype}")
    return _mk("take", (a, i), a.dtype, a.shape[:axis] + i.shape + a.shape[axis + 1:], axis=axis)


def iota(n: int) -> Node:
    return const(np.arange(n, dtype=np.int32))


# ---------------------------------------------------------------- reductions and loops


def reduce(op: str, a: Node, axis=None, keepdims: bool = False) -> Node:
    if op not in REDUCERS:
        raise IRError(f"{op!r} is not a reducer")
    _check_op(op, a.dtype)
    axes = range(a.ndim) if axis is None else ([axis] if isinstance(axis, int) else axis)
    axes = tuple(sorted({_axis(a, x) for x in axes}))
    out = a
    if axes:
        out = _mk("reduce", (a,), a.dtype, [s for i, s in enumerate(a.shape) if i not in axes], reducer=op, axes=axes)
    return reshape(out, [1 if i in axes else s for i, s in enumerate(a.shape)]) if keepdims else out


def arg_reduce(op: str, a: Node, axis: int = -1) -> Node:
    """argmin / argmax: the `@[i]` of a finite selection. Ties take the first."""
    _check_op("lt", a.dtype)
    axis = _axis(a, axis)
    return _mk(op, (a,), i32, a.shape[:axis] + a.shape[axis + 1:], axis=axis)


def contract(a, b, semiring: str = "plus_times") -> Node:
    """Matrix product over any semiring; vectors are promoted as in numpy."""
    if semiring not in SEMIRINGS:
        raise IRError(f"unknown semiring {semiring!r}; have {', '.join(SEMIRINGS)}")
    a = const(a, b.dtype) if not isinstance(a, Node) else a
    b = const(b, a.dtype) if not isinstance(b, Node) else b
    if a.dtype != b.dtype:
        raise IRError(f"carriers differ: {a.dtype} and {b.dtype}")
    if a.dtype.kind == "bool" and semiring == "plus_times":
        semiring = "xor_and"  # GF(2)
    for op in SEMIRINGS[semiring]:
        _check_op(op, a.dtype)
    if not (1 <= a.ndim <= 2 and 1 <= b.ndim <= 2):
        raise IRError("contract takes vectors and matrices")
    A = reshape(a, (1, a.size)) if a.ndim == 1 else a
    B = reshape(b, (b.size, 1)) if b.ndim == 1 else b
    if A.shape[1] != B.shape[0]:
        raise IRError(f"contract: {a.shape} and {b.shape} do not align")
    out = _mk("contract", (A, B), a.dtype, (A.shape[0], B.shape[1]), semiring=semiring)
    return reshape(out, ([] if a.ndim == 1 else [A.shape[0]]) + ([] if b.ndim == 1 else [B.shape[1]]))


def iterate(fn: Callable, state, steps: int):
    """state <- fn(t, *state), `steps` times. The structured loop of the IR.

    Values that `fn` closes over become loop-invariant captures.
    """
    single = not isinstance(state, (tuple, list))
    init = [const(s) for s in ([state] if single else state)]
    if steps < 0:
        raise IRError("iterate: steps must be non-negative")
    if steps == 0:
        return init[0] if single else tuple(init)
    k = len(init)
    # Placeholders carry negative indices so they cannot collide with inputs
    # of an enclosing trace; nesting depth keeps inner and outer apart.
    _nesting.depth = depth = getattr(_nesting, "depth", 0) + 1
    base = -1000 * depth
    try:
        t = input_(base, i32, ())
        params = [input_(base - 1 - j, s.dtype, s.shape) for j, s in enumerate(init)]
        out = fn(t, *params)
    finally:
        _nesting.depth = depth - 1
    out = [out] if not isinstance(out, (tuple, list)) else list(out)
    if len(out) != k:
        raise IRError(f"iterate: the body returned {len(out)} values for {k} of state")
    out = [const(o, s.dtype) for o, s in zip(out, init)]
    for o, s in zip(out, init):
        if o.dtype != s.dtype or o.shape != s.shape:
            raise IRError(f"iterate: state {s.dtype}{s.shape} became {o.dtype}{o.shape}")
    own = {p.hash: j for j, p in enumerate([t, *params])}
    # What does not depend on the loop is lifted whole, so it runs once.
    memo: dict[str, Node] = {}
    lifted: dict[str, Node] = {}
    literal: dict[str, bool] = {}

    def resolve(n: Node) -> Node:
        if n.hash in memo:
            return memo[n.hash]
        if literal[n.hash]:
            return n
        lifted.setdefault(n.hash, n)
        return input_(1 + k + list(lifted).index(n.hash), n.dtype, n.shape)

    for n in topo(out):
        h = n.hash
        literal[h] = n.op == "const" or (n.op in VIEWS and all(literal[a.hash] for a in n.args))
        if h in own:
            memo[h] = input_(own[h], n.dtype, n.shape)
        elif any([a.hash in memo for a in n.args]):
            memo[h] = with_args(n, [resolve(a) for a in n.args])
    outs = [resolve(o) for o in out]
    caps = list(lifted.values())
    body = Graph(tuple([(i32, ())] + [(x.dtype, x.shape) for x in init + caps]), tuple(outs))
    loop = _mk("loop", (*init, *caps), init[0].dtype, init[0].shape, body=body, steps=int(steps), carry=k)
    res = [_mk("proj", (loop,), s.dtype, s.shape, index=j) for j, s in enumerate(init)]
    return res[0] if single else tuple(res)


_nesting = threading.local()


def with_args(n: Node, args: Sequence[Node]) -> Node:
    if all(map(operator.is_, args, n.args)):
        return n
    return Node(n.op, tuple(args), n.dtype, n.shape, n.attrs, n.data, n.body)


# ---------------------------------------------------------------- graphs


def topo(outs: Iterable[Node]) -> list[Node]:
    """Every node once (by content), arguments first; iterative, so depth is free."""
    seen: set[str] = set()
    order: list[Node] = []
    stack: list[Node | None] = [*outs][::-1]
    while stack:
        n = stack.pop()
        if n is None:  # the arguments of the one below are all there
            order.append(stack.pop())
        elif n.hash not in seen:
            seen.add(n.hash)
            stack += n, None
            stack += n.args[::-1]
    return order


@dataclass(frozen=True, eq=False)
class Graph:
    inputs: tuple[tuple[DType, tuple[int, ...]], ...]
    outputs: tuple[Node, ...]

    @cached_property
    def nodes(self) -> list[Node]:
        return topo(self.outputs)

    @cached_property
    def hash(self) -> str:
        sig = repr([(d.name, s) for d, s in self.inputs]) + "".join(o.hash for o in self.outputs)
        return hashlib.sha256(sig.encode()).hexdigest()

    @cached_property
    def dtypes(self) -> set[DType]:
        out = {d for d, _ in self.inputs} | {n.dtype for n in self.nodes}
        for n in self.nodes:
            if n.body:
                out |= n.body.dtypes - {i32}
        return out

    @cached_property
    def shape_signature(self) -> str:
        return ";".join(f"{d.name}{list(s)}" for d, s in self.inputs)

    @cached_property
    def precision(self) -> str:
        return "+".join(sorted({d.name for d in self.dtypes if d not in (i32, u1)}) or sorted(d.name for d in self.dtypes))

    @cached_property
    def ops(self) -> int:
        """Scalar operations: the compute estimate the router and partitioner use."""
        total = 0
        for n in self.nodes:
            total += node_ops(n)
        return total

    @cached_property
    def bytes(self) -> int:
        """Memory if nothing were freed: an upper bound on footprint."""
        return sum(n.size * n.dtype.storage.itemsize for n in self.nodes if n.op not in VIEWS)

    @property
    def degree(self) -> int | None:
        """Total polynomial degree in the inputs over GF(p); None if not a polynomial."""
        return _degree(self, [1] * len(self.inputs))

    def cost(self) -> dict:
        return {**self._cost}

    @cached_property
    def _cost(self) -> dict:
        moved = sum(math.prod(s) * d.storage.itemsize for d, s in self.inputs)
        moved += sum(o.size * o.dtype.storage.itemsize for o in self.outputs)
        return {
            "ops": self.ops,
            "bytes": self.bytes,
            "transfer_bytes": moved,
            "ops_per_byte": self.ops / max(moved, 1),
            "precision": self.precision,
            "strict_f64": f64 in self.dtypes,
            "exact": all(d.exact for d in self.dtypes),
        }

    # -- serialization: JSON only, so a peer can load it without trusting code

    def to_json(self) -> str:
        return json.dumps(_graph_obj(self))

    @staticmethod
    def from_json(text: str, expect_hash: str | None = None) -> "Graph":
        try:
            g = _graph_from(json.loads(text))
        except IRError:
            raise
        except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError, RecursionError) as e:
            raise IRError(f"not a graph: {type(e).__name__}: {e}"[:300]) from None
        if expect_hash and g.hash != expect_hash:
            raise IRError("the graph received is not the graph sent: hashes differ")
        return g


def node_ops(n: Node) -> int:
    if n.op == "contract":
        return 2 * n.size * n.args[0].shape[1]
    if n.op in ("reduce", "argmin", "argmax"):
        return n.args[0].size
    if n.op == "loop":
        return n.attr("steps") * n.body.ops
    return n.size if n.op in ELEMENTWISE or n.op == "take" else 0


def _degree(g: Graph, din: list[int | None]) -> int | None:
    deg: dict[str, object] = {}
    top = lambda xs: None if any(x is None for x in xs) else max(xs, default=0)  # noqa: E731
    for n in g.nodes:
        a = [deg[x.hash] for x in n.args]
        if n.op == "input":
            r = din[n.attr("index")]
        elif n.op == "const":
            r = 0
        elif n.op == "loop":
            k = n.attr("carry")
            state, caps = a[:k], a[k:]
            for _ in range(n.attr("steps")):
                state = [_degree(Graph(n.body.inputs, (o,)), [0, *state, *caps]) for o in n.body.outputs]
                if any(s is not None and s > 2**40 for s in state):
                    return None
            r = state
        elif n.op == "proj":
            r = a[0][n.attr("index")]
        elif n.dtype.kind != "gf":
            r = None if top(a) != 0 else 0
        elif n.op == "mul":
            r = None if None in a else sum(a)
        elif n.op == "contract":
            r = None if None in a else sum(a)
        elif n.op == "reduce" and n.attr("reducer") == "mul":
            r = None if a[0] is None else a[0] * (n.args[0].size // n.size)
        elif n.op in ("add", "sub", "neg") or n.op in VIEWS or n.op == "reduce":
            r = top(a)
        else:
            r = 0 if top(a) == 0 else None
        deg[n.hash] = r
    outs = [deg[o.hash] for o in g.outputs]
    return top(outs)


def _graph_obj(g: Graph) -> dict:
    index = {n.hash: i for i, n in enumerate(g.nodes)}
    nodes = []
    for n in g.nodes:
        o = {"op": n.op, "args": [index[a.hash] for a in n.args], "dtype": n.dtype.name, "shape": n.shape, "attrs": dict(n.attrs)}
        if n.data is not None:
            o["data"] = base64.b64encode(n.data.tobytes()).decode()
        if n.body is not None:
            o["body"] = _graph_obj(n.body)
        nodes.append(o)
    return {"inputs": [[d.name, s] for d, s in g.inputs], "nodes": nodes, "outputs": [index[o.hash] for o in g.outputs]}


_ATTRS = {"input": {"index"}, "shl": {"n"}, "shr": {"n"}, "transpose": {"perm"}, "roll": {"shift", "axis"}, "slice": {"starts", "steps"}, "concat": {"axis"},
          "take": {"axis"}, "reduce": {"reducer", "axes"}, "argmin": {"axis"}, "argmax": {"axis"}, "contract": {"semiring"}, "loop": {"steps", "carry"},
          "proj": {"index"}}
_ARITY = {**dict.fromkeys(UNARY | VIEWS - {"concat"} | {"reduce", "argmin", "argmax", "proj"}, 1), **dict.fromkeys(BINARY | {"take", "contract"}, 2),
          "select": 3, "input": 0, "const": 0}


def _well_typed(n: Node, inputs) -> bool:
    """Whether the carrier and shape a node claims are what its operation gives.

    Kernels index memory by these, so a graph from outside is held to them.
    """
    op, d, a, at = n.op, n.dtype, n.args, dict(n.attrs)
    whole = lambda v, lo, hi: type(v) is int and lo <= v < hi  # noqa: E731
    row = lambda v, k: isinstance(v, tuple) and len(v) == k and all(type(x) is int for x in v)  # noqa: E731
    if set(at) != _ATTRS.get(op, set()) or len(a) != _ARITY.get(op, len(a)) or not all(whole(s, 1, 2**63) for s in n.shape):
        return False
    if (n.data is not None) != (op == "const") or (n.body is not None) != (op == "loop"):
        return False
    is_ = lambda dtype, shape: d == dtype and n.shape == tuple(shape)  # noqa: E731
    x = a[0] if a else None
    if op == "input":
        return whole(at["index"], 0, len(inputs)) and is_(*inputs[at["index"]])
    if op == "const":
        return d.holds(n.data)
    if op == "cast":
        kinds = {x.dtype.kind, d.kind}
        return n.shape == x.shape and x.dtype != d and kinds != {"fixed", "gf"} and not (d.kind == "gf" and x.dtype.kind not in ("int", "uint", "bool"))
    if op == "select":
        return x.dtype == u1 and x.shape == n.shape and all(is_(y.dtype, y.shape) for y in a[1:])
    if op in ELEMENTWISE:
        if op not in _OPS_BY_KIND[x.dtype.kind] or any(y.dtype != x.dtype or y.shape != n.shape for y in a):
            return False
        return d == (u1 if op in ("eq", "lt") else x.dtype) and (op not in ("shl", "shr") or whole(at["n"], 0, d.bits))
    if op == "broadcast":
        return d == x.dtype and np.broadcast_shapes(x.shape, n.shape) == n.shape
    if op == "reshape":
        return d == x.dtype and n.size == x.size
    if op == "transpose":
        p = at["perm"]
        return row(p, x.ndim) and sorted(p) == list(range(x.ndim)) and is_(x.dtype, [x.shape[i] for i in p])
    if op == "slice":
        lo, st = at["starts"], at["steps"]
        return (row(lo, x.ndim) and row(st, x.ndim) and d == x.dtype and n.ndim == x.ndim
                and all(s >= 0 and t >= 1 and s + t * (k - 1) < m for s, t, k, m in zip(lo, st, n.shape, x.shape)))
    if op == "loop":
        k = at["carry"]
        if not (whole(k, 1, len(a) + 1) and whole(at["steps"], 1, 2**31)):
            return False
        state = [(y.dtype, y.shape) for y in a[:k]]
        want = [(i32, ()), *[(y.dtype, y.shape) for y in a]]
        return list(n.body.inputs) == want and [(o.dtype, o.shape) for o in n.body.outputs] == state and is_(*state[0])
    if op == "proj":
        return x.op == "loop" and whole(at["index"], 0, x.attr("carry")) and is_(x.args[at["index"]].dtype, x.args[at["index"]].shape)
    if op == "contract":
        y = a[1]
        return (at["semiring"] in SEMIRINGS and {*SEMIRINGS[at["semiring"]]} <= _OPS_BY_KIND[d.kind] and x.dtype == y.dtype and x.ndim == y.ndim == 2
                and x.shape[1] == y.shape[0] and is_(x.dtype, (x.shape[0], y.shape[1])))
    if op == "reduce":
        ax = at["axes"]
        return (at["reducer"] in REDUCERS & _OPS_BY_KIND[d.kind] and isinstance(ax, tuple) and len(ax) > 0 and all(whole(i, 0, x.ndim) for i in ax)
                and list(ax) == sorted(set(ax)) and is_(x.dtype, [s for i, s in enumerate(x.shape) if i not in ax]))
    ax = at["axis"]  # what is left acts along one axis
    if not a or not whole(ax, 0, x.ndim):
        return False
    before, after = x.shape[:ax], x.shape[ax + 1:]
    if op == "roll":
        return whole(at["shift"], 0, x.shape[ax]) and is_(x.dtype, x.shape)
    if op == "concat":
        same = all(y.dtype == x.dtype and y.ndim == x.ndim and y.shape[:ax] == before and y.shape[ax + 1:] == after for y in a)
        return same and is_(x.dtype, (*before, sum(y.shape[ax] for y in a), *after))
    if op == "take":
        return a[1].dtype == i32 and is_(x.dtype, (*before, *a[1].shape, *after))
    return "lt" in _OPS_BY_KIND[x.dtype.kind] and is_(i32, (*before, *after))  # argmin, argmax


def _graph_from(obj: dict) -> Graph:
    nodes: list[Node] = []
    tup = lambda v: tuple(v) if isinstance(v, list) else v  # noqa: E731
    known = ELEMENTWISE | VIEWS | {"input", "const", "take", "reduce", "argmin", "argmax", "contract", "loop", "proj"}
    inputs = tuple((dtype_of(d), tuple(s)) for d, s in obj["inputs"])
    if not all(type(k) is int and k > 0 for _, s in inputs for k in s):
        raise IRError("a graph input has an impossible shape")

    def node(i) -> Node:
        if type(i) is not int or not 0 <= i < len(nodes):
            raise IRError(f"the graph refers to a node it has not defined: {i!r}")
        return nodes[i]

    for k, o in enumerate(obj["nodes"]):
        if o["op"] not in known:
            raise IRError(f"unknown op {o['op']!r}")
        d, shape = dtype_of(o["dtype"]), tuple(o["shape"])
        if not all(type(s) is int and s > 0 for s in shape):
            raise IRError(f"node {k}, {o['op']}: impossible shape")
        data = np.frombuffer(base64.b64decode(o["data"]), d.storage).reshape(shape) if "data" in o else None
        n = Node(o["op"], tuple(node(i) for i in o["args"]), d, shape, tuple(sorted((key, tup(v)) for key, v in o["attrs"].items())), data,
                 _graph_from(o["body"]) if "body" in o else None)
        if not _well_typed(n, inputs):
            raise IRError(f"node {k}, {n.op}: does not give {d}{list(shape)} from its arguments")
        nodes.append(n)
    if not obj["outputs"]:
        raise IRError("the graph has no outputs")
    return Graph(inputs, tuple(node(i) for i in obj["outputs"]))


def trace(fn: Callable, sig: Sequence[tuple[DType, tuple[int, ...]]]) -> tuple[Graph, bool]:
    """Call `fn` on symbolic inputs. Returns the graph and whether fn gave one value."""
    out = fn(*[input_(i, d, s) for i, (d, s) in enumerate(sig)])
    single = not isinstance(out, (tuple, list))
    outs = tuple(const(o) for o in ([out] if single else out))
    if not outs:
        raise IRError("the function returned nothing")
    return Graph(tuple((d, tuple(s)) for d, s in sig), outs), single


# ---------------------------------------------------------------- whole-graph rewrites


def promote(g: Graph) -> Graph:
    """The same program with every float carried as f64: a more precise referee."""
    up = lambda d: f64 if d.kind == "float" else d  # noqa: E731
    memo: dict[str, Node] = {}
    for n in g.nodes:
        data = n.data.astype(up(n.dtype).storage) if n.data is not None else None
        body = promote(n.body) if n.body else None
        memo[n.hash] = Node(n.op, tuple(memo[a.hash] for a in n.args), up(n.dtype), n.shape, n.attrs, data, body)
    return Graph(tuple((up(d), s) for d, s in g.inputs), tuple(memo[o.hash] for o in g.outputs))


def unroll(g: Graph, limit: int = 4000) -> Graph:
    """Loops written out, for targets that have none."""
    count = [0]

    def inline(h: Graph, args: Sequence[Node]) -> list[Node]:
        memo: dict[str, object] = {}
        for n in h.nodes:
            a = [memo[x.hash] for x in n.args]
            count[0] += 1
            if count[0] > limit:
                raise IRError(f"unrolling this loop makes more than {limit} operations")
            if n.op == "input":
                r = args[n.attr("index")]
            elif n.op == "loop":
                k = n.attr("carry")
                r = a[:k]
                for t in range(n.attr("steps")):
                    r = inline(n.body, [const(t, i32), *r, *a[k:]])
            elif n.op == "proj":
                r = a[0][n.attr("index")]
            else:
                r = with_args(n, a)
            memo[n.hash] = r
        return [memo[o.hash] for o in h.outputs]

    if not any(n.op == "loop" for n in g.nodes):
        return g
    return Graph(g.inputs, tuple(inline(g, [input_(i, d, s) for i, (d, s) in enumerate(g.inputs)])))


# ---------------------------------------------------------------- partitioning


@dataclass(frozen=True)
class Stage:
    """One piece of a pipeline. `takes`/`gives` name values on the wire."""

    graph: Graph
    takes: tuple[str, ...]
    gives: tuple[str, ...]


def partition(g: Graph, weights: Sequence[float]) -> list[Stage]:
    """Cut a graph into at most len(weights) consecutive stages.

    Work is split in proportion to `weights`. Stage k's `gives` hold every
    value a later stage needs, so a boundary is also a complete checkpoint.
    Wire names are `in<i>` for graph inputs and content hashes otherwise.
    """
    order = [n for n in g.nodes if n.op not in ("input", "const")]
    total = sum(node_ops(n) for n in order) or 1
    share, acc, bounds = sum(weights), 0.0, []
    for w in weights:
        acc += w / share
        bounds.append(acc * total)
    groups: list[list[Node]] = [[] for _ in weights]
    done, k = 0, 0
    for n in order:
        c = node_ops(n)
        while k < len(weights) - 1 and done + c / 2 > bounds[k]:
            k += 1
        if n.op == "proj":  # a loop and its results stay together
            k = next(i for i, grp in enumerate(groups) if any(m.hash == n.args[0].hash for m in grp))
        groups[k].append(n)
        done += c
        k = max(i for i, grp in enumerate(groups) if grp)
    groups = [grp for grp in groups if grp]
    if not groups:
        groups = [[]]
    wire = lambda n: f"in{n.attr('index')}" if n.op == "input" else n.hash[:24]  # noqa: E731
    needed: list[dict[str, Node]] = [{} for _ in range(len(groups) + 1)]
    needed[-1] = {wire(o): o for o in g.outputs if o.op != "const"}
    for i in reversed(range(len(groups))):
        made = {n.hash for n in groups[i]}
        need = {w: n for w, n in needed[i + 1].items() if n.hash not in made}
        for n in groups[i]:
            for a in n.args:
                if a.op != "const" and a.hash not in made:
                    need[wire(a)] = a
        needed[i] = need
    stages = []
    for i, grp in enumerate(groups):
        takes = dict(sorted(needed[i].items()))
        gives = dict(sorted(needed[i + 1].items()))
        memo: dict[str, Node] = {n.hash: input_(j, n.dtype, n.shape) for j, n in enumerate(takes.values())}
        for n in topo([*takes.values(), *gives.values()]):
            if n.hash not in memo and all(a.hash in memo for a in n.args):
                memo[n.hash] = with_args(n, [memo[a.hash] for a in n.args])
        sg = Graph(tuple((n.dtype, n.shape) for n in takes.values()), tuple(memo[n.hash] for n in gives.values()))
        stages.append(Stage(sg, tuple(takes), tuple(gives)))
    return stages


def wire_name(o: Node) -> str | None:
    """The wire that carries output `o`, or None when it is a constant."""
    if o.op == "const":
        return None
    return f"in{o.attr('index')}" if o.op == "input" else o.hash[:24]


# ---------------------------------------------------------------- data-parallel & map-reduce sharding


class _Coupled(Exception):
    """Axis propagation hit an operation that couples elements across slices."""


@dataclass(frozen=True)
class ShardBinding:
    """One input of a specialized shard graph: a slice or full view of a host array."""

    kind: str  # "input" | "const"
    index: int
    axis: int | None
    dtype: DType
    full_shape: tuple[int, ...]
    data: np.ndarray | None = field(default=None, repr=False)

    def shape_for(self, m: int) -> tuple[int, ...]:
        if self.axis is None:
            return self.full_shape
        return (*self.full_shape[:self.axis], m, *self.full_shape[self.axis + 1:])

    def slice_array(self, host_inputs: Sequence[np.ndarray], start: int, stop: int) -> np.ndarray:
        arr = host_inputs[self.index] if self.kind == "input" else self.data
        if self.axis is None:
            return arr
        idx = (slice(None),) * self.axis + (slice(start, stop),)
        return np.ascontiguousarray(arr[idx])


@dataclass(frozen=True)
class OutputPlan:
    """How one output of the full graph is reassembled from shard outputs."""

    kind: str  # "slice" | "reduce" | "arg" | "const" | "invariant"
    dtype: DType
    shape: tuple[int, ...]
    shard_slot: int = -1
    axis: int = 0
    reducer: str = ""
    val_dtype: DType | None = None
    inv_slot: int = -1
    data: np.ndarray | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ShardSpec:
    """Horizontal decomposition of `graph` along an independent axis of length `extent`."""

    graph: Graph
    extent: int
    bindings: tuple[ShardBinding, ...]
    outputs: tuple[OutputPlan, ...]
    invariant_graph: Graph | None
    invariant_inputs: tuple[int, ...]
    _build: Callable[[int], Graph] = field(repr=False)

    def graph_for(self, width: int) -> Graph:
        if not 1 <= width <= self.extent:
            raise IRError(f"shard width {width} is outside 1..{self.extent}")
        return self._build(int(width))

    @property
    def replicated_bytes(self) -> int:
        return sum(math.prod(b.full_shape) * b.dtype.storage.itemsize for b in self.bindings if b.axis is None)

    @property
    def primary_axis(self) -> int:
        axes = [b.axis for b in self.bindings if b.kind == "input" and b.axis is not None]
        return min(axes, default=0)


class _ShardBuilder:
    def __init__(self, extent: int):
        self.N = extent
        self.bindings: list[ShardBinding] = []
        self.bind_index: dict[tuple, int] = {}
        self.memo: dict[tuple[str, int | None], object] = {}

    def _bind(self, kind: str, index: int, axis: int | None, dtype: DType, shape: tuple[int, ...],
              data: np.ndarray | None = None, key: tuple | None = None) -> int:
        k = key or (kind, index, axis)
        if k not in self.bind_index:
            self.bind_index[k] = len(self.bindings)
            self.bindings.append(ShardBinding(kind, index, axis, dtype, tuple(shape), data))
        return self.bind_index[k]

    def trace(self, n: Node, d: int | None) -> Callable:
        key = (n.hash, d)
        if key in self.memo:
            hit = self.memo[key]
            if isinstance(hit, _Coupled):
                raise hit
            return hit  # type: ignore[return-value]
        try:
            raw = self._build_node(n, d)
        except _Coupled as e:
            self.memo[key] = e
            raise

        def emit(m: int, ins: Sequence[Node], cache: dict) -> Node:
            if key not in cache:
                cache[key] = raw(m, ins, cache)
            return cache[key]

        self.memo[key] = emit
        return emit

    def _build_node(self, n: Node, d: int | None) -> Callable:
        if d is None:
            if n.op == "const":
                return lambda m, ins, c: n
            if n.op == "input":
                slot = self._bind("input", n.attr("index"), None, n.dtype, n.shape)
                return lambda m, ins, c: ins[slot]
            if n.op == "proj":
                lf = self.trace(n.args[0], None)
                idx = n.attr("index")
                return lambda m, ins, c: _mk("proj", (lf(m, ins, c),), n.dtype, n.shape, index=idx)
            afns = [self.trace(a, None) for a in n.args]
            return lambda m, ins, c: Node(n.op, tuple(f(m, ins, c) for f in afns), n.dtype, n.shape, n.attrs, n.data, n.body)

        if not (0 <= d < n.ndim and n.shape[d] == self.N):
            raise _Coupled(f"{n.op} does not carry extent {self.N} on axis {d}")
        shape_m = lambda m, sh=n.shape, ax=d: (*sh[:ax], m, *sh[ax + 1:])  # noqa: E731

        if n.op == "input":
            slot = self._bind("input", n.attr("index"), d, n.dtype, n.shape)
            return lambda m, ins, c: ins[slot]
        if n.op == "const":
            slot = self._bind("const", -1, d, n.dtype, n.shape, n.data, key=("const", n.hash, d))
            return lambda m, ins, c: ins[slot]
        if n.op in ELEMENTWISE:
            afns = [self.trace(a, d) for a in n.args]
            return lambda m, ins, c: Node(n.op, tuple(f(m, ins, c) for f in afns), n.dtype, shape_m(m), n.attrs)
        if n.op == "broadcast":
            x = n.args[0]
            pad = n.ndim - x.ndim
            xf = self.trace(x, None if (d < pad or x.shape[d - pad] == 1) else (d - pad))

            def emit_bcast(m: int, ins: Sequence[Node], c: dict) -> Node:
                xv, sm = xf(m, ins, c), shape_m(m)
                return xv if xv.shape == sm else Node("broadcast", (xv,), n.dtype, sm, ())

            return emit_bcast
        if n.op == "transpose":
            perm = n.attr("perm")
            xf = self.trace(n.args[0], perm[d])
            return lambda m, ins, c: Node("transpose", (xf(m, ins, c),), n.dtype, shape_m(m), n.attrs)
        if n.op == "reshape":
            x = n.args[0]
            before = math.prod(n.shape[:d])
            src_d = next((i for i in range(x.ndim) if x.shape[i] == self.N and math.prod(x.shape[:i]) == before), None)
            if src_d is None:
                raise _Coupled(f"reshape from {list(x.shape)} to {list(n.shape)} mixes the sharded axis")
            xf = self.trace(x, src_d)

            def emit_reshape(m: int, ins: Sequence[Node], c: dict) -> Node:
                xv, sm = xf(m, ins, c), shape_m(m)
                return xv if xv.shape == sm else Node("reshape", (xv,), n.dtype, sm, ())

            return emit_reshape
        if n.op == "roll":
            if n.attr("axis") == d:
                raise _Coupled(f"roll couples elements along axis {d}")
            xf = self.trace(n.args[0], d)
            return lambda m, ins, c: Node("roll", (xf(m, ins, c),), n.dtype, shape_m(m), n.attrs)
        if n.op == "slice":
            starts, steps = n.attr("starts"), n.attr("steps")
            x = n.args[0]
            if not (starts[d] == 0 and steps[d] == 1 and n.shape[d] == x.shape[d] == self.N):
                raise _Coupled(f"slice cuts across axis {d}")
            xf = self.trace(x, d)
            return lambda m, ins, c: Node("slice", (xf(m, ins, c),), n.dtype, shape_m(m), n.attrs)
        if n.op == "concat":
            if n.attr("axis") == d:
                raise _Coupled(f"concat joins along axis {d}")
            afns = [self.trace(a, d) for a in n.args]
            return lambda m, ins, c: Node("concat", tuple(f(m, ins, c) for f in afns), n.dtype, shape_m(m), n.attrs)
        if n.op == "take":
            table, idx = n.args
            ax = n.attr("axis")
            if d < ax:
                tf, jf = self.trace(table, d), self.trace(idx, None)
            elif d < ax + idx.ndim:
                tf, jf = self.trace(table, None), self.trace(idx, d - ax)
            else:
                tf, jf = self.trace(table, d - idx.ndim + 1), self.trace(idx, None)
            return lambda m, ins, c: Node("take", (tf(m, ins, c), jf(m, ins, c)), n.dtype, shape_m(m), n.attrs)
        if n.op == "contract":
            A, B = n.args
            af, bf = (self.trace(A, 0), self.trace(B, None)) if d == 0 else (self.trace(A, None), self.trace(B, 1))
            return lambda m, ins, c: Node("contract", (af(m, ins, c), bf(m, ins, c)), n.dtype, shape_m(m), n.attrs)
        if n.op == "reduce":
            x, axes = n.args[0], n.attr("axes")
            kept = [i for i in range(x.ndim) if i not in axes]
            xf = self.trace(x, kept[d])
            return lambda m, ins, c: Node("reduce", (xf(m, ins, c),), n.dtype, shape_m(m), n.attrs)
        if n.op in ("argmin", "argmax"):
            x, ax = n.args[0], n.attr("axis")
            xf = self.trace(x, d if d < ax else d + 1)
            return lambda m, ins, c: Node(n.op, (xf(m, ins, c),), n.dtype, shape_m(m), n.attrs)
        if n.op == "proj":
            return self._trace_proj(n, d)
        raise _Coupled(f"{n.op} cannot be sharded along axis {d}")

    def _trace_proj(self, n: Node, d: int) -> Callable:
        loop, j = n.args[0], n.attr("index")
        k, body = loop.attr("carry"), loop.body
        assert body is not None
        carry_axes: list[int | None] = [None] * k
        carry_axes[j] = d
        while True:
            inner = _ShardBuilder(self.N)
            inner._bind("input", 0, None, i32, ())
            for r in range(k):
                ca = carry_axes[r]
                if ca is not None and (loop.args[r].ndim <= ca or loop.args[r].shape[ca] != self.N):
                    raise _Coupled("loop carry shape does not align on the sharded axis")
                inner._bind("input", 1 + r, ca, loop.args[r].dtype, loop.args[r].shape)
            for r in range(k):
                if carry_axes[r] is not None:
                    inner.trace(body.outputs[r], carry_axes[r])
            changed = False
            for b in inner.bindings[1 + k:]:
                if b.kind == "input" and 1 <= b.index <= k:
                    c_idx = b.index - 1
                    if carry_axes[c_idx] is None and b.axis is not None:
                        carry_axes[c_idx] = b.axis
                        changed = True
                        break
                    if b.axis != carry_axes[c_idx]:
                        raise _Coupled("loop couples carry state across shards")
            if not changed:
                body_fns = [inner.trace(body.outputs[r], carry_axes[r]) for r in range(k)]
                for b in inner.bindings[1 + k:]:
                    if b.kind == "input" and 1 <= b.index <= k and b.axis != carry_axes[b.index - 1]:
                        raise _Coupled("loop couples carry state across shards")
                break

        init_fns = [self.trace(loop.args[r], carry_axes[r]) for r in range(k)]
        cap_fns: list[Callable] = []
        for b in inner.bindings[1 + k:]:
            if b.kind == "input":
                cap_idx = b.index - 1 - k
                cap_fns.append(self.trace(loop.args[k + cap_idx], b.axis))
            else:
                slot = self._bind("const", -1, b.axis, b.dtype, b.full_shape, b.data,
                                  key=("const-loop", loop.hash, len(cap_fns), b.axis))
                cap_fns.append(lambda m, ins, c, s=slot: ins[s])

        loop_key = ("loop-inst", loop.hash, tuple(carry_axes))

        def emit_proj(m: int, ins: Sequence[Node], c: dict) -> Node:
            if loop_key not in c:
                new_init = [f(m, ins, c) for f in init_fns]
                new_caps = [f(m, ins, c) for f in cap_fns]
                inner_ins = [
                    input_(0, i32, ()),
                    *[input_(1 + r, y.dtype, y.shape) for r, y in enumerate(new_init)],
                    *[input_(1 + k + u, y.dtype, y.shape) for u, y in enumerate(new_caps)],
                ]
                ic: dict = {}
                new_outs = tuple(bf(m, inner_ins, ic) for bf in body_fns)
                new_sig = tuple([(i32, ())] + [(y.dtype, y.shape) for y in new_init + new_caps])
                new_body = Graph(new_sig, new_outs)
                c[loop_key] = Node("loop", tuple([*new_init, *new_caps]), new_init[0].dtype, new_init[0].shape, loop.attrs, None, new_body)
            nl = c[loop_key]
            return _mk("proj", (nl,), nl.args[j].dtype, nl.args[j].shape, index=j)

        return emit_proj


def _output_options(o: Node, N: int) -> list[tuple]:
    """Candidate reassembly modes for one graph output `o` at shard extent `N`."""
    if o.op == "const":
        return [("const",)]
    opts: list[tuple] = []
    for d in range(o.ndim):
        if o.shape[d] == N:
            opts.append(("slice", d))
    inner = o.args[0] if (o.op == "reshape" and o.args[0].op == "reduce" and o.args[0].size == o.size) else (o if o.op == "reduce" else None)
    if inner is not None:
        op = inner.attr("reducer")
        x, axes = inner.args[0], inner.attr("axes")
        if not (inner.dtype.kind == "fixed" and op == "mul"):
            for red_d in axes:
                if x.shape[red_d] == N:
                    opts.append(("reduce", red_d, op, o.op == "reshape"))
    if o.op in ("argmin", "argmax"):
        x, red_d = o.args[0], o.attr("axis")
        if x.shape[red_d] == N:
            opts.append(("arg", red_d, o.op))
    opts.append(("invariant",))
    return opts


def _try_build_spec(g: Graph, N: int, choices: Sequence[tuple], req: tuple[int, int] | None = None) -> ShardSpec | None:
    if not any(ch[0] in ("slice", "reduce", "arg") for ch in choices):
        return None
    b = _ShardBuilder(N)
    shard_emitters: list[Callable] = []
    plans: list[OutputPlan] = []
    inv_nodes: list[Node] = []
    try:
        for o, ch in zip(g.outputs, choices):
            kind = ch[0]
            if kind == "const":
                plans.append(OutputPlan("const", o.dtype, o.shape, data=o.data))
            elif kind == "invariant":
                plans.append(OutputPlan("invariant", o.dtype, o.shape, inv_slot=len(inv_nodes)))
                inv_nodes.append(o)
            elif kind == "slice":
                _, d = ch
                ef = b.trace(o, d)
                slot = len(shard_emitters)
                shard_emitters.append(ef)
                plans.append(OutputPlan("slice", o.dtype, o.shape, shard_slot=slot, axis=d))
            elif kind == "reduce":
                _, red_d, op, reshaped = ch
                inner = o.args[0] if reshaped else o
                xf = b.trace(inner.args[0], red_d)
                axes = inner.attr("axes")

                def emit_red(m: int, ins: Sequence[Node], c: dict, _xf=xf, _in=inner, _o=o, _op=op, _ax=axes, _rs=reshaped) -> Node:
                    red = _mk("reduce", (_xf(m, ins, c),), _in.dtype, _in.shape, reducer=_op, axes=_ax)
                    return _mk("reshape", (red,), _o.dtype, _o.shape) if _rs and red.shape != _o.shape else red

                slot = len(shard_emitters)
                shard_emitters.append(emit_red)
                plans.append(OutputPlan("reduce", o.dtype, o.shape, shard_slot=slot, reducer=op))
            elif kind == "arg":
                _, red_d, arg_op = ch
                x = o.args[0]
                xf = b.trace(x, red_d)
                val_red = "min" if arg_op == "argmin" else "max"
                slot = len(shard_emitters)
                shard_emitters.append(lambda m, ins, c, _xf=xf, _o=o, _ao=arg_op, _rd=red_d: _mk(_ao, (_xf(m, ins, c),), i32, _o.shape, axis=_rd))
                shard_emitters.append(lambda m, ins, c, _xf=xf, _x=x, _o=o, _vr=val_red, _rd=red_d: _mk("reduce", (_xf(m, ins, c),), _x.dtype, _o.shape, reducer=_vr, axes=(_rd,)))
                plans.append(OutputPlan("arg", o.dtype, o.shape, shard_slot=slot, reducer=arg_op, val_dtype=x.dtype))
    except _Coupled:
        return None

    if not any(bd.axis is not None for bd in b.bindings):
        return None
    if req is not None and ("input", req[0], req[1]) not in b.bind_index:
        return None

    bindings = tuple(b.bindings)
    inv_graph: Graph | None = None
    inv_inputs: tuple[int, ...] = ()
    if inv_nodes:
        inv_inputs = tuple(sorted({n.attr("index") for n in topo(inv_nodes) if n.op == "input"}))
        imemo: dict[str, Node] = {}
        for n in topo(inv_nodes):
            if n.op == "input":
                pos = inv_inputs.index(n.attr("index"))
                imemo[n.hash] = input_(pos, n.dtype, n.shape)
            else:
                imemo[n.hash] = with_args(n, [imemo[a.hash] for a in n.args])
        inv_graph = Graph(tuple(g.inputs[i] for i in inv_inputs), tuple(imemo[o.hash] for o in inv_nodes))

    @functools.lru_cache(maxsize=64)
    def build_for(width: int) -> Graph:
        ins = [input_(i, bd.dtype, bd.shape_for(width)) for i, bd in enumerate(bindings)]
        cache: dict = {}
        outs = tuple(ef(width, ins, cache) for ef in shard_emitters)
        return Graph(tuple((bd.dtype, bd.shape_for(width)) for bd in bindings), outs)

    return ShardSpec(g, N, bindings, tuple(plans), inv_graph, inv_inputs, build_for)


def _explain_coupling(g: Graph, in_idx: int, req_ax: int) -> str:
    """Walk forward from `(in_idx, req_ax)` and name the first construct that couples it."""
    ax: dict[str, int] = {}
    reduced: dict[str, str] = {}
    out_hashes = {o.hash for o in g.outputs}
    for n in g.nodes:
        if n.op == "input" and n.attr("index") == in_idx:
            ax[n.hash] = req_ax
            continue
        for a in n.args:
            if a.hash in reduced:
                if n.op == "reshape" and n.hash in out_hashes and a.op == "reduce" and n.size == a.size:
                    continue
                return f"{reduced[a.hash]} over axis {req_ax} is followed by {n.op}"
        carried = [(i, a, ax[a.hash]) for i, a in enumerate(n.args) if a.hash in ax]
        if not carried:
            continue
        _, a0, d0 = carried[0]
        if n.op in ELEMENTWISE:
            if len({d for _, _, d in carried}) > 1:
                return f"{n.op} combines different sharded axes"
            ax[n.hash] = d0
        elif n.op == "broadcast":
            ax[n.hash] = (n.ndim - a0.ndim) + d0
        elif n.op == "transpose":
            ax[n.hash] = n.attr("perm").index(d0)
        elif n.op == "reshape":
            before = math.prod(a0.shape[:d0])
            dst = next((i for i in range(n.ndim) if n.shape[i] == a0.shape[d0] and math.prod(n.shape[:i]) == before), None)
            if dst is None:
                return f"reshape from {list(a0.shape)} to {list(n.shape)} mixes axis {d0}"
            ax[n.hash] = dst
        elif n.op == "roll":
            if n.attr("axis") == d0:
                return f"roll couples elements along axis {d0}"
            ax[n.hash] = d0
        elif n.op == "slice":
            starts, steps = n.attr("starts"), n.attr("steps")
            if not (starts[d0] == 0 and steps[d0] == 1 and n.shape[d0] == a0.shape[d0]):
                return f"slice cuts across axis {d0}"
            ax[n.hash] = d0
        elif n.op == "concat":
            if n.attr("axis") == d0:
                return f"concat joins along axis {d0}"
            ax[n.hash] = d0
        elif n.op == "take":
            table, idx = n.args
            tax = n.attr("axis")
            if table.hash in ax and ax[table.hash] == tax:
                return f"take indexes into the sharded table axis {tax}"
            if table.hash in ax and idx.hash in ax:
                return "take shards both table and indices"
            if table.hash in ax:
                td = ax[table.hash]
                ax[n.hash] = td if td < tax else td + idx.ndim - 1
            else:
                ax[n.hash] = tax + ax[idx.hash]
        elif n.op == "contract":
            A, B = n.args
            if (A.hash in ax and ax[A.hash] == 1) or (B.hash in ax and ax[B.hash] == 0):
                return "contract couples the inner contracted axis"
            if A.hash in ax and B.hash in ax:
                return "contract shards both operands"
            ax[n.hash] = 0 if A.hash in ax else 1
        elif n.op == "reduce":
            axes, op = n.attr("axes"), n.attr("reducer")
            if d0 in axes:
                if n.dtype.kind == "fixed" and op == "mul":
                    return "fixed-point multiplication reduce is not associative"
                reduced[n.hash] = f"reduce({op})"
            else:
                kept = [i for i in range(a0.ndim) if i not in axes]
                ax[n.hash] = kept.index(d0)
        elif n.op in ("argmin", "argmax"):
            if d0 == n.attr("axis"):
                reduced[n.hash] = n.op
            else:
                ax[n.hash] = d0 if d0 < n.attr("axis") else d0 - 1
        elif n.op == "loop":
            return "loop couples state across the sharded axis"
    return f"input {in_idx} axis {req_ax} does not reach any shardable output"


def _search_specs(g: Graph, N: int, req: tuple[int, int] | None = None) -> list[ShardSpec]:
    per_out = [_output_options(o, N) for o in g.outputs]
    found: list[ShardSpec] = []

    def dfs(j: int, acc: list[tuple]):
        if len(found) >= 16:
            return
        if j == len(per_out):
            if (sp := _try_build_spec(g, N, acc, req)) is not None:
                found.append(sp)
            return
        for opt in per_out[j]:
            acc.append(opt)
            dfs(j + 1, acc)
            acc.pop()

    dfs(0, [])
    return found


def analyze_shards(g: Graph, axis: int | None = None) -> ShardSpec | None:
    """Find a verified data-parallel or associative map-reduce decomposition of `g`.

    When `axis` is given, it names an axis of the first non-scalar input and raises
    `IRError` naming the coupling operation if that axis cannot be sharded.
    When `axis` is None, returns the widest independent decomposition, or None.
    """
    score = lambda sp: (sum(o.kind in ("slice", "reduce", "arg") for o in sp.outputs),  # noqa: E731
                        sp.extent, -sp.replicated_bytes, -sp.primary_axis)
    if axis is not None:
        first = next((i for i, (_, s) in enumerate(g.inputs) if len(s) > 0), None)
        if first is None:
            raise IRError(f"cannot shard axis {axis}: the graph has no tensor inputs")
        shape = g.inputs[first][1]
        if not -len(shape) <= axis < len(shape):
            raise IRError(f"cannot shard axis {axis}: outside a {len(shape)}-dimensional input")
        req_ax = axis % len(shape)
        N = shape[req_ax]
        if N < 2:
            raise IRError(f"cannot shard axis {req_ax}: length is {N}, need at least 2")
        specs = _search_specs(g, N, req=(first, req_ax))
        if not specs:
            raise IRError(f"cannot shard axis {req_ax}: {_explain_coupling(g, first, req_ax)}")
        return max(specs, key=score)

    extents = sorted({s for _, sh in g.inputs for s in sh if s >= 2}, reverse=True)
    best: ShardSpec | None = None
    for N in extents:
        if best is not None and N < best.extent and all(o.kind in ("slice", "reduce", "arg", "const") for o in best.outputs):
            break
        for sp in _search_specs(g, N):
            if best is None or score(sp) > score(best):
                best = sp
    return best


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("annotations", "np", "math", "json", "base64", "hashlib")]
