"""Jobs: a program and its inputs, never hardware. Submitted once, read back by id.

    jobs = Jobs()
    job = jobs.submit({"program": "(a @ b + a).sum(0)",
                       "inputs": {"a": {"dtype": "gf(101)", "shape": [64, 64], "random": 0},
                                  "b": {"dtype": "gf(101)", "shape": [64, 64], "random": 1}}})
    jobs.wait(job, 10)
    jobs.result(job)

A program is one line of arithmetic, or a Graph as JSON with its hash. Neither
is ever given to Python to run: the line is walked node by node against the
lists below, and anything not on them is refused.
"""
from __future__ import annotations

import ast
import base64
import binascii
import collections
import hashlib
import hmac
import json
import math
import operator
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import parse_qs, urlsplit

import numpy as np

from . import ir
from .ir import DType, Graph, IRError, Node, dtype_of
from .witness import scrub

MAX_BODY = 64 << 20  # one request; a server should refuse a longer Content-Length before reading it
MAX_WAIT_S = 30.0


class JobError(ValueError):
    """The job, or the request about it, cannot be served. `status` is the HTTP code."""

    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


@dataclass(frozen=True)
class Caps:
    """What one job may ask for. All are checked before anything is allocated."""

    source: int = 4000  # characters of a written program
    nodes: int = 2000  # syntax nodes of one
    depth: int = 60
    graph_nodes: int = 5000
    steps: int = 100_000  # loop steps in all, nested ones multiplied
    ops: int = 10**13  # scalar operations
    input_bytes: int = 1 << 30
    memory: int = 4 << 30  # every intermediate value and result together
    outputs: int = 16


# ---------------------------------------------------------------- written programs

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.MatMult: operator.matmul,
        ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor, ast.LShift: operator.lshift, ast.RShift: operator.rshift, ast.Pow: operator.pow}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
_ON_NUMBERS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


def _reducer(op):
    return lambda a, axis=None, keepdims=False: ir.reduce(op, a, axis, keepdims)


def _unary(op):
    return lambda a: ir.unary(op, a)


_METHODS: dict[str, Callable] = {
    "sum": _reducer("add"), "prod": _reducer("mul"), "min": _reducer("min"), "max": _reducer("max"),
    "argmin": lambda a, axis=-1: ir.arg_reduce("argmin", a, axis), "argmax": lambda a, axis=-1: ir.arg_reduce("argmax", a, axis),
    "reshape": lambda a, *shape: ir.reshape(a, shape[0] if len(shape) == 1 else shape),
    "transpose": lambda a, perm=None: ir.transpose(a, perm),
}
_FUNCTIONS: dict[str, Callable] = {
    **_METHODS,
    **{op: _unary(op) for op in (*sorted(ir.UNARY_REAL), "abs", "inv")},
    "minimum": lambda a, b: ir.binary("min", a, b), "maximum": lambda a, b: ir.binary("max", a, b),
    "all": _reducer("and"), "any": _reducer("or"), "parity": _reducer("xor"),
    "where": ir.where, "cast": lambda a, dtype: ir.cast(a, _dtype(dtype)), "broadcast": ir.broadcast, "roll": lambda a, shift, axis=-1: ir.roll(a, shift, axis),
    "concat": lambda xs, axis=0: ir.concat(xs, axis), "stack": lambda xs, axis=0: ir.stack(xs, axis), "take": lambda a, i, axis=0: ir.take(a, i, axis),
    "contract": lambda a, b, semiring="plus_times": ir.contract(a, b, semiring),
}
RESERVED = {*_FUNCTIONS, "iterate", "iota"}
_BAD = (IRError, TypeError, ValueError, AttributeError, KeyError, IndexError, OverflowError, ZeroDivisionError, RecursionError, MemoryError)


def _dtype(name) -> DType:
    if not isinstance(name, str) or len(name) > 32:
        raise JobError("dtype must be a carrier's name, such as f32, i64, u1, gf(101) or q(16,16)")
    try:
        return dtype_of(name)
    except (IRError, ValueError) as e:
        raise JobError(str(e) if isinstance(e, IRError) else f"unknown carrier {name!r}") from None


def _number(x) -> bool:
    return type(x) in (int, float, bool)


class _Walker:
    """Evaluates the few syntax nodes it knows, on traced values. Never `eval`."""

    def __init__(self, caps: Caps):
        self.caps, self.iota_left = caps, 1 << 20

    def run(self, source: str, env: dict[str, Node]) -> list[Node]:
        if len(source) > self.caps.source:
            raise JobError(f"the program is {len(source)} characters long; the most is {self.caps.source}")
        try:
            tree = ast.parse(source.strip(), mode="exec")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            raise JobError(f"the program is not an expression: {getattr(e, 'msg', None) or type(e).__name__}") from None
        if (n := sum(1 for _ in ast.walk(tree))) > self.caps.nodes:
            raise JobError(f"the program has {n} parts; the most is {self.caps.nodes}")
        if not tree.body or not isinstance(tree.body[-1], ast.Expr):
            raise JobError("the program must end with the expression to compute")
        env = dict(env)
        for s in tree.body[:-1]:
            if not (isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)):
                raise self._no(s, "only `name = expression` may come before the last expression")
            self._free(s.targets[0].id)
            env[s.targets[0].id] = self.ev(s.value, env, 0)
        out = self.ev(tree.body[-1].value, env, 0)
        outs = list(out) if isinstance(out, tuple) else [out]
        if not outs or not all(isinstance(o, Node) for o in outs):
            raise JobError("the program must give a computed value, or a tuple of them")
        return outs

    @staticmethod
    def _free(name: str) -> None:
        if name in RESERVED:
            raise JobError(f"{name!r} is a function here, so it cannot name a value")

    @staticmethod
    def _no(node, why: str = "") -> JobError:
        at = f" at column {node.col_offset + 1}" if hasattr(node, "col_offset") else ""
        return JobError(f"{type(node).__name__} is not allowed in a program{at}{': ' + why if why else ''}")

    def _small(self, x):
        """Arithmetic on plain numbers must not be a way to use up memory."""
        if isinstance(x, int) and abs(x) >= 1 << 64:
            raise JobError("a number in the program needs more than 64 bits")
        return x

    def ev(self, n, env, depth):
        if depth > self.caps.depth:
            raise JobError(f"the program is nested more than {self.caps.depth} deep")
        go = lambda x: self.ev(x, env, depth + 1)  # noqa: E731
        if isinstance(n, ast.Constant):
            if _number(n.value) or n.value is Ellipsis:
                return self._small(n.value)
            raise self._no(n, f"{type(n.value).__name__} values have no place in arithmetic")
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            raise JobError(f"{n.id!r} is a function and must be called" if n.id in RESERVED else f"unknown name {n.id[:40]!r}; have {', '.join(sorted(env)) or 'no inputs'}")
        if isinstance(n, ast.BinOp):
            return self._binop(n, go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp):
            x = go(n.operand)
            if not (isinstance(x, Node) or (_number(x) and not isinstance(n.op, ast.Invert))):
                raise self._no(n)
            if isinstance(n.op, ast.USub):
                return -x
            if isinstance(n.op, ast.Invert):
                return ~x
            raise self._no(n.op, "use ~ for not")
        if isinstance(n, ast.Compare):
            if len(n.ops) != 1 or type(n.ops[0]) not in _CMP:
                raise self._no(n, "one comparison at a time; join them with & or |")
            a, b = go(n.left), go(n.comparators[0])
            if not (isinstance(a, Node) and (isinstance(b, Node) or _number(b)) or isinstance(b, Node) and _number(a)):
                raise self._no(n, "compare computed values")
            return _CMP[type(n.ops[0])](a, b)
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(go(x) for x in n.elts)
        if isinstance(n, ast.Subscript):
            x = go(n.value)
            if not isinstance(x, Node):
                raise self._no(n, "only computed values can be indexed")
            return x[self._index(n.slice, go)]
        if isinstance(n, ast.Attribute):
            if n.attr == "T" and isinstance(x := go(n.value), Node):
                return x.T
            raise self._no(n, f"have .T and the methods {', '.join(_METHODS)}")
        if isinstance(n, ast.Call):
            return self._call(n, env, depth, go)
        raise self._no(n)

    def _binop(self, n, a, b):
        op = type(n.op)
        if op not in _BIN:
            raise self._no(n.op)
        an, bn = isinstance(a, Node), isinstance(b, Node)
        if not (an or _number(a)) or not (bn or _number(b)):
            raise self._no(n, "both sides must be values or numbers")
        if op is ast.Pow and (bn or type(b) is not int or not 0 <= b <= 4096 or not an):
            raise self._no(n, "** takes a value and a whole number from 0 to 4096")
        if op in (ast.LShift, ast.RShift) and not (an and type(b) is int):
            raise self._no(n, "a shift takes a value and a whole number")
        if not an and not bn and op not in _ON_NUMBERS:
            raise self._no(n, "not on two plain numbers")
        return self._small(_BIN[op](a, b))

    def _index(self, s, go):
        def one(x):
            if isinstance(x, ast.Slice):
                parts = [None if p is None else go(p) for p in (x.lower, x.upper, x.step)]
                if not all(p is None or type(p) is int for p in parts):
                    raise self._no(x, "slice bounds are whole numbers")
                return slice(*parts)
            i = go(x)
            if not (type(i) is int or i is Ellipsis or isinstance(i, Node)):
                raise self._no(x, "an index is a whole number, a slice or a computed value")
            return i

        return tuple(one(x) for x in s.elts) if isinstance(s, ast.Tuple) else one(s)

    def _call(self, n, env, depth, go):
        if any(isinstance(a, ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords):
            raise self._no(n, "no * or ** arguments")
        if isinstance(n.func, ast.Attribute):
            fn = _METHODS.get(n.func.attr)
            if fn is None:
                raise self._no(n.func, f"have the methods {', '.join(_METHODS)}")
            args, name = [go(n.func.value)], n.func.attr
        elif isinstance(n.func, ast.Name) and n.func.id in RESERVED:
            name, args = n.func.id, []
            if name == "iterate":
                return self._iterate(n, env, depth, go)
            fn = _FUNCTIONS.get(name, self._iota)
        else:
            raise self._no(n, f"only these can be called: {', '.join(sorted(RESERVED))}")

        def arg(x):  # a word is allowed only as an argument: cast(a, "f32"), contract(a, b, "min_plus")
            return x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) and len(x.value) <= 32 else go(x)

        args += [arg(a) for a in n.args]
        kw = {k.arg: arg(k.value) for k in n.keywords}
        if name not in ("concat", "stack", "iota", "contract", "minimum", "maximum") and not (args and isinstance(args[0], Node)):
            raise self._no(n, f"{name} takes a computed value first")
        out = fn(*args, **kw)
        if not isinstance(out, Node):
            raise self._no(n, f"{name} needs a computed value")
        return out

    def _iota(self, size):
        if type(size) is not int or not 1 <= size <= self.iota_left:
            raise JobError(f"iota takes a whole number from 1 to {self.iota_left} here")
        self.iota_left -= size
        return ir.iota(size)

    def _iterate(self, n, env, depth, go):
        if len(n.args) != 3 or n.keywords or not isinstance(n.args[0], ast.Lambda):
            raise self._no(n, "write iterate(lambda t, s: next_s, s0, steps)")
        fn, a = n.args[0], n.args[0].args
        names = [p.arg for p in a.args]
        if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or len(set(names)) != len(names):
            raise self._no(fn, "plain, distinct parameters only")
        for name in names:
            self._free(name)
        state, steps = go(n.args[1]), go(n.args[2])
        if type(steps) is not int or not 0 <= steps <= self.caps.steps:
            raise JobError(f"iterate takes a whole number of steps, at most {self.caps.steps}")
        count = len(state) if isinstance(state, tuple) else 1
        if len(names) != count + 1:
            raise self._no(fn, f"it needs {count + 1} parameters: the step number, then each of {count} state value(s)")
        return ir.iterate(lambda *xs: self.ev(fn.body, {**env, **dict(zip(names, xs))}, depth + 1), state, steps)


# ---------------------------------------------------------------- inputs


@dataclass
class _Input:
    dtype: DType
    shape: tuple[int, ...]
    tag: list  # what makes it this input, for the job's id
    make: Callable[[], np.ndarray]
    held: int = 0  # bytes kept while the job waits

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * self.dtype.storage.itemsize


def _shape(s) -> tuple[int, ...]:
    if not isinstance(s, (list, tuple)) or len(s) > 8 or not all(type(k) is int and 1 <= k < 2**40 for k in s):
        raise JobError("shape is a list of at most 8 positive whole numbers")
    return tuple(s)


def _random(d: DType, shape, seed: int, low, high) -> np.ndarray:
    r = np.random.default_rng(seed)
    if d.kind == "float":
        return (r.random(shape, np.float32 if d.bits < 64 else np.float64) * (high - low) + low).astype(d.storage)
    if d.kind == "fixed":
        low, high = round(low * (1 << d.param)), round(high * (1 << d.param))
    return np.asarray(r.integers(low, high, shape, dtype=np.uint64 if low >= 0 else np.int64)).astype(d.storage)


def _range(d: DType):
    if d.kind == "float":
        return 0.0, 1.0
    if d.kind == "bool":
        return 0, 2
    if d.kind == "gf":
        return 0, d.param
    if d.kind == "fixed":
        top = 1 << (d.bits - 1)
        return -top / (1 << d.param), top / (1 << d.param)
    i = np.iinfo(d.storage)
    return int(i.min), int(i.max) + 1


def _input(name: str, s, room: int) -> _Input:
    if not isinstance(s, dict):
        raise JobError(f"input {name}: give an object with a dtype and one of data, base64, random, zeros or iota")
    how = [k for k in ("data", "base64", "random", "zeros", "iota") if k in s]
    if len(how) != 1 or (extra := set(s) - {"dtype", "shape", how[0]}):
        raise JobError(f"input {name}: " + ("give exactly one of data, base64, random, zeros, iota" if len(how) != 1 else f"unknown {', '.join(sorted(map(str, extra)))[:200]}"))
    how = how[0]
    d, v = _dtype(s.get("dtype")), s[how]
    if how != "data" and "shape" not in s:
        raise JobError(f"input {name}: {how} needs a shape")
    shape = _shape(s["shape"]) if "shape" in s else None
    if shape is not None and math.prod(shape) * d.storage.itemsize > room:
        raise JobError(f"input {name}: the inputs together are over the limit", 413)
    if how in ("data", "base64"):
        try:
            if how == "base64":  # the storage words, little-endian
                raw = base64.b64decode(v, validate=True) if isinstance(v, str) else b""
                if len(raw) != math.prod(shape) * d.storage.itemsize:
                    raise JobError(f"input {name}: {len(raw)} bytes given, {d}{list(shape)} is {math.prod(shape) * d.storage.itemsize}")
                a = np.frombuffer(raw, d.storage.newbyteorder("<")).astype(d.storage).reshape(shape)
                if not d.holds(a):
                    raise JobError(f"input {name}: holds a value that {d} does not have")
            else:
                raw = np.asarray(v)
                if raw.dtype.kind not in "biuf":
                    raise JobError(f"input {name}: data must be numbers in even rows, within 64 bits")
                if shape is not None and raw.shape != shape:
                    if raw.ndim != 1 or raw.size != math.prod(shape):
                        raise JobError(f"input {name}: data has shape {list(raw.shape)}, not {list(shape)}")
                    raw = raw.reshape(shape)
                if not raw.size or raw.ndim > 8 or raw.size * d.storage.itemsize > room:
                    raise JobError(f"input {name}: data is empty or over the limit")
                with np.errstate(all="ignore"):
                    a = np.ascontiguousarray(d.encode(raw)).reshape(raw.shape)
        except JobError:
            raise
        except (binascii.Error, *_BAD) as e:
            raise JobError(f"input {name}: {e}"[:300]) from None
        return _Input(d, a.shape, ["words", d.name, a.shape, hashlib.sha256(a.tobytes()).hexdigest()], lambda: a, a.nbytes)
    assert shape is not None
    if how == "random":
        v = {"seed": v} if type(v) is int else v
        if not isinstance(v, dict) or set(v) - {"seed", "low", "high"} or type(v.get("seed", 0)) is not int or not 0 <= v.get("seed", 0) < 2**63:
            raise JobError(f"input {name}: random takes a seed, or {{seed, low, high}}")
        lo, hi = _range(d)
        low, high = v.get("low", lo), v.get("high", hi)
        kinds = (int, float) if d.kind in ("float", "fixed") else (int,)
        limit = hi if d.kind != "float" else float(np.finfo(d.storage).max) / 2
        if type(low) not in kinds or type(high) not in kinds or not (-limit if d.kind == "float" else lo) <= low < high <= limit:
            raise JobError(f"input {name}: random needs low < high, both within {d}")
        if d.kind == "fixed" and round(low * (1 << d.param)) >= round(high * (1 << d.param)):
            raise JobError(f"input {name}: no value of {d} lies in that range")
        seed = v.get("seed", 0)
        return _Input(d, shape, ["random", d.name, shape, seed, low, high], lambda: _random(d, shape, seed, low, high))
    if v is not True:
        raise JobError(f"input {name}: {how} is given as true")
    if how == "zeros":
        return _Input(d, shape, ["zeros", d.name, shape], lambda: np.zeros(shape, d.storage))
    size = math.prod(shape)
    top = (1 << {16: 11, 32: 24, 64: 53}[d.bits]) if d.kind == "float" else _range(d)[1] - 1
    if d.kind != "gf" and size - 1 > top:
        raise JobError(f"input {name}: counting to {size - 1} does not fit in {d}")
    return _Input(d, shape, ["iota", d.name, shape], lambda: np.ascontiguousarray(d.encode(np.arange(size))).reshape(shape))


# ---------------------------------------------------------------- a whole job


def _totals(g: Graph) -> tuple[int, int, int]:
    """Nodes, loop steps and bytes, loop bodies included."""
    nodes, steps = len(g.nodes), 0
    memory = g.bytes + sum(o.size * o.dtype.storage.itemsize for o in g.outputs)
    for n in g.nodes:
        if n.body is not None:
            k, s, m = _totals(n.body)
            nodes, steps, memory = nodes + k, steps + n.attr("steps") * max(1, s), memory + m
    return nodes, steps, memory


_HARDWARE = {"via", "target", "targets", "backend", "device", "machine", "machines", "node", "hardware"}


@dataclass
class Program:
    graph: Graph
    inputs: list[_Input]
    single: bool
    verify: bool
    fresh: bool
    key: str


def parse(spec, caps: Caps = Caps()) -> Program:
    """Check a job completely, short of running it."""
    if not isinstance(spec, dict):
        raise JobError("a job is an object with a program and inputs")
    if named := _HARDWARE & set(spec):
        raise JobError(f"{', '.join(sorted(named))}: a job does not name hardware; the cluster places it")
    if extra := set(spec) - {"program", "graph", "hash", "inputs", "verify", "fresh"}:
        raise JobError(f"unknown {', '.join(sorted(map(str, extra)))[:200]}; a job has program or graph and hash, inputs, verify, fresh")
    for flag in ("verify", "fresh"):
        if not isinstance(spec.get(flag, False), bool):
            raise JobError(f"{flag} is true or false")
    if ("program" in spec) == ("graph" in spec):
        raise JobError("give a program or a graph, one of the two")
    given = spec.get("inputs", {} if "program" in spec else [])
    if not isinstance(given, dict if "program" in spec else list):
        raise JobError("inputs is an object by name for a program, and a list in order for a graph")
    if len(given) > 64:
        raise JobError("at most 64 inputs")
    items = sorted(given.items()) if isinstance(given, dict) else [(str(i), s) for i, s in enumerate(given)]
    ins, room = [], caps.input_bytes
    for name, s in items:
        if isinstance(given, dict):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", name):
                raise JobError(f"{name[:40]!r} cannot name an input: use letters, digits and _")
            _Walker._free(name)
        ins.append(_input(name, s, room))
        room -= ins[-1].bytes
        if room < 0:
            raise JobError(f"the inputs together are over the limit of {caps.input_bytes} bytes", 413)
    try:
        if "program" in spec:
            if not isinstance(spec["program"], str):
                raise JobError("program is text")
            env = {name: ir.input_(i, x.dtype, x.shape) for i, ((name, _), x) in enumerate(zip(items, ins))}
            outs = _Walker(caps).run(spec["program"], env)
            g, single = Graph(tuple((x.dtype, x.shape) for x in ins), tuple(outs)), len(outs) == 1
        else:
            if not isinstance(spec.get("hash"), str) or not spec["hash"]:
                raise JobError("a graph comes with its hash")
            text = spec["graph"] if isinstance(spec["graph"], str) else json.dumps(spec["graph"])
            g = Graph.from_json(text, spec["hash"])
            single = len(g.outputs) == 1
            if [(d, tuple(s)) for d, s in g.inputs] != [(x.dtype, x.shape) for x in ins]:
                raise JobError(f"the inputs do not match the graph, which takes {g.shape_signature[:300]}")
        nodes, steps, memory = _totals(g)
        ops, name = g.ops, g.hash
    except JobError:
        raise
    except _BAD as e:
        raise JobError(f"{'this' if isinstance(e, IRError) else type(e).__name__ + ', this'} program does not work: {e}"[:600]) from None
    for what, got, most in (("outputs", len(g.outputs), caps.outputs), ("operations in its graph", nodes, caps.graph_nodes), ("loop steps", steps, caps.steps),
                            ("scalar operations", ops, caps.ops), ("bytes of memory", memory, caps.memory)):
        if got > most:
            raise JobError(f"the job needs {got} {what}; the most is {most}", 413)
    verify = spec.get("verify", False)
    key = hashlib.sha256(json.dumps([name, [x.tag for x in ins], verify]).encode()).hexdigest()
    return Program(g, ins, single, verify, spec.get("fresh", False), key)


# ---------------------------------------------------------------- answers as JSON


def _plain(x):
    """JSON has no nan or infinity, so those go as words."""
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return str(x) if isinstance(x, float) and not math.isfinite(x) else x


def cut(a: np.ndarray, text: str | None) -> np.ndarray:
    """`0:4, 2, :` as in numpy, with whole numbers only."""
    if not text:
        return a
    idx = []
    for p in text.split(","):
        if not (m := re.fullmatch(r"\s*(-?\d{1,15})?\s*(?:(:)\s*(-?\d{1,15})?\s*)?", p)) or not (m[1] or m[2]):
            raise JobError(f"cannot read the slice {text[:80]!r}; write it like 0:4, 2, :")
        idx.append(slice(m[1] and int(m[1]), m[3] and int(m[3])) if m[2] else int(m[1]))
    try:
        return np.asarray(a[tuple(idx)])
    except IndexError as e:
        raise JobError(str(e)) from None


def show(a: np.ndarray, d: DType, part: str | None = None, limit: int = 1000, raw: bool = False) -> dict:
    """An output: always its carrier, shape and hash; its values if they are few enough."""
    out = {"dtype": d.name, "shape": list(a.shape), "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}
    b = cut(a, part)
    if part:
        out |= {"slice": part, "slice_shape": list(b.shape)}
    if b.size > limit:
        return out | {"summary": f"{b.size} values, over the {limit} shown at once; ask for a slice"}
    if raw:
        return out | {"base64": base64.b64encode(np.ascontiguousarray(b).tobytes()).decode()}
    return out | {"data": _plain(d.decode(b).tolist())}


# ---------------------------------------------------------------- the queue


@dataclass
class Job:
    id: str
    program: Program | None
    state: str = "queued"  # queued | running | done | failed | cancelled
    submitted: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str = ""
    outputs: list[tuple[DType, np.ndarray]] = field(default_factory=list)
    trust: str = ""
    ran_on: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    held: int = 0

    @property
    def over(self) -> bool:
        return self.state in ("done", "failed", "cancelled")


class Jobs:
    """A bounded queue in front of a Runtime, and a bounded memory of what it answered."""

    def __init__(self, runtime=None, via: str = "cluster", caps: Caps = Caps(), max_queued: int = 64, max_history: int = 256, max_held: int = 2 << 30):
        self._rt, self.via, self.caps = runtime, via, caps
        self.max_queued, self.max_history, self.max_held = max_queued, max_history, max_held
        self.epoch = uuid.uuid4().hex[:16]  # changes when the server does: a job lost to a restart is not a job that never was
        self.jobs: collections.OrderedDict[str, Job] = collections.OrderedDict()  # oldest first
        self.queue: collections.deque[Job] = collections.deque()
        self.cv = threading.Condition()
        self.closed = False
        self.thread: threading.Thread | None = None

    @property
    def runtime(self):
        if self._rt is None:
            from .runtime import runtime

            self._rt = runtime()
        return self._rt

    def add(self, spec) -> tuple[str, bool]:
        """The job's id, and whether it was here already."""
        p = parse(spec, self.caps)
        jid = "job-" + p.key[:32] + (f"-{uuid.uuid4().hex[:8]}" if p.fresh else "")
        held = sum(x.held for x in p.inputs)
        with self.cv:
            if self.closed:
                raise JobError("the server is stopping", 503)
            old = self.jobs.get(jid)
            if old and old.state not in ("failed", "cancelled") and old.trust != "DISAGREE":  # those are worth another try
                self.jobs.move_to_end(jid)
                return jid, True
            if len(self.queue) >= self.max_queued:
                raise JobError(f"{len(self.queue)} jobs are waiting already; try again later", 429)
            self._forget(held)
            if self._held() + held > self.max_held:
                raise JobError("the waiting jobs hold too much data; try again later", 429)
            job = self.jobs[jid] = Job(jid, p, held=held)
            self.jobs.move_to_end(jid)
            self.queue.append(job)
            if self.thread is None:
                self.thread = threading.Thread(target=self._work, name="ocompute-jobs", daemon=True)
                self.thread.start()
            self.cv.notify_all()
        return jid, False

    def submit(self, spec) -> str:
        return self.add(spec)[0]

    def _held(self) -> int:
        return sum(j.held for j in self.jobs.values())

    def _forget(self, coming: int = 0, keep: Job | None = None) -> None:
        for j in [j for j in self.jobs.values() if j.over and j is not keep]:
            if len(self.jobs) < self.max_history and self._held() + coming <= self.max_held:
                return
            del self.jobs[j.id]

    def _get(self, jid: str) -> Job:
        if (j := self.jobs.get(jid)) is None:
            raise JobError("no such job here: it was never sent, has been forgotten, or the server restarted (compare epoch); submit it again", 404)
        return j

    def _work(self) -> None:
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.queue or self.closed)
                if self.closed:
                    return
                job = self.queue.popleft()
                job.state, job.started = "running", time.time()
            try:
                self._run(job)
                state = "done"
            except Exception as e:  # noqa: BLE001 - one job's failure must not stop the queue
                job.error, state = scrub(f"{type(e).__name__}: {e}")[:2000], "failed"
            with self.cv:
                job.program, job.state, job.finished = None, state, time.time()  # the inputs go; the answer stays
                job.held = sum(a.nbytes for _, a in job.outputs)
                self._forget(keep=job)
                self.cv.notify_all()
            del job

    def _run(self, job: Job) -> None:
        p = job.program
        w = self.runtime.run(p.graph, [x.make() for x in p.inputs], self.via, p.single)
        outs = w.call[3]
        if p.verify:
            w = w.verify()
        on: dict[tuple, dict] = {}
        for r in w.provenance:
            m = on.setdefault((r.target, r.device), {"machine": r.target, "device": r.device, "pieces": 0, "kernel_s": 0.0})
            m["pieces"] += 1
            m["kernel_s"] = round(m["kernel_s"] + r.kernel_s, 6)
        job.outputs = [(n.dtype, np.array(a)) for n, a in zip(p.graph.outputs, outs)]
        job.trust, job.ran_on, job.notes = w.trust, list(on.values()), [str(n) for n in w.notes][:50]
        job.evidence = [{"kind": e.kind, "status": e.status, **{k: v if isinstance(v, (int, str)) else str(v) for k, v in e.detail.items()}} for e in w.evidence][:50]

    # -- reading

    def status(self, jid: str) -> dict:
        with self.cv:
            j = self._get(jid)
            s = {"id": j.id, "state": j.state, "submitted": j.submitted, "started": j.started, "finished": j.finished, "epoch": self.epoch}
            if j.state == "queued":
                s["ahead"] = self.queue.index(j)
            if j.error:
                s["error"] = j.error
            if j.state == "done":
                s |= {"trust": j.trust, "ran_on": j.ran_on}
            return s

    def wait(self, jid: str, seconds: float) -> dict:
        """The status once the job is over, or when `seconds` have passed."""
        with self.cv:
            j = self._get(jid)
            self.cv.wait_for(lambda: j.over or self.closed, max(0.0, seconds))
        return self.status(jid)

    def result(self, jid: str, output: int | None = None, part: str | None = None, limit: int = 100_000, raw: bool = False) -> dict:
        """The answer with its trust and origin. 409 until there is one."""
        with self.cv:
            j, s = self._get(jid), self.status(jid)
            if j.state != "done":
                raise JobError(f"the job is {j.state}" + (f": {j.error}" if j.error else ""), 409)
            outs = list(j.outputs)
        if output is not None:
            if not 0 <= output < len(outs):
                raise JobError(f"the job has {len(outs)} output(s), numbered from 0")
            outs = [outs[output]]
        elif part and len(outs) > 1:
            raise JobError("this job has several outputs; say which one to slice")
        return {**s, "outputs": [show(a, d, part, limit, raw) for d, a in outs], "evidence": j.evidence, "notes": j.notes}

    def cancel(self, jid: str) -> dict:
        with self.cv:
            j = self._get(jid)
            if j.state != "queued":
                raise JobError(f"the job is {j.state}; only a queued job can be cancelled", 409)
            self.queue.remove(j)
            j.state, j.finished, j.program, j.held = "cancelled", time.time(), None, 0
            self.cv.notify_all()
            return self.status(jid)

    def list(self) -> dict:
        with self.cv:
            return {"epoch": self.epoch, "jobs": [self.status(i) for i in reversed(self.jobs)]}

    @property
    def busy(self) -> bool:
        with self.cv:
            return any(j.state == "running" for j in self.jobs.values())

    def close(self) -> None:
        """Stop taking jobs. A running one is not interrupted; the runtime is the caller's to close."""
        with self.cv:
            self.closed = True
            self.cv.notify_all()

    # -- HTTP, without a server: whoever owns the address calls this

    def handle(self, method: str, path: str, headers, body: bytes, key: str) -> tuple[int, dict[str, str], bytes]:
        """One request under /jobs. No CORS headers, so other sites' pages cannot read an answer."""
        head = {"Content-Type": "application/json", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        try:
            sent = next((v for k, v in dict(headers).items() if k.lower() == "authorization"), "")
            scheme, _, token = str(sent).partition(" ")
            if not key or scheme.lower() != "bearer" or not hmac.compare_digest(token.strip().encode(), key.encode()):
                head["WWW-Authenticate"] = "Bearer"
                raise JobError("this needs the header Authorization: Bearer <key>", 401)
            status, out = self._serve(method.upper(), path, body or b"", head)
        except JobError as e:
            status, out = e.status, {"error": str(e)}
        except Exception as e:  # noqa: BLE001 - never a traceback on the wire
            status, out = 500, {"error": f"internal error ({type(e).__name__})"}
        if status != 401:
            out = {**out, "epoch": self.epoch}
        return status, head, json.dumps(out, allow_nan=False).encode()

    def _serve(self, method, path, body, head) -> tuple[int, dict]:
        url = urlsplit(path)
        parts = url.path.strip("/").split("/")
        if parts[0] != "jobs" or len(parts) > 3 or (len(parts) == 3 and parts[2] != "result"):
            raise JobError("have /jobs, /jobs/<id> and /jobs/<id>/result", 404)
        allowed = [("GET", "POST"), ("GET", "DELETE"), ("GET",)][len(parts) - 1]
        if method not in allowed:
            head["Allow"] = ", ".join(allowed)
            raise JobError(f"use {' or '.join(allowed)} here", 405)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            wait = min(float(q.get("wait", 0)), MAX_WAIT_S)
            output = int(q["output"]) if "output" in q else None
        except ValueError:
            raise JobError("wait and output are numbers") from None
        if len(parts) == 1 and method == "GET":
            return 200, self.list()
        if len(parts) == 1:
            if len(body) > MAX_BODY:
                raise JobError(f"the request is over {MAX_BODY} bytes", 413)
            try:
                spec = json.loads(body)
            except (ValueError, RecursionError):
                raise JobError("the body is not JSON") from None
            jid, known = self.add(spec)
            s = self.wait(jid, wait)
            head["Location"] = f"/jobs/{jid}"
            return 200 if known or s["state"] == "done" else 202, {**s, "reused": known}
        if method == "DELETE":
            return 200, self.cancel(parts[1])
        if wait > 0:
            self.wait(parts[1], wait)
        if len(parts) == 3:
            return 200, self.result(parts[1], output, q.get("slice"), raw=q.get("format") == "base64")
        return 200, self.status(parts[1])


_default: Jobs | None = None
_guard = threading.Lock()


def jobs() -> Jobs:
    """The process-wide queue, on the process-wide runtime."""
    global _default
    with _guard:
        if _default is None:
            _default = Jobs()
        return _default


def handle(method: str, path: str, headers, body: bytes, key: str) -> tuple[int, dict[str, str], bytes]:
    return jobs().handle(method, path, headers, body, key)
