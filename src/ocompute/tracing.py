"""When a trace would only repeat an earlier one.

`omnijit` traces its function on every call, since the function may read a
variable that has changed. `Traces` leaves that out where it can show that
nothing did change. The byte code says which globals, closure cells and module
attributes a function reads, and the same goes for every Python function it can
reach. A fingerprint holds what they are now: numbers by value, lists and small
arrays by content, functions by their code and by what they read in turn. The
same fingerprint and the same argument types give the same graph. Anything else
in reach (an object, a generator, `random`, `print`, an import) means that the
function is traced, as ever.

A graph answers only after two traces with one fingerprint have agreed, and
only if neither left the fingerprint changed. So a function that counts, or
appends to a list, is traced each time, and so is one that gave way to another
thread halfway.

Taken on trust:
  - What is listed under "known to be pure" does the same each time. Another
    function under one of those names (`oc.roll = mine`) is noticed, and so is
    a new one inside `ocompute.ir` or `Node`; one put inside numpy is not.
  - No graph depends on the address of an object (`repr` of a function), on how
    deep the stack is, or on numpy's settings for errors and printing.
"""
from __future__ import annotations

import builtins
import collections
import dis
import functools
import itertools
import math
import operator
import re
import struct
import sys
import threading
import types
from typing import Callable

import numpy as np

from . import dual, ir
from .ir import DType, Graph, Node, trace

KEEP = 32  # fingerprints held for one function, the latest used
MOST, FUNCTIONS = 2000, 200  # entries in a fingerprint, and functions looked into: with more it would take as long as a trace
SMALL = 1 << 14  # bytes of an array that is compared
HEAVY = 1 << 24  # bytes of constants in a graph that is not worth holding on to


class _Unsure(Exception):
    """Something in reach cannot be compared."""


# ---------------------------------------------------------------- known to be pure

_GONE = object()  # stands for a name that nothing defines

_BUILTINS = """abs all any bin bool bytearray bytes callable chr complex dict divmod enumerate filter float format frozenset hex int isinstance
issubclass iter len list map max min next object oct ord pow range repr reversed round set slice sorted str sum tuple type zip NotImplemented"""

_NUMPY = """all allclose amax amin any append arange argmax argmin argsort argwhere around array array_equal array_split asarray ascontiguousarray atleast_1d
atleast_2d average bincount blackman broadcast_arrays broadcast_shapes broadcast_to can_cast clip column_stack concatenate convolve copy correlate cov
cross cumprod cumsum deg2rad delete diag diagonal diff dot dtype einsum empty empty_like expand_dims eye finfo flip fliplr flipud full full_like
generic geomspace gradient hamming hanning histogram hsplit hstack identity iinfo imag indices inner insert interp isclose isin isscalar kaiser kron
lexsort linspace logspace max mean median meshgrid min moveaxis nan_to_num ndarray ndim nonzero ones ones_like outer packbits pad percentile polyfit
polyval prod ptp quantile ravel real repeat reshape result_type roll rollaxis rot90 round searchsorted shape sinc size sort split squeeze stack std
sum swapaxes take take_along_axis tensordot tile trace transpose tri tril tril_indices triu triu_indices unique unpackbits unwrap vander var vdot
vsplit vstack where zeros zeros_like"""  # not `random`, or anything that reads a file


def _known():
    yield _GONE
    yield from (getattr(builtins, k) for k in _BUILTINS.split())
    yield from (v for v in vars(builtins).values() if isinstance(v, type) and issubclass(v, BaseException))
    yield from (getattr(np, k) for k in _NUMPY.split() if hasattr(np, k))
    yield from (v for v in vars(np).values() if isinstance(v, np.ufunc) or (isinstance(v, type) and issubclass(v, (np.number, np.bool_))))
    for m, but in (math, ()), (itertools, ()), (operator, ("attrgetter", "methodcaller", "is_", "is_not")):
        yield from (v for k, v in vars(m).items() if callable(v) and k[0] != "_" and k not in but)
    yield from (functools.reduce, functools.partial)
    for m in ir, dual:
        yield from (v for v in vars(m).values() if isinstance(v, (type, types.FunctionType)) and v.__module__ == m.__name__)


_PURE = {id(v): v for v in _known()}
_MODULES = {id(m): m for m in (sys.modules[__package__], ir, dual, np, math, itertools, operator, functools)}

# What ocompute is made of, as it was when this was imported.
_LABELS = {"__annotate_func__", "__annotations__", "__annotations_cache__", "__dict__", "__doc__", "__firstlineno__", "__module__",
           "__qualname__", "__static_attributes__", "__weakref__"}  # of a class: no code here can read them
_parts = operator.itemgetter(*(k for k, v in vars(ir).items() if isinstance(v, (type, types.FunctionType))))
_PARTS = _parts(vars(ir))
_CLASSES = [(vars(c), tuple(vars(c).values()), {**vars(c)}) for c in (Node, DType, dual.Dual)]

# ---------------------------------------------------------------- what code reads

_ATTR = {"LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR"}

# Attributes that lead out to the rest of the program ("{0.__globals__}".format does too), or say what a fingerprint leaves out.
_ODD = re.compile(r"__\w+|(gi|cr|ag|tb)_\w+|f_(back|builtins|globals|locals)|base|ctypes|dump|flags|format|format_map|setflags|tofile")

# Instructions of Python 3.10 to 3.14 that see only the stack, constants and local variables. One that is not here may see more.
_PLAIN = re.compile(r"""
    NOP | NOT_TAKEN | CACHE | RESUME | EXTENDED_ARG | PUSH_NULL | POP_(TOP|BLOCK|EXCEPT|ITER) | COPY | COPY_FREE_VARS | SWAP | (ROT|DUP)_\w+ | GEN_START
  | LOAD_(CONST|COMMON_CONSTANT|SMALL_INT|SPECIAL|CLOSURE|ASSERTION_ERROR) | (LOAD|STORE|DELETE)_FAST\w* | MAKE_(CELL|FUNCTION) | SET_FUNCTION_ATTRIBUTE
  | (UNARY|BINARY|INPLACE|BUILD|LIST|DICT|FORMAT|UNPACK)_\w+ | COMPARE_OP | CONTAINS_OP | TO_BOOL | CONVERT_VALUE | SET_(ADD|UPDATE) | MAP_ADD
  | (STORE|DELETE)_SUBSCR | STORE_SLICE | GET_(LEN|ITER|YIELD_FROM_ITER) | FOR_ITER | END_(FOR|SEND) | SEND | YIELD_(VALUE|FROM) | MATCH_(MAPPING|SEQUENCE|KEYS)
  | JUMP\w* | POP_JUMP\w* | RETURN_(VALUE|CONST|GENERATOR) | CALL | CALL_(FUNCTION\w*|KW|METHOD) | PRECALL | KW_NAMES
  | SETUP_(FINALLY|WITH) | BEFORE_WITH | WITH_EXCEPT_START | PUSH_EXC_INFO | CHECK_EXC_MATCH | RAISE_VARARGS | RERAISE | CLEANUP_THROW""", re.X)


class _Reads:
    """What a code object, and the code nested in it, may read from outside."""

    def __init__(self, code: types.CodeType):
        self.code, self.sure = code, True
        self.globals: dict[str, dict] = {}  # name -> the attributes read straight from it; None among them if it goes anywhere else
        self.free: dict[str, dict] = {}  # the same, for the closure
        self.names: dict[str, None] = {}  # every attribute read, from anything
        todo = [code]
        while todo:
            c = todo.pop()
            todo += [k for k in c.co_consts if isinstance(k, types.CodeType)]
            ops = [i for i in dis.get_instructions(c) if i.opname not in ("EXTENDED_ARG", "CACHE")]
            for was, i, then in zip([None, *ops], ops, [*ops[1:], None]):
                if not self._plain(i, was, then):
                    self.sure = False

    def _plain(self, i, was, then) -> bool:
        op, name = i.opname, i.argval
        if op in ("LOAD_GLOBAL", "LOAD_DEREF"):
            at = (self.globals if op == "LOAD_GLOBAL" else self.free).setdefault(name, {})
            at[then.argval if then.opname in _ATTR else None] = None
        elif op in _ATTR:
            self.names[name] = None
            return not _ODD.fullmatch(name)
        elif op == "IS_OP":  # two equal numbers may or may not be one object
            one = was.opname == "LOAD_CONST" and any(was.argval is k for k in (None, True, False, ...))
            return not i.is_jump_target and (one or was.opname == "LOAD_COMMON_CONSTANT")
        elif op in ("STORE_DEREF", "DELETE_DEREF"):
            return name not in self.code.co_freevars
        elif op == "CALL_INTRINSIC_1":
            return i.arg in (3, 5, 6)  # the end of a generator, unary plus, list to tuple
        else:
            return bool(_PLAIN.fullmatch(op))
        return True


_read: dict[int, _Reads] = {}


def _reads(code: types.CodeType) -> _Reads:
    r = _read.get(id(code))
    if r is None:
        if len(_read) > 4096:
            _read.clear()
        r = _read[id(code)] = _Reads(code)  # holds the code, so no other can take its id
    return r


# ---------------------------------------------------------------- what is there now

_VALUES = {int, str, bytes, bool, type(None), type(...)}
_pack = struct.Struct("d").pack


class _Look:
    """One walk over everything in reach. `out` gets a tag for each thing and then its content,
    so that equal lists mean equal things. What is met twice is named the second time, which
    also tells two equal lists from one list under two names."""

    def __init__(self):
        self.out: list = []
        self.functions = 0
        self.met: dict[int, tuple] = {}
        self.names: dict[str, None] = {}
        self.modules: dict[int, types.ModuleType] = {}  # those handed around, from which any code in reach may read

    def see(self, v):
        out, t = self.out, type(v)
        if id(v) in _PURE:
            out += "pure", id(v)
        elif t in _VALUES:
            out += t, v
        elif t is float and v == v:
            out += t, _pack(v)  # bytes, since 0.0 == -0.0
        elif t is tuple:
            self.all(t, v)
        elif t is DType:
            out += t, v.kind, v.bits, v.param
        elif t is types.ModuleType:
            self.read(v, (None,))
        elif at := self.met.get(id(v)):
            out += "again", at[0]
        else:
            self.met[id(v)] = len(self.met), v
            self.thing(t, v)

    def all(self, tag, xs):
        if len(self.out) + len(xs) > MOST:
            raise _Unsure
        self.out += tag, len(xs)
        for x in xs:
            self.see(x)

    def thing(self, t, v):
        """What may be told apart by identity, or reached again from within."""
        out = self.out
        if t is types.FunctionType:
            self.function(v)
        elif t is float:  # a NaN is found in a list only if it is that very one
            out += t, _pack(v)
        elif t is complex:
            out += t, _pack(v.real), _pack(v.imag)
        elif t is Node:
            out += t, v.hash
        elif t is list:
            self.all(t, v)
        elif t is dict:
            self.all(t, [x for kv in v.items() for x in kv])
        elif t is np.ndarray and v.nbytes <= SMALL and v.dtype.kind in "biufc":  # the address, since two may share memory
            out += t, v.dtype.str, v.shape, v.strides, v.__array_interface__["data"][0], v.tobytes()
        elif t is range or t is slice:
            self.all(t, (v.start, v.stop, v.step))
        elif isinstance(v, np.generic) and v.dtype.kind in "biufc":
            out += t, v.tobytes()
        elif isinstance(v, np.dtype) and v.isbuiltin == 1:
            out += np.dtype, v.str
        elif t is functools.partial:
            self.all(t, (v.func, v.args, v.keywords, vars(v)))
        elif t is staticmethod or t is classmethod:
            self.all(t, (v.__func__,))
        elif t is property:
            self.all(t, (v.fget, v.fset, v.fdel))
        elif t is types.MemberDescriptorType:  # of __slots__
            out.append(t)
        elif t is type:  # a class of the caller's: all of it, for its methods may run unseen
            self.all(t, v.__bases__)
            self.all(dict, [x for k, y in vars(v).items() if k not in _LABELS for x in (k, y)])
        else:
            raise _Unsure

    def function(self, f):
        self.functions += 1
        if self.functions > FUNCTIONS or not (r := _reads(f.__code__)).sure:
            raise _Unsure
        self.out.append(r)
        self.names.update(r.names)
        for name, cell in zip(f.__code__.co_freevars, f.__closure__ or ()):
            self.read(cell.cell_contents, r.free.get(name, ()))
        near, far = f.__globals__, f.__builtins__
        for name, attrs in r.globals.items():
            self.read(near[name] if name in near else far.get(name, _GONE), attrs)
        if f.__defaults__ or f.__kwdefaults__ or f.__dict__:
            self.all("extras", (f.__defaults__, f.__kwdefaults__, f.__dict__))

    def read(self, v, attrs):
        """A variable from which code takes only `attrs`, if it is a module."""
        if type(v) is not types.ModuleType:
            return self.see(v)
        if id(v) not in _MODULES:
            raise _Unsure
        self.out += "module", id(v)
        for a in attrs:
            if a is None:
                self.modules[id(v)] = v
            else:
                self.see(getattr(v, a, _GONE))

    def added(self):
        """What the caller has hung on ocompute's own classes, such as `Node.relu = ...`."""
        for c, values, old in _CLASSES:
            if tuple(c.values()) != values:
                self.all("added", [x for k in {**old, **c} if k not in _LABELS and c.get(k, _GONE) is not old.get(k, _GONE) for x in (k, c.get(k, _GONE))])

    def rest(self):
        """Modules that were handed around, with every attribute that any code here reads."""
        done = set()
        while todo := [(m, a) for m in self.modules.values() for a in self.names if (id(m), a) not in done]:
            for m, a in todo:
                done.add((id(m), a))
                self.see(getattr(m, a, _GONE))


def fingerprint(fn: Callable) -> tuple | None:
    """What `fn` can read now besides its arguments, or None if that cannot be compared."""
    if _parts(vars(ir)) != _PARTS:
        return None
    look = _Look()
    try:
        look.see(fn)
        look.added()
        look.rest()
    except Exception:  # not only _Unsure: an empty cell, or a dict that another thread changed meanwhile
        return None
    return tuple(look.out)


# ---------------------------------------------------------------- the cache


def _constants(g: Graph) -> int:
    return sum(n.data.nbytes if n.data is not None else _constants(n.body) if n.body else 0 for n in g.nodes)


class Traces:
    """`trace` of one function, for any thread, without the traces that are sure to repeat."""

    def __init__(self, fn: Callable):
        self.fn, self.fickle, self.lock = fn, False, threading.Lock()
        self.unsure = 0  # times in a row that no fingerprint could be had
        # Fingerprint -> what a trace gave: its hash, and the graph itself once a second trace has agreed.
        self.kept: collections.OrderedDict[tuple, tuple] = collections.OrderedDict()

    def __call__(self, sig) -> tuple[Graph, bool]:
        # Once it has failed a few times, a look is worth its time only now and then.
        if self.fickle or (self.unsure > 8 and self.unsure % 16) or (now := fingerprint(self.fn)) is None:
            self.unsure += 1
            return trace(self.fn, sig)
        self.unsure = 0
        key = tuple([(d.name, s) for d, s in sig]), now
        with self.lock:
            if had := self.kept.get(key):
                self.kept.move_to_end(key)
        if had and had[1]:
            return had[1]
        got = trace(self.fn, sig)
        said = got[0].hash, got[1]
        if fingerprint(self.fn) == now:
            with self.lock:
                if had and had[0] != said:
                    self.fickle = True  # it reads something that was not seen here
                    self.kept.clear()
                else:
                    self.kept[key] = said, got if had and _constants(got[0]) < HEAVY else None
                    while len(self.kept) > KEEP:
                        self.kept.popitem(last=False)
        return got
