"""The closed kernel emitter: one lowering, five dialects.

`lower(graph, dialect)` turns an IR graph into a `Program`: a list of buffers
and an ordered list of steps, each a data-parallel kernel over a flat index or
a structured loop of steps. Every backend runs the same `Program` shape; only
the kernel text differs. No other module emits kernel source.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .ir import ELEMENTWISE, SEMIRINGS, UNARY_REAL, VIEWS, DType, Graph, IRError, Node, f32, f64, i32, transpose, u1


class Unsupported(IRError):
    """This target cannot express the graph. The router may try another."""


@dataclass
class Buffer:
    dtype: DType
    size: int
    init: np.ndarray | None = None  # constant contents
    input: int | None = None  # graph input index


@dataclass
class Kernel:
    name: str
    source: str
    reads: list[int]
    write: int
    size: int


@dataclass
class Loop:
    steps: int
    body: list
    counter: int  # an i32 buffer the runner sets to t
    swaps: list[tuple[int, int]]  # (state, next): exchanged after each turn


@dataclass
class Program:
    dialect: str
    header: str
    buffers: list[Buffer]
    steps: list
    outputs: list[tuple[int, tuple[int, ...]]]

    def kernels(self):
        def walk(steps):
            for s in steps:
                if isinstance(s, Loop):
                    yield from walk(s.body)
                else:
                    yield s
        return list(walk(self.steps))


# ---------------------------------------------------------------- dialects


class CLike:
    """C, Metal and CUDA share an expression grammar."""

    name = "c"
    max_buffers = 10**6
    types = {"f16": "_Float16", "f32": "float", "f64": "double", "i32": "int", "i64": "long", "u32": "uint", "u64": "ulong", "u1": "uint"}
    wide = "long"
    uwide = "ulong"
    long_suffix = "l"
    transpose_rhs = True
    header = """#include <stdint.h>
#include <math.h>
typedef unsigned int uint; typedef uint64_t ulong; typedef unsigned char uchar;
"""
    fn = "static inline "
    mathfn = {"f32": "{}f({})", "f64": "{}({})", "f16": "(_Float16){}f((float)({}))"}

    def helpers(self) -> str:
        return f"""
{self.fn}uint gf_mul(uint a, uint b, uint p) {{ return (uint)(({self.uwide})a * b % p); }}
{self.fn}uint gf_inv(uint a, uint p) {{ uint r = 1u, e = p - 2u; while (e) {{ if (e & 1u) r = gf_mul(r, a, p); a = gf_mul(a, a, p); e >>= 1; }} return r; }}
{self.fn}int q_wrap({self.wide} x, uint s) {{ return (int)(({self.wide})(({self.uwide})x << s) >> s); }}
"""

    def supports(self, d: DType) -> bool:
        return True

    def type(self, d: DType) -> str:
        return {"gf": "uint", "fixed": "int"}.get(d.kind) or self.types[d.name]

    def storage(self, d: DType) -> str:
        return "uchar" if d.kind == "bool" else self.type(d)

    def let(self, t: str, v: str, e: str) -> str:
        return f"{t} {v} = {e};"

    var = let
    index_t = "uint"

    def cond(self, c, a, b):
        return f"(({c}) ? ({a}) : ({b}))"

    def convert(self, t: str, e: str) -> str:
        return f"({t})({e})"

    def load(self, d: DType, b: str, i: str) -> str:
        return f"(uint){b}[{i}]" if d.kind == "bool" else f"{b}[{i}]"

    def store(self, d: DType, i: str, v: str) -> str:
        return f"out[{i}] = ({self.storage(d)})({v});"

    def literal(self, d: DType, v) -> str:
        if d.kind == "float":
            s = repr(float(v))
            return {"f16": f"((_Float16){s}f)", "f32": f"({s}f)", "f64": f"({s})"}[d.name]
        v = int(v)
        if d.name == "u64":
            return f"{v}ul"
        if d.name == "i64":
            e = self.long_suffix
            return f"(-9223372036854775807{e} - 1{e})" if v == -(2**63) else f"({v}{e})"
        if d.kind in ("int", "fixed"):
            return "(-2147483647 - 1)" if v == -(2**31) else f"({v})"
        return f"{v}u"

    def norm(self, d: DType, e: str) -> str:
        return e

    def nan(self, x: str) -> str:
        return f"({x} != {x})"

    def compare(self, s: DType, sym: str, a: str, b: str) -> str:
        """`a < b` or `a == b`, false when either is NaN."""
        return f"({a} {sym} {b})"

    def imul(self, a, b):
        return f"({a} * {b})"

    def idiv(self, a, b):
        return f"({a} / {b})"

    def math(self, op: str, d: DType, x: str) -> str:
        return self.mathfn[d.name].format(op, x)

    def forloop(self, v, lo, hi):
        return f"for (uint {v} = {lo}; {v} < {hi}; ++{v}) {{"

    def kernel(self, name, reads: list[DType], out: DType, size, body, relaxed) -> str:
        args = "".join(f"  const {self.storage(d)}* restrict b{i} = (const {self.storage(d)}*)B[{i}];\n" for i, d in enumerate(reads))
        pragma = "  #pragma clang fp reassociate(on) contract(fast)\n" if relaxed else ""
        return (f"void {name}(void** B, uint lo, uint hi) {{\n{pragma}{args}"
                f"  {self.storage(out)}* restrict out = ({self.storage(out)}*)B[{len(reads)}];\n"
                f"  for (uint gid = lo; gid < hi; ++gid) {{\n{body}  }}\n}}\n")


class MetalDialect(CLike):
    name = "metal"
    max_buffers = 28
    types = {**CLike.types, "f16": "half"}
    transpose_rhs = False
    header = ""
    fn = "inline "

    def supports(self, d):
        return d.name != "f64"

    def math(self, op, d, x):
        return f"(half)precise::{op}((float)({x}))" if d.name == "f16" else f"precise::{op}({x})"

    def literal(self, d, v):
        return f"{float(v)!r}h" if d.name == "f16" and v >= 0 else (f"(-{-float(v)!r}h)" if d.name == "f16" else super().literal(d, v))

    def kernel(self, name, reads, out, size, body, relaxed):
        # mlx.core.fast.metal_kernel writes the signature; this is the body.
        return f"  uint gid = thread_position_in_grid.x;\n{body}"


class CudaDialect(CLike):
    name = "cuda"
    max_buffers = 64
    transpose_rhs = False
    types = {**CLike.types, "i64": "long long"}
    wide = "long long"
    uwide = "unsigned long long"
    long_suffix = "ll"
    fn = "__device__ inline "
    # A host's own headers may already have `ulong` as another 64-bit type.
    header = ("typedef unsigned int uint; typedef unsigned long long oc_ulong; typedef unsigned char uchar;\n"
              "#define ulong oc_ulong\n")

    def supports(self, d):
        return d.name != "f16"

    def literal(self, d, v):
        return f"{int(v)}ull" if d.name == "u64" else super().literal(d, v)

    def kernel(self, name, reads, out, size, body, relaxed):
        args = ", ".join([f"const {self.storage(d)}* b{i}" for i, d in enumerate(reads)] + [f"{self.storage(out)}* out"])
        return (f'extern "C" __global__ void {name}({args}) {{\n'
                f"  uint gid = blockIdx.x * blockDim.x + threadIdx.x;\n  if (gid >= {size}u) return;\n{body}}}\n")


class WgslDialect(CLike):
    name = "wgsl"
    max_buffers = 8
    types = {"f32": "f32", "i32": "i32", "u32": "u32", "u1": "u32"}
    transpose_rhs = False
    index_t = "u32"

    def helpers(self):
        # WGSL has no 64-bit integers: below 2^16 a product fits, above it
        # the product is built by doubling. p < 2^31, so a sum never wraps.
        return """
fn gf_mul(a0 : u32, b0 : u32, p : u32) -> u32 {
  if (p <= 65536u) { return (a0 * b0) % p; }
  var a = a0; var b = b0; var r = 0u;
  while (b != 0u) {
    if ((b & 1u) == 1u) { r = r + a; if (r >= p) { r = r - p; } }
    a = a + a; if (a >= p) { a = a - p; }
    b = b >> 1u;
  }
  return r;
}
fn gf_inv(a0 : u32, p : u32) -> u32 {
  var a = a0; var r = 1u; var e = p - 2u;
  while (e != 0u) { if ((e & 1u) == 1u) { r = gf_mul(r, a, p); } a = gf_mul(a, a, p); e = e >> 1u; }
  return r;
}
"""

    header = ""

    def supports(self, d):
        return d.name in self.types or d.kind == "gf"

    def type(self, d):
        return "u32" if d.kind == "gf" else self.types[d.name]

    def storage(self, d):
        return self.type(d)

    def let(self, t, v, e):
        return f"let {v} : {t} = {e};"

    def var(self, t, v, e):
        return f"var {v} : {t} = {e};"

    def cond(self, c, a, b):
        return f"select({b}, {a}, {c})"

    def convert(self, t, e):
        return f"{t}({e})"

    def nan(self, x):
        # WGSL lets a compiler assume there are no NaNs, so ask the bits.
        return f"((bitcast<u32>({x}) & 0x7fffffffu) > 0x7f800000u)"

    def compare(self, s, sym, a, b):
        e = f"({a} {sym} {b})"
        return f"({e} && !{self.nan(a)} && !{self.nan(b)})" if s.kind == "float" else e

    def load(self, d, b, i):
        return f"{b}[{i}]"

    def store(self, d, i, v):
        return f"out[{i}] = {v};"

    def literal(self, d, v):
        if d.kind == "float":
            return f"({float(v)!r}f)"
        if d.kind == "int":
            return f"i32({int(v)})"
        return f"{int(v)}u"

    def math(self, op, d, x):
        return f"tanh(clamp({x}, -20.0, 20.0))" if op == "tanh" else f"{op}({x})"

    def forloop(self, v, lo, hi):
        return f"for (var {v} : u32 = {lo}; {v} < {hi}; {v}++) {{"

    def kernel(self, name, reads, out, size, body, relaxed):
        gx = min(max(1, -(-size // 64)), 65535)
        b = "".join(f"@group(0) @binding({i}) var<storage, read> b{i} : array<{self.storage(d)}>;\n" for i, d in enumerate(reads))
        return (f"{b}@group(0) @binding({len(reads)}) var<storage, read_write> out : array<{self.storage(out)}>;\n"
                f"@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id : vec3<u32>) {{\n"
                f"  let gid = id.y * {gx * 64}u + id.x;\n  if (gid >= {size}u) {{ return; }}\n{body}}}\n")


class JsDialect(WgslDialect):
    """Scalar JavaScript: what a browser peer without WebGPU runs."""

    name = "js"
    max_buffers = 10**6
    types = {**WgslDialect.types, "f64": "f64"}

    def helpers(self):
        return """
const gf_mul = (a, b, p) => { if (p <= 65536) return (a * b) % p; let r = 0; while (b) { if (b & 1) { r += a; if (r >= p) r -= p; } a += a; if (a >= p) a -= p; b >>>= 1; } return r; };
const gf_inv = (a, p) => { let r = 1, e = p - 2; while (e > 0) { if (e & 1) r = gf_mul(r, a, p); a = gf_mul(a, a, p); e >>>= 1; } return r; };
"""

    nan, compare = CLike.nan, CLike.compare

    def let(self, t, v, e):
        return f"const {v} = {e};"

    def var(self, t, v, e):
        return f"let {v} = {e};"

    def cond(self, c, a, b):
        return f"(({c}) ? ({a}) : ({b}))"

    def convert(self, t, e):
        return {"f32": f"Math.fround({e})", "f64": f"({e})", "i32": f"(Math.trunc({e}) | 0)", "u32": f"(Math.trunc({e}) >>> 0)"}[t]

    def literal(self, d, v):
        return f"({float(v)!r})" if d.kind == "float" else f"({int(v)})"

    def norm(self, d, e):
        if d.name == "f32":
            return f"Math.fround({e})"
        if d.kind == "int":
            return f"(({e}) | 0)"
        if d.kind in ("uint", "gf", "bool"):
            return f"(({e}) >>> 0)"
        return e

    def imul(self, a, b):
        return f"Math.imul({a}, {b})"

    def idiv(self, a, b):
        return f"Math.floor({a} / {b})"

    def math(self, op, d, x):
        return self.norm(d, f"Math.{op}({x})")

    def forloop(self, v, lo, hi):
        return f"for (let {v} = {lo}; {v} < {hi}; {v}++) {{"

    def kernel(self, name, reads, out, size, body, relaxed):
        b = "".join(f"const b{i} = B[{i}];\n" for i in range(len(reads)))
        return f"{b}const out = B[{len(reads)}];\nfor (let gid = lo; gid < hi; gid++) {{\n{body}}}\n"


DIALECTS = {d.name: d for d in (CLike(), MetalDialect(), CudaDialect(), WgslDialect(), JsDialect())}


# ---------------------------------------------------------------- one kernel body


class _Body:
    """Emits scalar code for a tree of nodes at an index. Memoized by scope."""

    def __init__(self, lw: "_Lowering", root_shape):
        self.lw, self.D = lw, lw.D
        self.lines: list[str] = []
        self.scopes: list[dict] = [{}]
        self.reads: list[int] = []
        self.count = 0
        self.indent = "  "
        self.flat_of: dict = {}  # (index tuple, shape) -> the flat index it came from
        self.root_idx = self.unflatten("gid", tuple(root_shape))

    def emit(self, s: str):
        self.lines.append(self.indent + s)

    def open(self, s: str):
        self.emit(s)
        self.indent += "  "
        self.scopes.append({})

    def close(self, s: str = "}"):
        self.indent = self.indent[:-2]
        self.scopes.pop()
        self.emit(s)

    def fresh(self, prefix="v") -> str:
        self.count += 1
        return f"{prefix}_{self.count}"  # `i32` would hide a WGSL type

    def bind(self, t: str, e: str, prefix="v") -> str:
        for s in self.scopes:
            if (t, e) in s:
                return s[t, e]
        v = self.fresh(prefix)
        self.emit(self.D.let(t, v, e))
        self.scopes[-1][t, e] = v
        return v

    # index arithmetic: ints fold, everything else is a u32 name
    def ix(self, e) -> int | str:
        return e if isinstance(e, int) else self.bind(self.D.index_t, e, "i")

    def s(self, i) -> str:
        return f"{i}{'' if self.D.name == 'js' else 'u'}" if isinstance(i, int) else i

    def iadd(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a + b
        return b if a == 0 else a if b == 0 else self.ix(f"{self.s(a)} + {self.s(b)}")

    def imul(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a * b
        return 0 if 0 in (a, b) else a if b == 1 else b if a == 1 else self.ix(f"{self.s(a)} * {self.s(b)}")

    def idiv(self, a, b: int):
        return a // b if isinstance(a, int) else a if b == 1 else self.ix(self.D.idiv(a, self.s(b)))

    def imod(self, a, b: int):
        return a % b if isinstance(a, int) else 0 if b == 1 else self.ix(f"{a} % {self.s(b)}")

    def flatten(self, idx, shape):
        if (known := self.flat_of.get((tuple(idx), tuple(shape)))) is not None:
            return known
        out = 0
        for i, n in zip(idx, shape):
            out = self.iadd(self.imul(out, n), i if n > 1 else 0)
        return out

    def unflatten(self, flat, shape):
        out, big = [], [k for k, n in enumerate(shape) if n > 1]
        stride = math.prod(shape)
        for k, n in enumerate(shape):
            stride //= n
            if n == 1:
                out.append(0)
            else:
                q = self.idiv(flat, stride)
                out.append(q if k == big[0] else self.imod(q, n))
        if big:
            self.flat_of[tuple(out), tuple(shape)] = flat
        return tuple(out)

    def buffer(self, b: int) -> str:
        if b not in self.reads:
            self.reads.append(b)
        return f"b{self.reads.index(b)}"

    # -- values

    def value(self, n: Node, idx: tuple) -> str:
        key = (n.hash, idx)
        for s in self.scopes:
            if key in s:
                return s[key]
        v = self._value(n, idx)
        self.scopes[-1][key] = v
        return v

    def _value(self, n: Node, idx) -> str:
        D, op, d = self.D, n.op, n.dtype
        if n.hash in self.lw.place:
            b = self.buffer(self.lw.place[n.hash])
            return self.bind(D.type(d), D.load(d, b, self.s(self.flatten(idx, n.shape))))
        if op == "const":
            if n.size == 1 and np.isfinite(n.data).all():
                return D.literal(d, n.data.reshape(-1)[0])
            b = self.buffer(self.lw.constant(n))
            return self.bind(D.type(d), D.load(d, b, self.s(self.flatten(idx, n.shape))))
        if op == "broadcast":
            a = n.args[0]
            tail = idx[len(idx) - a.ndim:]
            return self.value(a, tuple(0 if s == 1 else i for i, s in zip(tail, a.shape)))
        if op == "reshape":
            a = n.args[0]
            return self.value(a, self.unflatten(self.flatten(idx, n.shape), a.shape))
        if op == "transpose":
            src: list = [0] * n.ndim
            for i, p in zip(idx, n.attr("perm")):
                src[p] = i
            return self.value(n.args[0], tuple(src))
        if op == "roll":
            ax = n.attr("axis")
            m = n.shape[ax]
            i = self.imod(self.iadd(idx[ax], m - n.attr("shift")), m)
            return self.value(n.args[0], idx[:ax] + (i,) + idx[ax + 1:])
        if op == "slice":
            return self.value(n.args[0], tuple(self.iadd(self.imul(i, st), s) for i, s, st in zip(idx, n.attr("starts"), n.attr("steps"))))
        if op == "concat":
            ax = n.attr("axis")
            out, at = self.fresh("c"), 0
            self.emit(D.var(D.type(d), out, D.literal(d, 0)))
            for k, a in enumerate(n.args):
                m = a.shape[ax]
                last = k == len(n.args) - 1
                cond = "" if last else f"if ({self.s(idx[ax])} < {self.s(at + m)}) "
                self.open(f"{'else ' if k else ''}{cond}{{")
                i = idx[ax] - at if isinstance(idx[ax], int) else (idx[ax] if at == 0 else self.ix(f"{idx[ax]} - {self.s(at)}"))
                self.emit(f"{out} = {self.value(a, idx[:ax] + (i,) + idx[ax + 1:])};")
                self.close()
                at += m
            return out
        if op == "take":
            a, i = n.args
            ax, m = n.attr("axis"), n.args[0].shape[n.attr("axis")]
            j = self.value(i, idx[ax:ax + i.ndim])
            lo, hi = D.literal(i32, 0), D.literal(i32, m - 1)
            j = D.cond(f"{j} < {lo}", lo, D.cond(f"{j} > {hi}", hi, j))
            j = self.bind(D.index_t, D.convert(D.index_t, j), "i")
            return self.value(a, idx[:ax] + (j,) + idx[ax + i.ndim:])
        if op in ELEMENTWISE:
            args = [self.value(a, idx) for a in n.args]
            return self.bind(D.type(d), self.scalar(op, n.args[0].dtype, d, args, n))
        raise AssertionError(f"{op} should have been given a buffer")

    def scalar(self, op: str, s: DType, d: DType, a: list[str], n: Node | None = None) -> str:
        """`op` on carrier `s` (operands) giving `d`."""
        D = self.D
        if op == "select":
            return D.cond(f"{a[0]} != {D.literal(u1, 0)}", a[1], a[2])
        if op == "cast":
            return self.cast(s, d, a[0])
        if op in ("eq", "lt"):
            return D.cond(D.compare(s, "==" if op == "eq" else "<", a[0], a[1]), D.literal(u1, 1), D.literal(u1, 0))
        if op in ("min", "max"):
            second = D.compare(s, "<", *(a[::-1] if op == "min" else a))
            if s.kind == "float":  # NaN wins, whichever side it is on
                second = f"{second} || {D.nan(a[1])}"
            return D.cond(second, a[1], a[0])
        if s.kind == "gf":
            p = D.literal(s, s.param)
            if op == "add":
                t = self.bind(D.type(d), D.norm(d, f"{a[0]} + {a[1]}"))
                if D.name == "c":  # branch-free: clang's loop analysis is exponential in chained selects
                    return f"{t} - ({p} & (0u - (uint)({t} >= {p})))"
                return D.cond(f"{t} >= {p}", f"{t} - {p}", t)
            if op == "sub":
                return D.cond(f"{a[0]} >= {a[1]}", f"{a[0]} - {a[1]}", f"{a[0]} + ({p} - {a[1]})")
            if op == "neg":
                return D.cond(f"{a[0]} == {D.literal(s, 0)}", a[0], f"{p} - {a[0]}")
            return f"gf_mul({a[0]}, {a[1]}, {p})" if op == "mul" else f"gf_inv({a[0]}, {p})"
        if s.kind == "fixed" and op in ("add", "sub", "mul", "neg", "abs"):
            w = D.wide
            e = {"add": lambda: f"({w}){a[0]} + {a[1]}", "sub": lambda: f"({w}){a[0]} - {a[1]}",
                 "mul": lambda: f"(({w}){a[0]} * {a[1]}) >> {s.param}", "neg": lambda: f"-({w}){a[0]}",
                 "abs": lambda: D.cond(f"{a[0]} < 0", f"-({w}){a[0]}", f"({w}){a[0]}")}[op]()
            return f"q_wrap({e}, {64 - s.bits}u)"
        if op in UNARY_REAL:
            return D.math(op, d, a[0])
        if d.kind == "int" and D.name in ("metal", "cuda") and op in ("add", "sub", "mul", "neg", "abs", "shl"):
            # Signed overflow is undefined there, and compilers use that. Unsigned wraps.
            t, u = D.type(d), D.uwide if d.bits == 64 else "uint"
            x = [f"({u}){v}" for v in a]
            e = {"add": lambda: f"{x[0]} + {x[1]}", "sub": lambda: f"{x[0]} - {x[1]}", "mul": lambda: f"{x[0]} * {x[1]}", "neg": lambda: f"({u})0 - {x[0]}",
                 "abs": lambda: D.cond(f"{a[0]} < {D.literal(d, 0)}", f"({u})0 - {x[0]}", x[0]), "shl": lambda: f"{x[0]} << {self.s(n.attr('n'))}"}[op]()
            return f"({t})({e})"
        if op == "neg":
            return D.norm(d, f"-{a[0]}")
        if op == "abs":
            return D.norm(d, D.cond(f"{a[0]} < {D.literal(d, 0)}", f"-{a[0]}", a[0]) if d.kind == "int" else self.fabs(d, a[0]))
        if op == "not":
            return D.norm(d, f"{a[0]} ^ {D.literal(d, 1)}" if d.kind == "bool" else f"~{a[0]}")
        if op in ("shl", "shr"):
            k = n.attr("n")
            sym = "<<" if op == "shl" else (">>>" if D.name == "js" and d.kind == "uint" else ">>")
            return D.norm(d, f"{a[0]} {sym} {self.s(k)}")
        if op == "mul" and d.kind in ("int", "uint"):
            return D.norm(d, D.imul(a[0], a[1]))
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/", "and": "&", "or": "|", "xor": "^"}[op]
        return D.norm(d, f"{a[0]} {sym} {a[1]}")

    def fabs(self, d, x):
        if self.D.name in ("metal", "wgsl"):
            return f"abs({x})"
        return f"Math.abs({x})" if self.D.name == "js" else self.D.math("fabs", d, x)

    def cast(self, s: DType, d: DType, x: str) -> str:
        D = self.D
        t = D.type(d)
        if d.kind == "bool":
            some = f"{x} != {D.literal(s, 0)}" + (f" || {D.nan(x)}" if s.kind == "float" else "")
            return D.cond(some, D.literal(u1, 1), D.literal(u1, 0))
        if d.kind == "gf":
            if s.kind != "int":
                return D.convert(t, f"{x} % {D.literal(DType('uint', 64) if s.bits == 64 else d, d.param)}")
            p = D.literal(i32, d.param)
            r = self.bind(D.type(i32), f"{x} % {p}")
            return D.convert(t, D.cond(f"{r} < {D.literal(i32, 0)}", f"{r} + {p}", r))
        if s.kind == "fixed":
            w, k = D.wide, s.param
            if d.kind == "float":
                return f"({t})((double){x} / {float(1 << k)!r})" if D.name != "metal" else f"({t})(ldexp((float){x}, {-k}))"
            if d.kind == "fixed":
                e = f"({w}){x} << {d.param - k}" if d.param >= k else f"({w}){x} >> {k - d.param}"
                return f"q_wrap({e}, {64 - d.bits}u)"
            return f"({t})({x} < 0 ? -((-({w}){x}) >> {k}) : ({w}){x} >> {k})"
        if d.kind == "fixed":
            if s.kind == "float":
                r = f64 if s == f64 else f32
                return self.saturate(r, d, self.bind(D.type(r), f"floor({x} * {D.literal(r, 1 << d.param)})"))
            e = f"({D.wide})(({D.uwide}){x} * {1 << d.param}u)"
            return f"q_wrap({e}, {64 - d.bits}u)"
        if s.kind == "float" and d.kind in ("int", "uint"):
            if s.name == "f16":  # its own range stops short of the limits below
                s, x = f32, self.bind(D.type(f32), D.convert(D.type(f32), x))
            return self.saturate(s, d, x)
        return D.convert(t, x)

    def saturate(self, s: DType, d: DType, x: str) -> str:
        """Real `x` to the nearest word of `d`, toward zero; NaN to 0."""
        D, n = self.D, d.bits - (d.kind != "uint")
        lo = -(2**n) if d.kind != "uint" else 0
        e = D.cond(D.nan(x), D.literal(d, 0), D.convert(D.type(d), x))
        e = D.cond(f"{x} <= {D.literal(s, lo)}", D.literal(d, lo), e)
        return D.cond(f"{x} >= {D.literal(s, 2**n)}", D.literal(d, 2**n - 1), e)

    def finish(self, d: DType, v: str) -> str:
        self.emit(self.D.store(d, "gid", v))
        return "".join(x + "\n" for x in self.lines)


# ---------------------------------------------------------------- graph -> program

CHUNK = 1024


class _Lowering:
    def __init__(self, D: CLike, buffers: list[Buffer], names: list[int]):
        self.D, self.buffers, self.names = D, buffers, names
        self.place: dict[str, int] = {}
        self.steps: list = []

    def new(self, d: DType, size: int, **k) -> int:
        self.buffers.append(Buffer(d, size, **k))
        return len(self.buffers) - 1

    def constant(self, n: Node) -> int:
        if n.hash not in self.place:
            self.place[n.hash] = self.new(n.dtype, n.size, init=n.data.reshape(-1))
        return self.place[n.hash]

    def run(self, g: Graph, inputs: list[int]) -> list[int]:
        for d in g.dtypes:
            if not self.D.supports(d):
                raise Unsupported(f"{self.D.name} kernels cannot hold {d}")
        for n in g.nodes:
            if n.op == "input":
                self.place[n.hash] = inputs[n.attr("index")]
        users: dict[str, list[Node]] = {}
        for n in g.nodes:
            for a in n.args:
                users.setdefault(a.hash, []).append(n)
        outs = {o.hash for o in g.outputs}
        for n in g.nodes:
            if n.hash in self.place or n.op == "const":
                continue
            us = users.get(n.hash, [])
            shared = len(us) > 1 and any(u.op not in ELEMENTWISE for u in us)
            if n.op == "loop":
                self.loop(n)
            elif n.op == "proj":
                pass  # placed by its loop
            elif n.op == "contract":
                self.contract(n)
            elif n.op == "reduce":
                self.reduce(n)
            elif n.op in ("argmin", "argmax"):
                self.arg(n)
            elif n.hash in outs or (n.op not in VIEWS and (shared or any(u.op in ("contract", "loop", "take") for u in us))):
                self.materialize(n)
            elif n.op in VIEWS and any(u.op == "loop" for u in us):
                self.materialize(n)
        return [self.materialize(o) for o in g.outputs]

    def add(self, b: _Body, d: DType, size: int, v: str, relaxed=False) -> int:
        body = b.finish(d, v)
        out = self.new(d, size)
        self.names[0] += 1
        name = f"k{self.names[0]}"
        src = self.D.kernel(name, [self.buffers[r].dtype for r in b.reads], d, size, body, relaxed)
        self.steps.append(Kernel(name, src, list(b.reads), out, size))
        return out

    def guard(self, build, roots: list[Node]) -> int:
        """Build a kernel; if it reads too many buffers, spill a subtree first."""
        while True:
            before = len(self.buffers), dict(self.place)
            b, args = build()
            if len(b.reads) + 1 <= self.D.max_buffers:
                return self.add(b, *args)
            del self.buffers[before[0]:]
            self.place = before[1]
            self.spill(roots)

    def spill(self, roots: list[Node]):
        leaves: dict[str, frozenset] = {}
        best: tuple[int, Node] | None = None
        from .ir import topo

        for n in topo(roots):
            if n.hash in self.place or (n.op == "const" and (n.size > 1 or not np.isfinite(n.data).all())):
                leaves[n.hash] = frozenset([n.hash])
                continue
            got = frozenset().union(*[leaves[a.hash] for a in n.args]) if n.args else frozenset()
            leaves[n.hash] = got
            if n.op in ELEMENTWISE | {"concat"} and 2 <= len(got) < self.D.max_buffers and (best is None or len(got) > best[0]):
                best = (len(got), n)
        if best is None:
            raise Unsupported(f"{self.D.name}: one operation reads more than {self.D.max_buffers - 1} buffers")
        self.materialize(best[1])

    def materialize(self, n: Node) -> int:
        if n.op == "const":
            return self.constant(n)
        if n.hash in self.place:
            return self.place[n.hash]

        def build():
            b = _Body(self, n.shape)
            return b, (n.dtype, n.size, b.value(n, b.root_idx))

        self.place[n.hash] = out = self.guard(build, [n])
        return out

    def combine(self, b: _Body, n: Node, op: str, first, rest, lo, hi) -> str:
        """Fold `rest(i)` for i in (lo, hi) onto `first`, seeded by a real term
        so that no carrier needs an identity element."""
        D, d = self.D, n.dtype
        acc, r = b.fresh("a"), b.fresh("r")
        if d.kind == "gf" and op == "add" and D.name in ("c", "metal", "cuda"):
            # Under 2^32 terms below 2^31 each: no reduction until the end.
            b.emit(f"{D.uwide} {acc} = {first};")
            b.open(D.forloop(r, lo, hi))
            b.emit(f"{acc} += {rest(r)};")
            b.close()
            return f"(uint)({acc} % {d.param}u)"
        b.emit(D.var(D.type(d), acc, first))
        b.open(D.forloop(r, lo, hi))
        x = rest(r)
        b.emit(f"{acc} = {b.scalar(op, d, d, [acc, x])};")
        b.close()
        return acc

    def reduce(self, n: Node):
        a, axes, op, D = n.args[0], n.attr("axes"), n.attr("reducer"), self.D
        keep = [i for i in range(a.ndim) if i not in axes]
        rshape = [a.shape[i] for i in axes]
        R = math.prod(rshape)
        L = max(CHUNK, math.isqrt(R)) if R > 2 * CHUNK else R
        C = -(-R // L)
        relaxed = n.dtype.kind == "float"

        def build():
            b = _Body(self, (n.size, C) if C > 1 else n.shape)
            if C > 1:
                o, c = b.root_idx if n.size > 1 else (0, b.root_idx[1])
                oidx = b.unflatten(o, n.shape)
            else:
                oidx, c = b.root_idx, 0

            def at(r):
                full: list = [0] * a.ndim
                for k, i in zip(keep, oidx):
                    full[k] = i
                for k, i in zip(axes, b.unflatten(r, rshape)):
                    full[k] = i
                return b.value(a, tuple(full))

            lo = b.imul(c, L)
            hi = b.s(R)
            if C > 1:
                end = b.iadd(lo, L)
                hi = b.bind(D.index_t, D.cond(f"{b.s(end)} < {b.s(R)}", b.s(end), b.s(R)), "i")
            v = self.combine(b, n, op, at(lo), at, b.s(b.iadd(lo, 1)), hi)
            return b, (n.dtype, n.size * C, v, relaxed)

        part = self.guard(build, [a])
        if C > 1:
            b = _Body(self, (n.size,))
            base = b.imul("gid" if n.size > 1 else 0, C)
            name = b.buffer(part)
            at = lambda r: b.bind(D.type(n.dtype), D.load(n.dtype, name, b.s(b.iadd(base, r))))  # noqa: E731
            v = self.combine(b, n, op, at(0), at, b.s(1), b.s(C))
            part = self.add(b, n.dtype, n.size, v, relaxed)
        self.place[n.hash] = part

    def contract(self, n: Node):
        A, B = n.args
        D, d, K = self.D, n.dtype, A.shape[1]
        plus, times = SEMIRINGS[n.attr("semiring")]
        rhs = transpose(B)
        if D.transpose_rhs and B.shape[1] > 1:
            self.materialize(rhs)

        def build():
            b = _Body(self, n.shape)
            i, j = b.root_idx
            term = lambda k: b.bind(D.type(d), b.scalar(times, d, d, [b.value(A, (i, k)), b.value(rhs, (j, k))]))  # noqa: E731
            if d.kind == "gf" and D.name in ("c", "metal", "cuda"):
                # Products are below 2^62: accumulate unreduced, folding back
                # by a multiple of p, and take one remainder at the end.
                w, acc, k = D.uwide, b.fresh("a"), b.fresh("r")
                M = (2**63 // d.param) * d.param
                b.emit(f"{w} {acc} = 0;")
                b.open(D.forloop(k, 0, b.s(K)))
                b.emit(f"{acc} += ({w}){b.value(A, (i, k))} * {b.value(rhs, (j, k))};")
                b.emit(f"if ({acc} >= {D.literal(DType('uint', 64), M)}) {acc} -= {D.literal(DType('uint', 64), M)};")
                b.close()
                return b, (d, n.size, f"(uint)({acc} % {d.param}u)")
            return b, (d, n.size, self.combine(b, n, plus, term(0), term, b.s(1), b.s(K)), d.kind == "float")

        self.place[n.hash] = self.guard(build, [A, rhs])

    def arg(self, n: Node):
        a, ax, D = n.args[0], n.attr("axis"), self.D

        def build():
            b = _Body(self, n.shape)
            at = lambda r: b.value(a, b.root_idx[:ax] + (r,) + b.root_idx[ax:])  # noqa: E731
            best, where, r = b.fresh("a"), b.fresh("w"), b.fresh("r")
            b.emit(D.var(D.type(a.dtype), best, at(0)))
            b.emit(D.var(D.type(i32), where, D.literal(i32, 0)))
            b.open(D.forloop(r, b.s(1), b.s(a.shape[ax])))
            x = at(r)
            better = D.compare(a.dtype, "<", *((x, best) if n.op == "argmin" else (best, x)))
            if a.dtype.kind == "float":  # the first NaN is the answer, as in numpy
                better = f"{better} || ({D.nan(x)} && !{D.nan(best)})"
            b.emit(f"if ({better}) {{ {best} = {x}; {where} = {D.convert(D.type(i32), r)}; }}")
            b.close()
            return b, (i32, n.size, where)

        self.place[n.hash] = self.guard(build, [a])

    def loop(self, n: Node):
        k = n.attr("carry")
        state = [self.copy(a) for a in n.args[:k]]  # the runner overwrites these
        caps = [self.materialize(a) for a in n.args[k:]]
        t = self.new(i32, 1)
        inner = _Lowering(self.D, self.buffers, self.names)
        outs = inner.run(n.body, [t, *state, *caps])
        fixed, swaps = {t, *state, *caps}, []
        for s, o, node in zip(state, outs, n.body.outputs):
            if o in fixed or self.buffers[o].init is not None:
                o = inner.copy(node)
            fixed.add(o)
            swaps.append((s, o))
        self.steps.append(Loop(n.attr("steps"), inner.steps, t, swaps))
        from .ir import _mk

        for j, (a, s) in enumerate(zip(n.args[:k], state)):
            self.place[_mk("proj", (n,), a.dtype, a.shape, index=j).hash] = s

    def copy(self, n: Node) -> int:
        self.materialize(n)
        b = _Body(self, (n.size,))
        src = self.place[n.hash]
        v = b.bind(self.D.type(n.dtype), self.D.load(n.dtype, b.buffer(src), "gid"))
        return self.add(b, n.dtype, n.size, v)


def lower(g: Graph, dialect: str) -> Program:
    D = DIALECTS[dialect]
    buffers: list[Buffer] = []
    lw = _Lowering(D, buffers, [0])
    inputs = [lw.new(d, math.prod(s), input=i) for i, (d, s) in enumerate(g.inputs)]
    outs = lw.run(g, inputs)
    return Program(D.name, D.header + D.helpers(), buffers, lw.steps, [(b, o.shape) for b, o in zip(outs, g.outputs)])
