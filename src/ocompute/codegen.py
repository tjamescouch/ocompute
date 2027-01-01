"""The closed kernel emitter: one lowering, five dialects.

`lower(graph, dialect)` turns an IR graph into a `Program`: a list of buffers
and an ordered list of steps, each a data-parallel kernel over a flat index or
a structured loop of steps. Every backend runs the same `Program` shape; only
the kernel text differs. No other module emits kernel source.
"""
from __future__ import annotations

import collections
import itertools
import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import ir
from .ir import ELEMENTWISE, SEMIRINGS, UNARY_REAL, VIEWS, DType, Graph, IRError, Node, f16, f32, f64, i32, transpose, u1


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
    more: list[int] = field(default_factory=list)  # further outputs, in C and CUDA only
    work: int = 0  # terms visited, when that is more than `size`
    grain: int = 1  # a range handed to one thread starts and ends on a multiple of this
    units: dict[int, int] = field(default_factory=dict)  # read -> u: element i reads only inside its own block of u
    relaxed: bool = False  # a float sum, whose terms may be fused and regrouped
    threads: int = 0  # how many to start, when that is not `size`: whole blocks of SIDE by SIDE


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

    @property
    def bytes(self) -> int:
        return sum(b.size * b.dtype.storage.itemsize for b in self.buffers)

    def kernels(self):
        def walk(steps):
            for s in steps:
                if isinstance(s, Loop):
                    yield from walk(s.body)
                else:
                    yield s
        return list(walk(self.steps))


# ---------------------------------------------------------------- dialects

# exp and log for f32 without branches or calls, so that loops over them vectorize and an
# element's answer does not depend on where in the array it is. Within 1 ulp or so of the
# truth, over every f32 (tests/test_backends.py). After Cephes and fdlibm.
#
# `Team` lets threads that all run the same `run` share each kernel. Whoever arrives takes the
# next chunk of the current phase; one that comes late finds the past phases done and skips
# them. No thread is ever waited for unless it holds a chunk, so the caller alone can finish.
# The host may set `held` while they run: 1 makes every thread sleep before its next chunk or
# 256 turns, 0 lets them go on, and 2 makes them all leave with the work unfinished.
_C_RUNTIME = """
int sched_yield(void);
int usleep(unsigned int);
typedef union { float f; int i; } oc_bits;
static inline float oc_expf(float x) {
  x = x > 89.0f ? 89.0f : x;
  x = x < -104.5f ? -104.5f : x;
  oc_bits z = {x * 1.44269504088896341f + 12582912.0f}, a, b;
  int n = z.i - 0x4b400000, h = n >> 1;
  float k = z.f - 12582912.0f, r = x - k * 0.693359375f - k * -2.12194440e-4f;
  float y = ((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r + 4.1665795894e-2f) * r + 1.6666665459e-1f) * r + 5.0000001201e-1f;
  y = r * r * y + r + 1.0f;
  a.i = (h + 127) << 23;
  b.i = (n - h + 127) << 23;
  return y * a.f * b.f;
}
static inline float oc_logf(float x) {
  int tiny = x < 1.17549435e-38f;
  oc_bits u = {tiny ? x * 33554432.0f : x};
  int i = u.i + (0x3f800000 - 0x3f3504f3);
  float k = (float)((i >> 23) - 127 - (tiny ? 25 : 0));
  u.i = (i & 0x7fffff) + 0x3f3504f3;
  float f = u.f - 1.0f, s = f / (2.0f + f), z = s * s, w = z * z, h = 0.5f * f * f;
  float r = z * (0.66666662693f + w * 0.28498786688f) + w * (0.40000972152f + w * 0.24279078841f);
  r = s * (h + r) + k * 9.0580006145e-06f - h + f + k * 6.9313812256e-01f;
  r = x == 0.0f ? -INFINITY : r;
  r = x < 0.0f ? NAN : r;
  return x < INFINITY ? r : x;
}
typedef struct { _Atomic ulong now; char apart[120]; _Atomic long done; char rest[56]; _Atomic long held; } Team;  // now: phase << 32 | next chunk
static inline int oc_quit(Team* t) {
  long h;
  while ((h = atomic_load_explicit(&t->held, memory_order_relaxed)) == 1) usleep(5000);
  return h == 2;
}
static inline long oc_take(Team* t, ulong phase, long chunks) {
  ulong x = atomic_load_explicit(&t->now, memory_order_acquire);
  while (x >> 32 == phase && (long)(x & 0xffffffffu) < chunks) {
    if (oc_quit(t)) return -1;
    if (atomic_compare_exchange_weak_explicit(&t->now, &x, x + 1, memory_order_acq_rel, memory_order_acquire)) return (long)(x & 0xffffffffu);
  }
  return -1;
}
static inline void oc_gave(Team* t, ulong phase, long chunks) {
  if (atomic_fetch_add_explicit(&t->done, 1, memory_order_acq_rel) + 1 < chunks) return;
  atomic_store_explicit(&t->done, 0, memory_order_relaxed);
  atomic_store_explicit(&t->now, (phase + 1) << 32, memory_order_release);
}
static inline int oc_join(Team* t, ulong phase) {
  for (int k = 0; atomic_load_explicit(&t->now, memory_order_acquire) >> 32 == phase; ++k) {
    long h = atomic_load_explicit(&t->held, memory_order_relaxed);
    if (h == 2) return 1;
    if (h) usleep(5000);
    else if (k > 4000) sched_yield();
  }
  return atomic_load_explicit(&t->held, memory_order_relaxed) == 2;
}
"""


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
#include <string.h>
#include <math.h>
#include <stdatomic.h>
typedef unsigned int uint; typedef uint64_t ulong; typedef unsigned char uchar;
""" + _C_RUNTIME
    nested = True  # a kernel is a loop over rows, not one flat index
    many = True  # a kernel may have more than one output
    # The most terms that one thread adds up, taken from all along the sum, so that threads which run
    # together read what lies together. 0: neighbouring terms, about as many as there are such threads.
    fan = 0
    tile = None  # for cards: how to cut up a matrix product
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
    # Signed and as wide as a pointer, or the vectorizer must allow for an index that wraps.
    index_t, index_suffix = "long", ""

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
        if self.nested and d.name == "f32" and op in ("exp", "log"):
            return f"oc_{op}f({x})"
        return self.mathfn[d.name].format(op, x)

    def forloop(self, v, lo, hi, by=1):
        return f"for ({self.index_t} {v} = {lo}; {v} < {hi}; {f'{v} += {by}{self.index_suffix}' if by > 1 else f'++{v}'}) {{"

    def kernel(self, name, reads: list[DType], outs: list[DType], size, body, relaxed, lanes=1) -> str:
        # `restrict` counts on parameters only, so the work is in a function of its own.
        args = [f"const {self.storage(d)}* restrict b{i}" for i, d in enumerate(reads)]
        args += [f"{self.storage(d)}* restrict out{i or ''}" for i, d in enumerate(outs)]
        pass_ = [f"B[{i}]" if lanes == 1 or i < len(reads) else f"({self.storage(outs[0])}*)B[{len(reads)}] + {(i - len(reads)) * size}" for i in range(len(args))]
        pragma = "  #pragma clang fp reassociate(on) contract(fast)\n" if relaxed else ""
        return (f"static void {name}_({', '.join(args)}, long lo, long hi) {{\n{pragma}{body}}}\n"
                f"static void {name}(void** B, long lo, long hi) {{ {name}_({', '.join(pass_)}, lo, hi); }}\n")


class MetalDialect(CLike):
    name = "metal"
    nested = many = False
    index_t, index_suffix = "uint", "u"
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


# f16 for CUDA, whose compiler knows it only through a header of the CUDA toolkit, which CuPy
# does not need and may not find. Arithmetic is in f32, and each result is rounded to f16 when it
# is stored in a variable: for + - * / and sqrt that is the correctly rounded f16 answer.
_CUDA_HALF = """
#ifndef OC_TO_HALF
#define OC_TO_HALF(h, x) asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x))
#define OC_TO_HALF_D(h, x) asm("cvt.rn.f16.f64 %0, %1;" : "=h"(h) : "d"(x))
#define OC_FROM_HALF(x, h) asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h))
#endif
struct half {
  unsigned short bits;
  half() = default;
  __device__ half(float x) { OC_TO_HALF(bits, x); }
  __device__ half(double x) { OC_TO_HALF_D(bits, x); }
  __device__ half(int x) : half((float)x) {}
  __device__ half(uint x) : half((float)x) {}
  __device__ half(long long x) : half((float)x) {}
  __device__ half(oc_ulong x) : half((float)x) {}
  __device__ operator float() const { float x; OC_FROM_HALF(x, bits); return x; }
};
"""


class CudaDialect(CLike):
    name = "cuda"
    nested = False
    fan = 512
    index_t, index_suffix = "uint", "u"
    max_buffers = 64
    transpose_rhs = False
    types = {**CLike.types, "f16": "half", "i64": "long long"}
    mathfn = {**CLike.mathfn, "f16": "half({}f((float)({})))"}
    wide = "long long"
    uwide = "unsigned long long"
    long_suffix = "ll"
    fn = "__device__ inline "
    vectors = ("float", "double", "int", "uint")  # with float2, float4 and so on
    # A host's own headers may already have `ulong` as another 64-bit type.
    header = ("typedef unsigned int uint; typedef unsigned long long oc_ulong; typedef unsigned char uchar;\n"
              "#define ulong oc_ulong\n") + _CUDA_HALF

    def literal(self, d, v):
        if d.name == "f16":
            return f"half({float(v)!r}f)"
        return f"{int(v)}ull" if d.name == "u64" else super().literal(d, v)

    def tile(self, d, plus, size):
        """For a matrix product with `size` elements: the rows and columns that one thread keeps, and how many
        terms are fetched at a time. As measured on a Tesla T4."""
        if plus != "add" or d.bits != 32 or d.kind not in ("float", "int", "uint"):
            return 4, 2, 16
        return (4, 4, 16) if size < 1 << 20 else (8, 8, 8) if size < 1 << 24 else (16, 8, 8)

    def unit(self, plus, d):
        """What a fold may start from: `plus` of it and any x is x."""
        if d.kind == "float":
            inf = f"{self.type(d)}({'1.0/0.0' if d.bits == 64 else '1.0f/0.0f'})"
            return {"add": self.literal(d, -0.0), "min": inf, "max": f"-{inf}"}[plus]
        sign = d.kind in ("int", "fixed")
        return self.literal(d, {"min": 2 ** (d.bits - sign) - 1, "max": -(2 ** (d.bits - 1)) if sign else 0}.get(plus, 0))

    def kernel(self, name, reads, outs, size, body, relaxed, lanes=1):
        args = [f"const {self.storage(d)}* b{i}" for i, d in enumerate(reads)]
        args += [f"{self.storage(d)}* out{i or ''}" for i, d in enumerate(outs[:1] if lanes > 1 else outs)]
        lane = "".join(f"  {self.storage(outs[0])}* out{i} = out + {i * size}u;\n" for i in range(1, lanes))
        return (f'extern "C" __global__ void {name}({", ".join(args)}) {{\n'
                f"  uint gid = blockIdx.x * blockDim.x + threadIdx.x;\n  if (gid >= {size}u) return;\n{lane}{body}}}\n")


class WgslDialect(CLike):
    name = "wgsl"
    max_buffers = 8
    types = {"f32": "f32", "i32": "i32", "u32": "u32", "u1": "u32"}
    transpose_rhs = False
    nested = many = False
    index_t, index_suffix = "u32", "u"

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
    index_suffix = ""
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
        self.units: dict[int, int] = {}  # see Kernel.units
        self.row = 0  # length of the innermost axis when the kernel is a loop over rows
        self.near: dict[str, int] = {}  # index -> c, where the index is (col + c) mod row
        self.turns: dict[int, str] = {}  # c -> what to add to col for that, fixed within a segment
        self.root_shape = tuple(root_shape or ())
        self.root_idx = self.unflatten("gid", self.root_shape)
        if self.D.nested and (big := [k for k, n in enumerate(self.root_shape) if n > 1]):
            self.row, self.col = self.root_shape[big[-1]], self.root_idx[big[-1]]
            self.near[self.col] = 0
            self.head = [x for x in self.lines if f" {self.col} = " not in x]
            self.lines = []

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
        return f"{i}{self.D.index_suffix}" if isinstance(i, int) else i

    def iadd(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a + b
        if a == 0 or b == 0:
            return b if a == 0 else a
        v = self.ix(f"{self.s(a)} + {self.s(b)}")
        if a in self.near and isinstance(b, int):
            self.near[v] = self.near[a] + b
        return v

    def imul(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a * b
        return 0 if 0 in (a, b) else a if b == 1 else b if a == 1 else self.ix(f"{self.s(a)} * {self.s(b)}")

    def idiv(self, a, b: int):
        return a // b if isinstance(a, int) else a if b == 1 else self.ix(self.D.idiv(a, self.s(b)))

    def imod(self, a, b: int):
        if b == self.row and a in self.near:  # no remainder: the row is cut where this one would wrap
            if not (c := self.near[a] % b):
                return self.col
            if c not in self.turns:
                self.turns[c] = self.fresh("o")
            v = self.ix(f"{self.col} + {self.turns[c]}")
            self.near[v] = c
            return v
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

    def touch(self, b: int, n: Node, idx, at):
        """Record how far from its own place an element reads buffer `b`."""
        u, p = n.size, 0
        if at == "gid":
            u = 1
        elif n.size == math.prod(self.root_shape):
            while p < min(n.ndim, len(self.root_shape)) and (idx[p], n.shape[p]) == (self.root_idx[p], self.root_shape[p]):
                p += 1
            u = math.prod(n.shape[p:])
        self.units[b] = max(u, self.units.get(b, 1))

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
            b, at = self.buffer(self.lw.place[n.hash]), self.flatten(idx, n.shape)
            self.touch(self.lw.place[n.hash], n, idx, at)
            return self.bind(D.type(d), D.load(d, b, self.s(at)))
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
        if op == "reduce":  # a short one, unrolled where it is used
            a, axes = n.args[0], n.attr("axes")
            keep, rshape, v = iter(idx), [a.shape[i] for i in axes], None
            full = [0 if i in axes else next(keep) for i in range(a.ndim)]
            for r in range(math.prod(rshape)):
                for k, i in zip(axes, self.unflatten(r, rshape)):
                    full[k] = i
                x = self.value(a, tuple(full))
                v = x if v is None else self.bind(D.type(d), self.scalar(n.attr("reducer"), d, d, [v, x]))
            return v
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

    def finish(self, *outs: tuple[DType, str]) -> str:
        for k, (d, v) in enumerate(outs):
            self.emit(self.D.store(d, "gid", v).replace("out[", f"out{k or ''}[", 1))
        body = "".join(x + "\n" for x in self.lines)
        if not self.D.nested or not outs:
            return body
        if not self.turns and not any(re.search(rf"\b{x}\b", body) for x in (*self.root_idx, *re.findall(r"long (\w+) =", "".join(self.head if self.row else []))) if x not in (0, "gid")):
            return f"  for (long gid = lo; gid < hi; ++gid) {{\n{body}  }}\n"
        j, n = self.col, self.row
        head = "".join("  " + x + "\n" for x in self.head)
        cuts = "".join(f"      long {o} = {c}; if ({j} >= {n - c}) {o} = {c - n}; else if (end > {n - c}) end = {n - c};\n" for c, o in self.turns.items())
        gid = "" if j == "gid" else f"        const long gid = row + {j};\n"
        return (f"  for (long at = lo; at < hi;) {{\n    const long row = at - at % {n}, stop = hi - row < {n} ? hi - row : {n};\n"
                f"    long {'first' if j == 'gid' else 'gid'} = at;\n{head}    for (long {j} = at - row; {j} < stop;) {{\n      long end = stop;\n{cuts}"
                f"      for (; {j} < end; ++{j}) {{\n{gid}{body}      }}\n    }}\n    at = row + stop;\n  }}\n")


# ---------------------------------------------------------------- graph -> program

CHUNK = 1024
SIDE = 16  # of a square block of threads


def _short(n: Node) -> bool:
    return n.args[0].size <= 4 * n.size


def _gathers(take: Node, n: Node) -> bool:
    """`n` is only the index of a take from a flat value: read once per element, so computed in place."""
    return take.args[0].ndim == 1 and take.args[0] is not n and n.op in ELEMENTWISE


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
        ends: dict[tuple, dict[str, Node]] = {}  # outputs that nothing else reads: one kernel for each shape
        for o in g.outputs if self.D.many else ():
            if o.op in ELEMENTWISE and o.hash not in users and o.hash not in self.place:
                ends.setdefault(o.shape, {})[o.hash] = o
        late = {h for group in ends.values() for h in group}

        def kept(n: Node) -> bool:
            """Whether `n`, which is worked out element by element, gets a buffer of its own."""
            us = users.get(n.hash, [])
            if n.hash in outs or n.op in VIEWS:
                return n.hash in outs or any(u.op == "loop" for u in us)
            shared = len(us) > 1 and any(u.op not in ELEMENTWISE for u in us)
            return shared or any(u.op in ("contract", "loop") or (u.op == "take" and not _gathers(u, n)) for u in us)

        folds: dict[tuple, collections.deque[Node]] = {}  # those that may go into one kernel, in order
        like = lambda m: (m.dtype, m.args[0].shape, m.attrs)  # noqa: E731
        for n in g.nodes if self.D.fan else ():
            if n.op == "reduce" and (n.dtype != f16 or n.attr("reducer") != "add"):
                folds.setdefault(like(n), collections.deque()).append(n)
        for n in g.nodes:
            if n.hash in self.place or n.op == "const" or n.hash in late:
                continue
            us = users.get(n.hash, [])
            if n.op == "loop":
                self.loop(n)
            elif n.op == "proj":
                pass  # placed by its loop
            elif n.op == "contract":
                self.contract(n)
            elif n.op == "reduce":
                if not (self.D.nested and n.hash not in outs and n.dtype != f16 and _short(n) and all(u.op in ELEMENTWISE for u in us)):
                    self.reduce(n, self.alike(n, folds.get(like(n), ()), kept))
            elif n.op in ("argmin", "argmax"):
                self.arg(n)
            elif kept(n):
                self.materialize(n)
        for shape, all_ in ends.items():
            for at in range(0, len(all_), self.D.max_buffers):
                group = list(all_.values())[at:at + self.D.max_buffers]

                def build():
                    b = _Body(self, shape)
                    (d, v), *more = [(n.dtype, b.value(n, b.root_idx)) for n in group]
                    return b, (d, math.prod(shape), v, False, more)

                first = self.guard(build, group)
                self.place.update((n.hash, first + k) for k, n in enumerate(group))
        return [self.materialize(o) for o in g.outputs]

    def add(self, b: _Body, d: DType, size: int, v: str | None, relaxed=False, more=(), lanes=1, work=0, threads=0, **k) -> int:
        """Emit a kernel. `v` is the value to store, or None if the body stores it. `more` are
        further outputs, each in a buffer of its own, or with `lanes` one after another in one."""
        body = b.finish((d, v), *more) if v is not None else b.finish()
        out = self.new(d, size * lanes)
        rest = [self.new(t, size) for t, _ in more] if lanes == 1 else []
        self.names[0] += 1
        name = f"k{self.names[0]}"
        reads = [self.buffers[r].dtype for r in b.reads]
        src = self.D.kernel(name, reads, [d, *(t for t, _ in more)], threads or size, body, relaxed, lanes) if self.D.many else self.D.kernel(name, reads, d, size, body, relaxed)
        self.steps.append(Kernel(name, src, list(b.reads), out, size, rest, work, units=b.units, relaxed=relaxed, threads=threads, **k))
        return out

    def guard(self, build, roots: list[Node]) -> int:
        """Build a kernel; if it reads too many buffers, spill a subtree first."""
        while True:
            before = len(self.buffers), dict(self.place)
            b, args = build()
            if len(b.reads) + 1 <= self.D.max_buffers:
                return self.add(b, *args[0], **args[1]) if isinstance(args[0], tuple) else self.add(b, *args)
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

    def combine(self, b: _Body, n: Node, op: str, first: list, rest, lo, hi, by=1) -> list[str]:
        """Fold `rest(i)` for i in range(lo, hi, by) onto `first`, seeded by a real term
        so that no carrier needs an identity element. Several folds share one loop."""
        D, d = self.D, n.dtype
        accs, r = [b.fresh("a") for _ in first], b.fresh("r")
        loop = D.forloop(r, lo, hi, by) if by > 1 else D.forloop(r, lo, hi)
        if d.kind == "gf" and op == "add" and D.name in ("c", "metal", "cuda"):
            # Under 2^32 terms below 2^31 each: no reduction until the end.
            for acc, x in zip(accs, first):
                b.emit(f"{D.uwide} {acc} = {x};")
            b.open(loop)
            for acc, x in zip(accs, rest(r)):
                b.emit(f"{acc} += {x};")
            b.close()
            return [f"(uint)({acc} % {d.param}u)" for acc in accs]
        for acc, x in zip(accs, first):
            b.emit(D.var(D.type(d), acc, x))
        b.open(loop)
        for acc, x in zip(accs, rest(r)):
            b.emit(f"{acc} = {b.scalar(op, d, d, [acc, x])};")
        b.close()
        return accs

    def half_sum(self, n: Node, wide: Node):
        """An f16 sum, kept in f32 until it is done. In f16 itself it could not count past
        2048, and a part of it could overflow where the whole does not."""
        if wide.hash not in self.place:
            (self.contract if wide.op == "contract" else self.reduce)(wide)
        self.place[n.hash] = self.materialize(ir.cast(wide, f16))

    @staticmethod
    def span(b: _Body, c, L: int, R: int) -> tuple:
        """Chunk `c` of R terms, at most L of them: the first, the end and the step."""
        if b.D.fan and L < R:
            C = -(-R // L)
            return c, b.s(R), C
        lo, hi = b.imul(c, L), b.s(R)
        if L < R:
            end = b.iadd(lo, L)
            hi = b.bind(b.D.index_t, b.D.cond(f"{b.s(end)} < {b.s(R)}", b.s(end), b.s(R)), "i")
        return lo, hi, 1

    def alike(self, n: Node, others, kept) -> list[Node]:
        """Folds among the next few of `others` that can be worked out now and share terms with `n`, such as
        the x, y and z of a force: one loop then does for all what each would do again."""
        def inside(m: Node) -> set:
            """What would be worked out within the kernel of `m`, or nothing if it has to wait for another kernel."""
            seen, todo = set(), [m.args[0]]
            while todo:
                x = todo.pop()
                if x.hash not in seen and x.hash not in self.place and x.same is None:
                    if x.op in ("contract", "reduce", "argmin", "argmax", "loop", "proj") or kept(x) or len(seen) > 200:
                        return set()
                    seen.add(x.hash)
                    todo += x.args
            return seen

        while others and others[0].hash in self.place:
            others.popleft()
        near = [m for m in itertools.islice(others, 16) if m is not n and m.hash not in self.place]
        mine = inside(n) if near else ()
        return [m for m in near if mine and mine & inside(m)][:7]

    def reduce(self, n: Node, also=()):
        a, axes, op, D = n.args[0], n.attr("axes"), n.attr("reducer"), self.D
        if n.dtype == f16 and op == "add":
            return self.half_sum(n, ir.reduce(op, ir.cast(a, f32), axes))
        keep = [i for i in range(a.ndim) if i not in axes]
        rshape = [a.shape[i] for i in axes]
        R = math.prod(rshape)
        L = (D.fan or max(CHUNK, math.isqrt(R))) if R > 2 * CHUNK else R
        C = -(-R // L)
        relaxed = n.dtype.kind == "float"
        # A few long rows, such as the x, y and z of a force, are folded side by side: they often share terms.
        M = n.shape[0] if D.many and not also and n.ndim > 1 and 2 <= n.shape[0] <= 4 and n.size >= 64 * n.shape[0] else 1
        shape = n.shape[1:] if M > 1 else n.shape
        size = n.size // M
        across = D.fan and a.ndim - 1 not in axes  # threads side by side take different sums, not parts of one

        def build():
            b = _Body(self, ((C, size) if across else (size, C)) if C > 1 else shape)
            if C > 1:
                o, c = b.root_idx[::-1] if across else b.root_idx if size > 1 else (0, b.root_idx[1])
                oidx = b.unflatten(o, shape)
            else:
                oidx, c = b.root_idx, 0

            def at(r):
                full: list = [0] * a.ndim
                for k, i in zip(axes, b.unflatten(r, rshape)):
                    full[k] = i
                vals = []
                for m in range(M):
                    for k, i in zip(keep, (m, *oidx) if M > 1 else oidx):
                        full[k] = i
                    vals += [b.value(x.args[0], tuple(full)) for x in (n, *also)]
                return vals

            lo, hi, by = self.span(b, c, L, R)
            v = self.combine(b, n, op, at(lo), at, b.s(b.iadd(lo, by)), hi, by)
            return b, (n.dtype, size * C, v[0], relaxed, [(n.dtype, x) for x in v[1:]], M, a.size)

        part = self.guard(build, [a, *(x.args[0] for x in also)])
        while C > 1:  # fold what the chunks came to, in chunks again if there are many
            R, L = C, D.fan if D.fan and C > 2 * D.fan else C
            C = -(-R // L)
            if across:
                b = _Body(self, (M, C, size))
                m, c, o = b.root_idx
                base, apart = b.iadd(b.imul(m, R * size), o), size
            else:
                b = _Body(self, (n.size, C) if C > 1 else (n.size,))
                o, c = b.root_idx if C > 1 else (b.root_idx[0], 0)
                base, apart = b.imul(o, R), 1
            lo, hi, by = self.span(b, c, L, R)
            names = [b.buffer(part + k) for k in range(len(also) + 1)]
            at = lambda r: [b.bind(D.type(n.dtype), D.load(n.dtype, x, b.s(b.iadd(base, b.imul(r, apart))))) for x in names]  # noqa: E731, B023
            v = self.combine(b, n, op, at(lo), at, b.s(b.iadd(lo, by)), hi, by)
            part = self.add(b, n.dtype, n.size * C, v[0], relaxed, [(n.dtype, x) for x in v[1:]])
        self.place.update((x.hash, part + k) for k, x in enumerate((n, *also)))

    def contract(self, n: Node):
        A, B = n.args
        D, d, K = self.D, n.dtype, A.shape[1]
        plus, times = SEMIRINGS[n.attr("semiring")]
        if d == f16 and plus == "add":
            return self.half_sum(n, ir.contract(ir.cast(A, f32), ir.cast(B, f32), n.attr("semiring")))
        if D.nested and B.shape[1] >= 16:
            self.place[n.hash] = self.rows(n, plus, times)
            return
        if D.tile and min(*n.shape, K) >= 32:
            r, c, *_ = tile = D.tile(n.dtype, plus, n.size)
            if n.size >= 4 * r * c * SIDE**2:
                self.place[n.hash] = self.tiles(n, plus, times, *tile)
                return
        rhs = transpose(B)
        if D.transpose_rhs and B.shape[1] > 1:
            self.materialize(rhs)

        def build():
            b = _Body(self, n.shape)
            i, j = b.root_idx
            term = lambda k: [b.bind(D.type(d), b.scalar(times, d, d, [b.value(A, (i, k)), b.value(rhs, (j, k))]))]  # noqa: E731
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
            return b, (d, n.size, self.combine(b, n, plus, term(0), term, b.s(1), b.s(K))[0], d.kind == "float")

        self.place[n.hash] = self.guard(build, [A, rhs])

    def tiles(self, n: Node, plus: str, times: str, r: int, c: int, deep: int) -> int:
        """A contraction in square blocks of threads, for a card. A thread keeps a few rows and columns of
        the answer in registers, and its block shares what it needs of `a` and `b`, a few terms at a time,
        so that an element is fetched once for a block and not once for each thread."""
        (A, B), D, d = n.args, self.D, n.dtype
        (I, K), J = A.shape, B.shape[1]
        H, W, all_ = SIDE * r, SIDE * c, SIDE**2
        t, gf = D.type(d), d.kind == "gf"
        fold = (2**63 // d.param) * d.param if gf else 0  # a multiple of p, taken off before 64 bits run over
        free = (2**64 - fold) // (d.param - 1) ** 2 if gf else 0  # products that fit in between

        def build():
            b = _Body(self, None)
            # A thread reads up to 16 bytes at once, and threads side by side read and write in different banks of this memory.
            vr, vc = [next(v for v in (4, 2, 1) if m % v == 0 and (v == 1 or d.bits * v <= 128 and t in D.vectors)) for m in (r, c)]
            tr, tc = [f"{t}{v}" if v > 1 else t for v in (vr, vc)]
            b.emit(f"__shared__ {tr} left[{H // vr}][{deep}];")
            b.emit(f"__shared__ {tc} right[{deep}][{W // vc}];")
            block, me = b.idiv("gid", all_), b.imod("gid", all_)
            top, side = b.imul(b.idiv(block, -(-J // W)), H), b.imul(b.imod(block, -(-J // W)), W)
            across, down = b.imod(me, SIDE), b.idiv(me, SIDE)
            accs = [[b.fresh("a") for _ in range(c)] for _ in range(r)]
            for a in sum(accs, []):
                b.emit(D.var(D.uwide if gf else t, a, "0" if gf else D.unit(plus, d)))

            def fetch(name, X, k0, m, wide, start, end):
                q = b.fresh("q")
                b.open(D.forloop(q, me, f"{m * wide}u", all_))
                # Neighbouring threads fetch neighbours: terms of a row on the left, columns on the right.
                k, at = (b.imod(q, m), b.idiv(q, m)) if name == "left" else (b.idiv(q, wide), b.imod(q, wide))
                to, term = b.iadd(start, at), b.iadd(k0, k)
                if end % wide:
                    b.open(f"if ({b.s(to)} < {end}u) {{")
                if name == "left":
                    i, lane = b.iadd(b.imul(b.idiv(at, vr), deep), k), b.imod(at, vr)
                else:
                    j = b.imod(at, c)
                    i, lane = b.iadd(b.imul(k, W // vc), b.iadd(b.imul(b.idiv(j, vc), SIDE), b.idiv(at, c))), b.imod(j, vc)
                v = vr if name == "left" else vc
                b.emit(f"(({t}*){name})[{b.s(b.iadd(b.imul(i, v), lane))}] = {b.value(X, (to, term) if name == 'left' else (term, to))};")
                if end % wide:
                    b.close()
                b.close()

            def deal(k0, m):
                b.emit("__syncthreads();")
                fetch("left", A, k0, m, H, top, I)
                fetch("right", B, k0, m, W, side, J)
                b.emit("__syncthreads();")
                k = b.fresh("k")
                b.emit("#pragma unroll")
                b.open(D.forloop(k, 0, f"{m}u"))
                u = [b.bind(tr, f"left[{b.s(b.iadd(b.imul(down, r // vr), i))}][{k}]") for i in range(r // vr)]
                v = [b.bind(tc, f"right[{k}][{b.s(b.iadd(across, j * SIDE))}]") for j in range(c // vc)]
                u, v = [[x + lane for x in xs for lane in ((".x", ".y", ".z", ".w")[:n] if n > 1 else ("",))] for xs, n in ((u, vr), (v, vc))]
                for i in range(r):
                    for j in range(c):
                        a = accs[i][j]
                        if gf:
                            b.emit(f"{a} += ({D.uwide}){u[i]} * {v[j]};")
                            if free < m:
                                b.emit(f"if ({k} % {free}u == {free - 1}u && {a} >= {fold}ull) {a} -= {fold}ull;")
                        else:
                            b.emit(f"{a} = {b.scalar(plus, d, d, [a, b.bind(t, b.scalar(times, d, d, [u[i], v[j]]))])};")
                b.close()
                if gf and (free >= m or m % free):
                    for a in sum(accs, []):
                        b.emit(f"if ({a} >= {fold}ull) {a} -= {fold}ull;")

            whole = K - K % deep
            if whole:
                k0 = b.fresh("k")
                b.open(D.forloop(k0, 0, f"{whole}u", deep))
                deal(k0, deep)
                b.close()
            if K % deep:
                deal(whole, K % deep)
            for i in range(r):
                for j in range(c):
                    row, col, a = b.iadd(b.iadd(top, b.imul(down, r)), i), b.iadd(b.iadd(side, b.imul(across, c)), j), accs[i][j]
                    at = b.iadd(b.imul(row, J), col)
                    b.emit(f"if ({row} < {I}u && {col} < {J}u) {D.store(d, at, f'(uint)({a} % {d.param}u)' if gf else a)}")
            return b, ((d, n.size, None, d.kind == "float" and plus == "add"), dict(threads=-(-I // H) * -(-J // W) * all_))

        return self.guard(build, [A, B])

    def rows(self, n: Node, plus: str, times: str) -> int:
        """A contraction a row at a time: `row += a[i, k] * b[k, :]`, in order of k.
        Each step is a loop over a row, so it vectorizes on every semiring, and
        the blocks of k and j keep the part of `b` in use in the cache."""
        (A, B), D, d = n.args, self.D, n.dtype
        (_, K), J, gf = A.shape, B.shape[1], d.kind == "gf"
        self.materialize(B)
        b, t = _Body(self, None), D.uwide if gf else D.type(d)
        W = 512 if gf else 1024
        for_ = lambda v, lo, hi, by: b.open(f"for (long {v} = {lo}, {v}_end; {v} < {hi} && ({v}_end = {v} + {by} < {hi} ? {v} + {by} : {hi}, 1); {v} += {by}) {{")  # noqa: E731

        def step(m: int):  # the terms k .. k + m - 1
            at = [b.iadd("k", q) for q in range(m)]
            x = [b.value(A, ("i", k)) for k in at]
            b.open(D.forloop("j", 0, "j0_end - j0"))
            y = [b.value(B, (k, b.iadd("j0", "j"))) for k in at]
            if gf:  # four products of words below 2^31 fit in 64 bits; their halves add up apart
                b.emit(f"{t} t = {' + '.join(f'({t}){p} * {q}' for p, q in zip(x, y))};")
                b.emit("s[j] += (uint)t; u[j] += t >> 32;")
            else:
                v = "s[j]"
                for p, q in zip(x, y):
                    v = b.bind(t, b.scalar(plus, d, d, [b.bind(t, v), b.bind(t, b.scalar(times, d, d, [p, q]))]))
                b.emit(f"s[j] = {v};")
            b.close()

        for_("i0", f"lo / {J}", f"hi / {J}", 16)
        for_("j0", 0, J, W)
        b.emit(f"{t} acc[16][{W}]{f', top[16][{W}]' if gf else ''};")
        if gf:
            b.emit("memset(acc, 0, sizeof acc); memset(top, 0, sizeof top);")
        for_("k0", 0, K, 128)
        b.open(D.forloop("i", "i0", "i0_end"))
        b.emit(f"{t}* restrict s = acc[i - i0];{f' {t}* restrict u = top[i - i0];' if gf else ''} long k = k0;")
        if not gf:  # seeded by a real term, so that no carrier needs an identity element
            b.open("if (k == 0) {")
            x = b.value(A, ("i", 0))
            b.open(D.forloop("j", 0, "j0_end - j0"))
            b.emit(f"s[j] = {b.scalar(times, d, d, [x, b.value(B, (0, b.iadd('j0', 'j')))])};")
            b.close()
            b.emit("k = 1;")
            b.close()
        b.open("for (; k + 4 <= k0_end; k += 4) {")
        step(4)
        b.close()
        b.open("for (; k < k0_end; ++k) {")
        step(1)
        b.close()
        b.close()
        b.close()
        b.open(D.forloop("i", "i0", "i0_end"))
        b.open(D.forloop("j", 0, "j0_end - j0"))
        v = f"(uint)((top[i - i0][j] % {d.param}u * {2**32 % d.param}u + acc[i - i0][j]) % {d.param}u)" if gf else "acc[i - i0][j]"
        b.emit(D.store(d, f"i * {J} + j0 + j", v))
        for _ in range(4):
            b.close()
        return self.add(b, d, n.size, None, d.kind == "float", work=n.size * K, grain=J)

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
        b.units[src] = 1
        return self.add(b, n.dtype, n.size, v)


def lower(g: Graph, dialect: str) -> Program:
    D = DIALECTS[dialect]
    buffers: list[Buffer] = []
    lw = _Lowering(D, buffers, [0])
    inputs = [lw.new(d, math.prod(s), input=i) for i, (d, s) in enumerate(g.inputs)]
    outs = lw.run(g, inputs)
    return Program(D.name, D.header + D.helpers(), buffers, lw.steps, [(b, o.shape) for b, o in zip(outs, g.outputs)])


HELD = 24  # where `held` is in a Team, in words of 8 bytes
GRAIN = 1 << 14  # fewer elements than this are not worth a second thread
BLOCK = 256  # elements that take all their turns of a loop together, so that they stay in the cache


def driver(p: Program, workers: int) -> tuple[str, bool]:
    """C for `run(B, team, result)`, which walks a whole Program, and whether it is
    worth more than one thread. Each thread calls it with the same arguments, but
    only one passes `result`, which receives the buffers after their swaps."""
    lines, wide, count = [], False, [0]

    def call(k: Kernel, env: str, lo: str, hi: str) -> str:
        return f"{k.name}((void*[]){{{', '.join(f'{env}[{b}]' for b in (*k.reads, k.write, *k.more))}}}, {lo}, {hi});"

    def share(chunks: int, body: str):
        nonlocal wide
        wide |= chunks > 1
        lines.append(f"for (long c; (c = oc_take(team, phase, {chunks})) >= 0; oc_gave(team, phase, {chunks})) {{ {body} }}\nif (oc_join(team, phase++)) return;")

    def swap(env: str, pairs) -> str:
        return " ".join(f"{{ void* x = {env}[{a}]; {env}[{a}] = {env}[{b}]; {env}[{b}] = x; }}" for a, b in pairs)

    def alone(s: Loop) -> int:
        """u, if blocks of u elements never read one another in this loop; else 0."""
        if not s.body or any(isinstance(k, Loop) or k.size != s.body[0].size for k in s.body):
            return 0
        moving = {b for k in s.body for b in (k.write, *k.more)} | {b for pair in s.swaps for b in pair}
        if any(p.buffers[b].size != s.body[0].size for b in moving):
            return 0
        u = max([k.units.get(b, k.size) for k in s.body for b in k.reads if b in moving], default=1)
        if any(u % k.units.get(b, k.size) for k in s.body for b in k.reads if b in moving):
            return 0
        return u if u == 1 or s.body[0].size // u >= workers else 0

    def walk(steps):
        for s in steps:
            count[0] += 1
            t = f"t{count[0]}"
            if isinstance(s, Kernel):
                work, n = max(s.size, s.work, sum(p.buffers[r].size for r in s.reads)), s.size // s.grain
                chunks = min(n, 1 if work < 2 * GRAIN else 4 * workers, max(1, work // GRAIN))
                share(chunks, f"long lo = {n} * c / {chunks} * {s.grain}, hi = {n} * (c + 1) / {chunks} * {s.grain}; {call(s, 'E', 'lo', 'hi')}")
            elif u := alone(s):
                size, g = s.body[0].size, u * max(1, BLOCK // u)
                n = -(-size // g)
                chunks = min(n, 1 if size * s.steps < 2 * GRAIN else 32 * workers)
                still = ""
                if not any(s.counter in k.reads for k in s.body):  # a block that a turn leaves as it was has settled
                    still = "if (" + " && ".join(f"!memcmp((char*)F[{a}] + lo * {z}, (char*)F[{b}] + lo * {z}, (hi - lo) * {z})"
                                                 for a, b in s.swaps for z in [p.buffers[a].dtype.storage.itemsize]) + ") { go = 0; break; }"
                share(chunks, f"for (long b = {n} * c / {chunks}; b < {n} * (c + 1) / {chunks}; ++b) {{\n"
                              f"  long lo = b * {g}, hi = lo + {g} < {size} ? lo + {g} : {size}; void* F[{len(p.buffers)}]; int {t}; memcpy(F, E, sizeof F); F[{s.counter}] = &{t};\n"
                              f"  for (long from = 0, go = 1; go && from < {s.steps} && !oc_quit(team); from += 256)\n"
                              f"  for ({t} = from; {t} < {s.steps} && {t} - from < 256; ++{t}) {{ {' '.join(call(k, 'F', 'lo', 'hi') for k in s.body)} {still} {swap('F', s.swaps)} }} }}")
                if s.steps % 2:
                    lines.append(swap("E", s.swaps))
            else:
                lines.append(f"int {t}; E[{s.counter}] = &{t};\nfor ({t} = 0; {t} < {s.steps}; ++{t}) {{")
                walk(s.body)
                lines.append(swap("E", s.swaps) + " }")

    walk(p.steps)
    n = len(p.buffers)
    return (f"void run(void** B, Team* team, void** result) {{\nulong phase = 0; void* E[{n}]; memcpy(E, B, sizeof E);\n"
            + "\n".join(lines) + "\nif (result) memcpy(result, E, sizeof E);\n}\n"), wide
