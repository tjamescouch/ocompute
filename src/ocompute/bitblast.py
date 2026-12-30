"""Exact IR graphs to gates, gates to LUT4s, LUT4s to an overlay program.

Gates are ANDs and XORs with complemented edges: a literal is 2*node + sign,
literal 0 is false and 1 is true. Loops unroll, so depth costs capacity.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass

import numpy as np

from .codegen import Unsupported
from .ir import ELEMENTWISE, SEMIRINGS, VIEWS, DType, Graph, IRError, Node, _mk, input_, u1

MAX_GATES = 60_000
FALSE, TRUE = 0, 1


class Net:
    def __init__(self):
        self.gates: list[tuple[str, int, int]] = [("const", 0, 0)]
        self.memo: dict = {}
        self.inputs: list[int] = []

    def input(self) -> int:
        self.gates.append(("in", len(self.inputs), 0))
        self.inputs.append(len(self.gates) - 1)
        return 2 * self.inputs[-1]

    def _gate(self, op, a, b) -> int:
        if (op, a, b) not in self.memo:
            if len(self.gates) >= MAX_GATES:
                raise Unsupported(f"fpga: the graph needs more than {MAX_GATES} gates")
            self.gates.append((op, a, b))
            self.memo[op, a, b] = 2 * (len(self.gates) - 1)
        return self.memo[op, a, b]

    def and_(self, a, b):
        a, b = (a, b) if a <= b else (b, a)
        if a == 0 or a == b ^ 1:
            return FALSE
        return b if a == 1 or a == b else self._gate("and", a, b)

    def xor(self, a, b):
        s = (a ^ b) & 1
        a, b = sorted((a & ~1, b & ~1))
        return s if a == b else (b | s if a == 0 else self._gate("xor", a, b) ^ s)

    def or_(self, a, b):
        return self.and_(a ^ 1, b ^ 1) ^ 1

    def mux(self, c, a, b):
        return b if a == b else self.xor(self.and_(c, self.xor(a, b)), b)

    # -- words: tuples of literals, least significant first

    def const(self, v: int, k: int):
        return tuple((v >> i) & 1 for i in range(k))

    def add(self, a, b, c=FALSE, extra=False):
        out = []
        for x, y in zip(a, b):
            t = self.xor(x, y)
            out.append(self.xor(t, c))
            c = self.or_(self.and_(x, y), self.and_(t, c))
        return (*out, c) if extra else tuple(out)

    def inv(self, a):
        return tuple(x ^ 1 for x in a)

    def sel(self, c, a, b):
        return tuple(self.mux(c, x, y) for x, y in zip(a, b))

    def ge(self, a, b):  # unsigned a >= b: the carry out of a - b
        return self.add(a, self.inv(b), TRUE, extra=True)[-1]

    def any(self, a):
        return self.tree(self.or_, list(a))

    def tree(self, f, xs):
        while len(xs) > 1:
            xs = [f(*xs[i:i + 2]) if i + 1 < len(xs) else xs[i] for i in range(0, len(xs), 2)]
        return xs[0]

    def mul(self, a, b, k):
        """The low k bits of a * b."""
        acc = self.const(0, k)
        for i, y in enumerate(b[:k]):
            row = (FALSE,) * i + tuple(self.and_(x, y) for x in a[: k - i])
            acc = self.add(acc, row + (FALSE,) * (k - len(row)))
        return acc

    def modp(self, a, p, k):
        """a mod p for a < 2p, a one bit wider than k."""
        t = self.add(a, self.inv(self.const(p, k + 1)), TRUE, extra=True)
        return self.sel(t[-1], t[:k], a[:k])

    def mulp(self, a, b, p, k):
        r = self.const(0, k)
        for y in reversed(b):
            r = self.modp((FALSE, *r), p, k)
            r = self.modp(self.add(r, tuple(self.and_(x, y) for x in a), extra=True), p, k)
        return r


def width(d: DType) -> int:
    if d.kind == "float":
        raise Unsupported(f"fpga: the overlay has no {d}; use a fixed-point carrier")
    return max(1, (d.param - 1).bit_length()) if d.kind == "gf" else d.bits


def _signed(d: DType) -> bool:
    return d.kind in ("int", "fixed")


class _Blaster:
    """Runs a graph on arrays of words. numpy moves them; gates combine them."""

    def __init__(self, net: Net):
        self.N = net

    def arr(self, words, shape) -> np.ndarray:
        a = np.empty(len(words), object)
        a[:] = words
        return a.reshape(shape)

    def constant(self, data, d: DType):
        k = width(d)
        return self.arr([self.N.const(int(v), k) for v in data.reshape(-1)], data.shape)

    def scalar(self, op, s: DType, d: DType, a, n: Node | None = None):
        N, k = self.N, width(d)
        flip = lambda x: (*x[:-1], x[-1] ^ 1) if _signed(s) else x  # noqa: E731
        if op == "select":
            return N.sel(a[0][0], a[1], a[2])
        if op == "eq":
            return (N.any(tuple(N.xor(x, y) for x, y in zip(*a))) ^ 1,)
        if op == "lt":
            return (N.ge(flip(a[0]), flip(a[1])) ^ 1,)
        if op in ("min", "max"):
            less = self.scalar("lt", s, u1, a[::-1] if op == "min" else a)[0]
            return N.sel(less, a[1], a[0])
        if op in ("and", "or", "xor"):
            f = {"and": N.and_, "or": N.or_, "xor": N.xor}[op]
            return tuple(f(x, y) for x, y in zip(*a))
        if op == "not":
            return N.inv(a[0])
        if op == "cast":
            return self.cast(s, d, a[0])
        if s.kind == "gf":
            p = s.param
            if op == "add":
                return N.modp(N.add(*a, extra=True), p, k)
            if op == "neg":
                return self.scalar("sub", s, d, [N.const(0, k), a[0]])
            if op == "sub":
                t = N.add(a[0], N.inv(a[1]), TRUE, extra=True)
                return N.sel(t[-1], t[:k], N.add(t[:k], N.const(p, k)))
            if op == "mul":
                return N.mulp(*a, p, k)
            r, b, e = N.const(1, k), a[0], p - 2
            while e:
                if e & 1:
                    r = N.mulp(r, b, p, k)
                b, e = N.mulp(b, b, p, k) if e > 1 else b, e >> 1
            return r
        if op == "add":
            return N.add(*a)
        if op == "sub":
            return N.add(a[0], N.inv(a[1]), TRUE)
        if op == "neg":
            return N.add(N.const(0, k), N.inv(a[0]), TRUE)
        if op == "abs":
            return N.sel(a[0][-1], self.scalar("neg", s, d, a), a[0])
        if op == "mul" and s.kind == "fixed":
            w = k + s.param
            x, y = (v + (v[-1],) * (w - k) for v in a)
            return N.mul(x, y, w)[s.param:]
        if op == "mul":
            return N.mul(*a, k)
        if op == "shl":
            return (FALSE,) * n.attr("n") + a[0][: k - n.attr("n")]
        if op == "shr":
            return a[0][n.attr("n"):] + ((a[0][-1] if _signed(s) else FALSE),) * n.attr("n")
        raise Unsupported(f"fpga: {op} on {s}")

    def cast(self, s, d, x):
        N, k = self.N, width(d)
        if d.kind == "bool":
            return (N.any(x),)
        if "fixed" in (s.kind, d.kind):
            raise Unsupported(f"fpga: cast from {s} to {d}")
        if d.kind == "gf":
            neg = x[-1] if _signed(s) else FALSE
            r = N.const(0, k)
            for b in reversed(x):
                t = N.modp((FALSE, *r), d.param, k)
                r = N.modp(N.add(t, N.const(0, k), b, extra=True), d.param, k)
            # two's complement: subtract 2^bits when the sign is set
            off = N.const(-(1 << len(x)) % d.param, k)
            return N.modp(N.add(r, tuple(N.and_(neg, o) for o in off), extra=True), d.param, k)
        fill = x[-1] if _signed(s) else FALSE
        return (*x, *(fill,) * (k - len(x)))[:k]

    def fold(self, op, d, a, axes):
        keep = [i for i in range(a.ndim) if i not in axes]
        x = a.transpose([*keep, *axes])
        shape = x.shape[: len(keep)]
        x = x.reshape(int(np.prod(shape, dtype=int)), -1)
        f = lambda p, q: self.scalar(op, d, d, [p, q])  # noqa: E731
        return self.arr([self.N.tree(f, list(row)) for row in x], shape)

    def op(self, n: Node, a: list[np.ndarray]) -> np.ndarray:
        op, d = n.op, n.dtype
        if op == "const":
            return self.constant(n.data, d)
        if op in ELEMENTWISE:
            s = n.args[0].dtype
            return self.arr([self.scalar(op, s, d, list(w), n) for w in zip(*[x.reshape(-1) for x in a])], n.shape)
        if op in VIEWS:
            from .interp import eval_op

            index = [np.arange(x.size).reshape(x.shape) for x in a]
            for i in range(1, len(a)):
                index[i] = index[i] + sum(x.size for x in a[:i])
            probe = Node(n.op, n.args, DType("int", 64), n.shape, n.attrs)
            return np.concatenate([x.reshape(-1) for x in a])[eval_op(probe, index)]
        if op == "reduce":
            return self.fold(n.attr("reducer"), d, a[0], n.attr("axes"))
        if op == "contract":
            plus, times = SEMIRINGS[n.attr("semiring")]
            A, B = a
            f = lambda p, q: self.scalar(plus, d, d, [p, q])  # noqa: E731
            rows = [self.N.tree(f, [self.scalar(times, d, d, [x, y]) for x, y in zip(A[i], B[:, j])])
                    for i in range(A.shape[0]) for j in range(B.shape[1])]
            return self.arr(rows, n.shape)
        if op in ("argmin", "argmax"):
            s, x = n.args[0].dtype, np.moveaxis(a[0], n.attr("axis"), -1)
            out = []
            for row in x.reshape(-1, x.shape[-1]):
                best, at = row[0], self.N.const(0, 32)
                for j, v in enumerate(row[1:], 1):
                    win = self.scalar("lt", s, u1, [v, best] if op == "argmin" else [best, v])[0]
                    best, at = self.N.sel(win, v, best), self.N.sel(win, self.N.const(j, 32), at)
                out.append(at)
            return self.arr(out, n.shape)
        if op == "take":
            x = np.moveaxis(a[0], n.attr("axis"), 0)
            it = n.args[1].dtype
            rest, x = x.shape[1:], x.reshape(len(x), -1)
            res = np.empty((a[1].size, x.shape[1]), object)
            for q, i in enumerate(a[1].reshape(-1)):
                cur = x[0]
                for j in range(1, len(x)):
                    ge = self.scalar("lt", it, u1, [i, self.N.const(j, 32)])[0] ^ 1
                    cur = self.arr([self.N.sel(ge, v, c) for v, c in zip(x[j], cur)], cur.shape)
                res[q] = cur
            ax, r = n.attr("axis"), n.args[1].ndim
            res = res.reshape((*a[1].shape, *rest))
            return np.moveaxis(res, list(range(r)), list(range(ax, ax + r)))
        raise Unsupported(f"fpga: {op}")

    def graph(self, g: Graph, inputs):
        env: dict = {}
        for n in g.nodes:
            if n.op == "input":
                v = inputs[n.attr("index")]
            elif n.op == "loop":
                args, k = [env[x.hash] for x in n.args], n.attr("carry")
                state = args[:k]
                for t in range(n.attr("steps")):
                    state = self.graph(n.body, [self.constant(np.array(t), n.body.inputs[0][0]), *state, *args[k:]])
                v = state
            elif n.op == "proj":
                v = env[n.args[0].hash][n.attr("index")]
            else:
                v = self.op(n, [env[x.hash] for x in n.args])
            env[n.hash] = v
        return [env[o.hash] for o in g.outputs]


# ---------------------------------------------------------------- lanes


def per_item(g: Graph) -> Graph | None:
    """If every value is independent along axis 0, the graph for one item."""
    if not g.inputs or any(not s for _, s in g.inputs):
        return None
    B = g.inputs[0][1][0]
    if B == 1 or any(s[0] != B for _, s in g.inputs):
        return None
    memo: dict[str, tuple[Node, bool]] = {}
    for n in g.nodes:
        a = [memo[x.hash][0] for x in n.args]
        dep = [memo[x.hash][1] for x in n.args]
        if n.op == "input":
            memo[n.hash] = input_(n.attr("index"), n.dtype, (1, *n.shape[1:])), True
            continue
        if not any(dep):
            # a constant spread over the items: keep one item's worth
            if n.op == "broadcast" and len(n.shape) and n.shape[0] == B and (n.args[0].ndim < n.ndim or n.args[0].shape[0] == 1):
                memo[n.hash] = _mk("broadcast", a, n.dtype, (1, *n.shape[1:])), True
            else:
                memo[n.hash] = n, False
            continue
        at = dict(n.attrs)
        ok = n.op in ELEMENTWISE and all(dep)
        ok |= n.op == "roll" and at["axis"] != 0
        ok |= n.op == "concat" and at["axis"] != 0 and all(dep)
        ok |= n.op == "transpose" and at["perm"][0] == 0
        ok |= n.op == "reduce" and 0 not in at["axes"]
        ok |= n.op in ("argmin", "argmax") and at["axis"] != 0
        ok |= n.op == "reshape" and n.shape[:1] == (B,)
        ok |= n.op == "slice" and at["starts"][0] == 0 and n.shape[0] == B
        ok |= n.op == "contract" and dep == [True, False]
        if not ok or n.shape[:1] != (B,):
            return None
        memo[n.hash] = _mk(n.op, a, n.dtype, (1, *n.shape[1:]), **at), True
    if not all(memo[o.hash][1] for o in g.outputs):
        return None
    return Graph(tuple((d, (1, *s[1:])) for d, s in g.inputs), tuple(memo[o.hash][0] for o in g.outputs))


# ---------------------------------------------------------------- LUT4 mapping


@dataclass
class Circuit:
    net: Net
    outs: list[int]  # literals
    luts: list[tuple[int, tuple[int, ...], int]]  # (node, input nodes, truth table), in order


def _truth(net: Net, root: int, cut: tuple[int, ...]) -> int:
    val = {c: (0xAAAA, 0xCCCC, 0xF0F0, 0xFF00)[i] for i, c in enumerate(cut)}
    val.setdefault(0, 0)

    def ev(n: int) -> int:
        if n not in val:
            op, a, b = net.gates[n]
            x, y = (ev(v >> 1) ^ (0xFFFF if v & 1 else 0) for v in (a, b))
            val[n] = x & y if op == "and" else x ^ y
        return val[n]

    return ev(root)


def map_luts(net: Net, outs: list[int]) -> Circuit:
    """Priority-cut mapping to 4-input LUTs: fewest estimated LUTs, then depth."""
    refs = [0] * len(net.gates)
    for op, a, b in net.gates:
        if op in ("and", "xor"):
            refs[a >> 1] += 1
            refs[b >> 1] += 1
    cuts: list[list[tuple[int, ...]]] = []
    flow, depth, best = [0.0] * len(net.gates), [0] * len(net.gates), [()] * len(net.gates)
    for i, (op, a, b) in enumerate(net.gates):
        if op in ("in", "const"):
            cuts.append([(i,)] if op == "in" else [()])
            continue
        cand = {tuple(sorted({*x, *y})) for x, y in itertools.product(cuts[a >> 1], cuts[b >> 1])}
        rank = lambda c: (1 + sum(flow[x] for x in c), 1 + max((depth[x] for x in c), default=0), c)  # noqa: E731
        good = sorted((c for c in cand if len(c) <= 4), key=rank)[:6]
        f, dep, best[i] = rank(good[0])
        flow[i], depth[i] = f / max(refs[i], 1), dep
        cuts.append(good + [(i,)])
    want, stack = set(), [o >> 1 for o in outs]
    while stack:
        n = stack.pop()
        if n not in want and net.gates[n][0] in ("and", "xor"):
            want.add(n)
            stack.extend(best[n])
    return Circuit(net, outs, [(n, best[n], _truth(net, n, best[n])) for n in sorted(want)])


def blast(g: Graph) -> tuple[Circuit, list[int], list[int]]:
    """The circuit of a graph, and the bit width of each input and output element."""
    net = Net()
    B = _Blaster(net)
    ins = []
    for d, s in g.inputs:
        k = width(d)
        ins.append(B.arr([tuple(net.input() for _ in range(k)) for _ in range(int(np.prod(s, dtype=int)))], s))
    outs = B.graph(g, ins)
    lits = [lit for o in outs for w in o.reshape(-1) for lit in w]
    return map_luts(net, lits), [width(d) for d, _ in g.inputs], [width(o.dtype) for o in g.outputs]


# ---------------------------------------------------------------- overlay program

DEPTH = 2048  # registers, and instructions
HAZARD = 2  # a result can be read two instructions after the one that makes it
FRAME = 10  # bytes per configuration frame


@dataclass
class Overlay:
    frames: list[tuple[int, tuple[int, int, int, int], int, bool]]  # tt, sources, dest, write
    n_inputs: int
    out_base: int
    out_count: int
    outs: list[tuple[str, int, int]]  # per output bit: ("const", v, 0) | ("in", i, inv) | ("reg", k, inv)

    def words(self) -> bytes:
        b = bytearray()
        for k, (tt, src, dst, we) in enumerate(self.frames):
            v = tt
            for i, s in enumerate(src):
                v |= s << (16 + 11 * i)
            v |= dst << 60 | int(we) << 71 | int(k == len(self.frames) - 1) << 72
            b += v.to_bytes(FRAME, "little")
        return bytes(b)


def schedule(c: Circuit) -> Overlay:
    """Order LUTs around the pipeline's hazard and give each a register."""
    pos = {n: i for i, n in enumerate(c.net.inputs)}
    tables = {n: (cut, tt) for n, cut, tt in c.luts}
    height = {n: 0 for n in tables}
    for n, cut, _ in reversed(c.luts):
        for x in cut:
            if x in height:
                height[x] = max(height[x], height[n] + 1)
    outs, pinned = [], {}
    for o in c.outs:
        n = o >> 1
        if n == 0:
            outs.append(("const", o & 1, 0))
        elif n in pos:
            outs.append(("in", pos[n], o & 1))
        else:
            outs.append(("reg", pinned.setdefault(n, len(pinned)), o & 1))
    base = DEPTH - len(pinned)
    if len(pos) > base:
        raise Unsupported(f"fpga: {len(pos)} input and {len(pinned)} output bits do not fit in {DEPTH} registers")
    reg = dict(pos)
    left = dict.fromkeys([*pos, *tables], 0)
    users: dict[int, list[int]] = {}
    wait = {}
    for n, cut, _ in c.luts:
        wait[n] = sum(x in tables for x in cut)
        for x in cut:
            left[x] += 1
            users.setdefault(x, []).append(n)
    free = [r for r in range(base - 1, -1, -1) if r >= len(pos)] + [pos[n] for n in pos if not left[n]]
    ready = [(-height[n], n) for n in tables if wait[n] == 0]
    heapq.heapify(ready)
    landing: dict[int, list[int]] = {}
    frames = []
    todo, t = len(tables), 0
    while todo:
        for n in landing.pop(t, ()):
            heapq.heappush(ready, (-height[n], n))
        if not ready:
            frames.append((0, (0, 0, 0, 0), 0, False))
        else:
            _, n = heapq.heappop(ready)
            cut, tt = tables[n]
            src = [reg[x] for x in cut]
            for x in cut:
                left[x] -= 1
                if not left[x] and x not in pinned:
                    free.append(reg[x])  # read before this instruction writes
            if n in pinned:
                reg[n] = base + pinned[n]
            elif not free:
                raise Unsupported(f"fpga: more than {DEPTH} live values")
            else:
                reg[n] = free.pop()
            frames.append((tt, (*src, *[0] * (4 - len(src))), reg[n], True))
            for u in users.get(n, ()):
                wait[u] -= 1
                if not wait[u]:
                    landing.setdefault(t + HAZARD, []).append(u)
            todo -= 1
        t += 1
        if len(frames) > DEPTH:
            raise Unsupported(f"fpga: the program needs more than {DEPTH} configuration frames")
    frames = frames or [(0, (0, 0, 0, 0), 0, False)]
    return Overlay(frames, len(pos), base, len(pinned), outs)


# ---------------------------------------------------------------- Verilog


def _lit(v: int, inputs: dict[int, int]) -> str:
    n = v >> 1
    s = "1'b0" if n == 0 else f"i[{inputs[n]}]" if n in inputs else f"n{n}"
    return f"~{s}" if v & 1 else s


def gates_verilog(c: Circuit, name: str, registered: bool = True) -> str:
    """The circuit as gates: Tier 2's dedicated module, one result a clock."""
    ins = {n: k for k, n in enumerate(c.net.inputs)}
    used, stack = set(), [o >> 1 for o in c.outs]
    while stack:
        n = stack.pop()
        if n not in used and c.net.gates[n][0] in ("and", "xor"):
            used.add(n)
            stack += [c.net.gates[n][1] >> 1, c.net.gates[n][2] >> 1]
    body = [f"  wire n{n} = {_lit(c.net.gates[n][1], ins)} {'&' if c.net.gates[n][0] == 'and' else '^'} {_lit(c.net.gates[n][2], ins)};" for n in sorted(used)]
    return _module(name, len(ins), [_lit(o, ins) for o in c.outs], body, registered)


def overlay_verilog(o: Overlay, name: str) -> str:
    """What the overlay computes when it runs `o`, as logic. The pipeline's
    delay is modelled, so a scheduling hazard shows up as a wrong function."""
    regs = {k: f"i[{k}]" for k in range(o.n_inputs)}
    body, pending = [], []
    for t, (tt, src, dst, we) in enumerate([*o.frames, *[(0, (0,) * 4, 0, False)] * HAZARD]):
        while pending and pending[0][0] <= t:
            _, d, v = pending.pop(0)
            regs[d] = v
        if we:
            a = [regs.get(s, "1'bx") for s in src]
            body.append(f"  wire [15:0] t{t} = 16'h{tt:04x}; wire f{t} = t{t}[{{{a[3]}, {a[2]}, {a[1]}, {a[0]}}}];")
            pending.append((t + HAZARD, dst, f"f{t}"))
    outs = [f"1'b{v}" if k == "const" else ("~" if inv else "") + (f"i[{v}]" if k == "in" else regs[o.out_base + v]) for k, v, inv in o.outs]
    return _module(name, o.n_inputs, outs, body, False)


def _module(name, n_in, outs, body, registered) -> str:
    clk, kind = ("input clk, ", "reg") if registered else ("", "wire")
    word = "{" + ", ".join(reversed(outs)) + "}"
    end = f"  always @(posedge clk) o <= {word};" if registered else f"  assign o = {word};"
    return "\n".join([f"module {name}({clk}input [{n_in - 1}:0] i, output {kind} [{len(outs) - 1}:0] o);", *body, end, "endmodule", ""])


__all__ = ["blast", "per_item", "map_luts", "schedule", "gates_verilog", "overlay_verilog", "Circuit", "Overlay", "IRError"]
