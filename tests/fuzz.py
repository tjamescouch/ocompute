"""Random well-typed graphs, for differential testing."""
import random

import numpy as np

from ocompute import ir
from ocompute.ir import f32, f64, fixed, gf, i32, i64, u1, u32, u64

CARRIERS = [f32, f64, i32, i64, u32, u64, u1, gf(2), gf(7), gf(65521), gf(2147483647), fixed(6, 10), fixed(16, 16)]


def sample(rng, d, shape):
    if d.kind == "float":
        return rng.uniform(-2, 2, shape).astype(d.storage)
    if d.kind == "bool":
        return rng.integers(0, 2, shape).astype(np.uint8)
    if d.kind == "gf":
        return rng.integers(0, d.param, shape).astype(np.uint32)
    if d.kind == "fixed":
        return rng.integers(-(1 << (d.bits - 1)), 1 << (d.bits - 1), shape).astype(np.int32)
    info = np.iinfo(d.storage)
    return rng.integers(info.min, info.max, shape, dtype=d.storage, endpoint=True)


def hostile(rng, d, shape):
    """Reals from the corners: NaN, infinities, signed zeros, the very large and small."""
    top = float(np.finfo(d.storage).max)
    return rng.choice([np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -2.5, 3.0, top, -top / 2, 1e-3], shape, p=[0.1] * 3 + [0.0875] * 8).astype(d.storage)


def random_graph(seed: int, d: ir.DType, size: int = 14, ns=(1, 2, 3, 5), ms=(1, 4, 6)):
    r = random.Random(seed)
    n, m = r.choice(ns), r.choice(ms)
    sig = [(d, (n, m)), (d, (m, n)), (d, (m,)), (d, (n, m))]

    def fn(*xs):
        pool = list(xs)

        def of(shape):
            c = [p for p in pool if p.shape == shape and p.dtype == d]
            return r.choice(c) if c else ir.broadcast(ir.const(1, d), shape)

        ops = sorted(ir._OPS_BY_KIND[d.kind] - {"eq", "lt", "log", "div", "sqrt", "exp"})
        ordered = d.kind not in ("bool", "gf")
        for _ in range(size):
            a = r.choice(pool)
            k = r.randrange(12)
            if k <= 4:
                op = r.choice(ops)
                if op in ir.BINARY:
                    v = ir.binary(op, a, of(a.shape))
                    v = ir.unary("tanh", v) if d.kind == "float" and op == "mul" else v
                else:
                    v = ir.unary(op, a, **({"n": r.randrange(d.bits)} if op in ("shl", "shr") else {}))
            elif k == 5:
                c = (a < of(a.shape)) if ordered else ir.equal(a, of(a.shape))
                v = ir.where(c, a, of(a.shape))
            elif k == 6 and a.ndim:
                v = ir.roll(a, r.randrange(7), r.randrange(a.ndim))
            elif k == 7 and a.ndim == 2:
                v = r.choice([lambda: a.T, lambda: ir.reshape(a, -1), lambda: a[r.randrange(a.shape[0])],
                              lambda: ir.concat([a, of(a.shape)], r.randrange(2)), lambda: a[:, ::2]])()
            elif k == 8 and a.ndim:
                red = [x for x in ("add", "min", "max", "xor", "and") if x in ir._OPS_BY_KIND[d.kind]]
                v = ir.reduce(r.choice(red), a, r.choice([None, 0, -1]))
            elif k == 9 and a.ndim == 2:
                s = [s for s, (p, t) in ir.SEMIRINGS.items() if {p, t} <= ir._OPS_BY_KIND[d.kind]]
                v = ir.contract(a, of((a.shape[1], r.choice([a.shape[0], a.shape[1]]))), r.choice(s))
            elif k == 10 and a.ndim:
                b = of(a.shape)
                op = r.choice([o for o in ("add", "xor", "min") if o in ir._OPS_BY_KIND[d.kind]])
                v = ir.iterate(lambda t, x, y: (ir.roll(ir.binary(op, x, y), 1), ir.where(ir.equal(t, ir.const(1, i32)), b, x)), (a, b), r.randrange(1, 4))[r.randrange(2)]
            elif k == 11 and a.ndim and ordered:
                v = ir.take(a, ir.arg_reduce(r.choice(["argmin", "argmax"]), a, 0), 0)
                if v.size > 4000 or v.ndim > 2:
                    continue
            else:
                continue
            pool.append(v)
        return pool[-1], r.choice(pool[4:] or pool)

    g, _ = ir.trace(fn, sig)
    rng = np.random.default_rng(seed)
    return g, [sample(rng, t, s) for t, s in sig]


def agree(got, want, d_tol=2e-4):
    for x, y in zip(got, want):
        assert x.shape == y.shape and x.dtype == y.dtype, (x.shape, y.shape, x.dtype, y.dtype)
        if y.dtype.kind == "f":
            tol = 1e-9 if y.dtype == np.float64 else d_tol
            np.testing.assert_allclose(x, y, rtol=tol, atol=tol * max(1.0, float(np.abs(y).max(initial=0))))
        else:
            np.testing.assert_array_equal(x, y)
