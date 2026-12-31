"""Every kernel dialect against the numpy oracle, on random programs."""
import ctypes
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import fake_cupy
import numpy as np
import pytest
from fuzz import CARRIERS, agree, hostile, random_graph

import ocompute as oc
from ocompute import codegen, swar
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.cuda import CudaBackend
from ocompute.backends.metal import MetalBackend
from ocompute.interp import evaluate

needs_cc = pytest.mark.skipif(not shutil.which("clang"), reason="clang is not installed")


def make(name):
    """`cuda` is the emitted CUDA C on a CPU; `nvidia` is the same back end on a real card."""
    if name == "cuda":
        return fake_cupy.backend()
    b = {"cpu": CpuBackend, "metal": MetalBackend, "nvidia": CudaBackend}[name]()
    if name != "cpu" and not (t := b.probe()).available:
        pytest.skip(t.reason)
    return b


BACKENDS = [pytest.param("cpu", marks=needs_cc), "metal", pytest.param("cuda", marks=needs_cc), "nvidia"]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("d", [*CARRIERS, oc.f16], ids=str)
def test_matches_the_oracle(name, d):
    b = make(name)
    ran = 0
    for s in range(8):
        g, x = random_graph(s, d)
        if b.refuses(g):
            continue
        agree(b.execute(b.compile(g), x).outputs, evaluate(g, x), 5e-2 if d is oc.f16 else 2e-4)
        ran += 1
    assert ran or (name, d.name) == ("metal", "f64")
    b.close()


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("d", [oc.f16, oc.f32, oc.f64], ids=str)
def test_nan_and_infinity_match_the_oracle(name, d):
    b = make(name)
    for s in (*range(12), *([30] if d is oc.f16 else [])):  # 30 has a product with terms past the top of f16
        g, _ = random_graph(s, d)
        if b.refuses(g):
            continue
        x = [hostile(np.random.default_rng(s), t, k) for t, k in g.inputs]
        for got, want in zip(b.execute(b.compile(g), x).outputs, evaluate(g, x)):
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    b.close()


@pytest.mark.parametrize("name", BACKENDS)
def test_f16_sums_are_kept_in_something_wider(name):
    """In f16 a count of ones stops at 2048, and a part of a sum can overflow where the whole does not."""
    b = make(name)
    ones = np.ones((3, 6000), np.float16)
    big = np.tile(np.array([6e4, 6e4, -6e4, -6e4], np.float16), (32, 1))
    g, _ = oc.trace(lambda a, c: (a.sum(1), c.sum(1), c @ oc.broadcast(oc.const(1, oc.f16), (4, 32)), c @ oc.broadcast(oc.const(1, oc.f16), (4, 2))),
                    [(oc.f16, ones.shape), (oc.f16, big.shape)])
    for got, want in zip(b.execute(b.compile(g), [ones, big]).outputs, evaluate(g, [ones, big])):
        np.testing.assert_array_equal(got, want)
    b.close()


@pytest.mark.parametrize("name", BACKENDS)
def test_long_sums_and_many_outputs(name):
    """Past the size where a sum is cut in chunks, and in chunks of chunks; and loops with several states."""
    b = make(name)
    r = np.random.default_rng(8)
    for d, s, axis in ((oc.i32, (3 << 19,), None), (oc.i32, (3, 70001), 1), (oc.gf(65521), (5, 2, 4099), (1, 2)), (oc.i32, (4099, 5), 0)):
        g, _ = oc.trace(lambda a: (a.sum(axis), a.max(axis) if d is oc.i32 else a.sum()), [(d, s)])
        x = r.integers(0, 65521, s).astype(d.storage)
        for got, want in zip(b.execute(b.compile(g), [x]).outputs, evaluate(g, [x])):
            np.testing.assert_array_equal(got, want)
    g, _ = oc.trace(lambda a, c: (*oc.iterate(lambda t, x, y, z: (x + y, y ^ z, z - x + t), (a, c, a), 9), *(a * k + c for k in range(2, 80))), [(oc.i32, (70,))] * 2)
    x = [r.integers(-99, 99, 70).astype(np.int32) for _ in "ab"]
    for got, want in zip(b.execute(b.compile(g), x).outputs, evaluate(g, x)):
        np.testing.assert_array_equal(got, want)
    b.close()


def life(steps):
    def f(a):
        def turn(t, s):
            n = sum(oc.cast(oc.roll(oc.roll(s, i, 0), j, 1), oc.i32) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
            return oc.equal(n, oc.const(3, oc.i32)) | (oc.equal(n, oc.const(2, oc.i32)) & s)
        return oc.iterate(turn, a, steps)
    return f


def parity(steps):
    return lambda a: oc.iterate(lambda t, s: oc.roll(s, 1, 0) ^ oc.roll(s, -1, 1) ^ s, a, steps)


@pytest.mark.parametrize("name", BACKENDS)
def test_life_is_right(name):
    b = make(name)
    x = np.random.default_rng(3).integers(0, 2, (64, 128)).astype(np.uint8)
    g, _ = oc.trace(life(9), [(oc.u1, x.shape)])
    np.testing.assert_array_equal(b.execute(b.compile(g), [x]).outputs[0], evaluate(g, [x])[0])


@pytest.mark.parametrize("name", BACKENDS)
def test_swar_packs_and_is_right(name):
    b = make(name)
    x = np.random.default_rng(4).integers(0, 2, (32, 192)).astype(np.uint8)
    g, _ = oc.trace(parity(7), [(oc.u1, x.shape)])
    assert swar.packable(g)
    art = b.compile(g)
    assert "swar64" in art.label
    np.testing.assert_array_equal(b.execute(art, [x]).outputs[0], evaluate(g, [x])[0])


def counts(a):
    """Bits counted, shifted and compared in every way that packs."""
    def turn(t, s):
        n = sum(oc.cast(oc.roll(s, i, k), oc.i32) for i in (-65, -1, 0, 1, 64, 70) for k in (0, 1))
        two = oc.roll(n, 3, 1) + n + 5
        return ((n < 6) & (two < oc.roll(two, 1, 0))) | (n == 7) | oc.cast(n, oc.u1) & (two == 17)
    return oc.iterate(turn, a, 3)


@pytest.mark.parametrize("name", BACKENDS)
def test_packed_counts_are_right(name):
    b = make(name)
    x = np.random.default_rng(5).integers(0, 2, (32, 192)).astype(np.uint8)
    g, _ = oc.trace(counts, [(oc.u1, x.shape)])
    assert swar.packable(g)
    np.testing.assert_array_equal(b.execute(b.compile(g), [x]).outputs[0], evaluate(g, [x])[0])


@needs_cc
@pytest.mark.parametrize("d", CARRIERS, ids=str)
def test_long_rows_match_the_oracle(d):
    """Sizes past every block, chunk and thread threshold of the C emitter."""
    b = CpuBackend()
    for s in range(6):
        g, x = random_graph(s, d, ns=(3, 17, 50), ms=(16, 21, 700, 1100))
        agree(b.execute(b.compile(g), x).outputs, evaluate(g, x))
    b.close()


@needs_cc
def test_exp_and_log_are_within_an_ulp_or_so(tmp_path):
    D = codegen.DIALECTS["c"]
    (tmp_path / "m.c").write_text(D.header + "".join(f"void v{f}(const float* a, float* o, long n) {{ for (long i = 0; i < n; ++i) o[i] = oc_{f}f(a[i]); }}\n" for f in ("exp", "log")))
    subprocess.run(["clang", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-o", tmp_path / "m.so", tmp_path / "m.c", "-lm"], check=True)
    lib = ctypes.CDLL(str(tmp_path / "m.so"))
    x = np.arange(0, 1 << 32, 997, np.uint64).astype(np.uint32).view(np.float32)
    x = np.concatenate([x, np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 88.72284, 88.7229, -103.9, -104.1, 1e-45], np.float32)])
    for f in ("exp", "log"):
        got = np.empty_like(x)
        getattr(lib, "v" + f)(x.ctypes.data_as(ctypes.c_void_p), got.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(x.size))
        with np.errstate(all="ignore"):
            want = getattr(np, f)(x.astype(np.float64))
            near = want.astype(np.float32)
            fine = np.isfinite(near)
            np.testing.assert_array_equal(got[~fine], near[~fine])
            assert (np.abs(got - want)[fine] <= 1.01 * np.spacing(np.abs(near[fine]))).all()


@needs_cc
def test_callers_that_share_the_pool_do_not_deadlock():
    b = CpuBackend()
    f = lambda a: oc.iterate(lambda t, s: (oc.roll(s, 1, 0) + oc.roll(s, -1, 1)) ^ s, a, 40)  # noqa: E731
    g, _ = oc.trace(f, [(oc.i32, (256, 256))])
    art, x = b.compile(g), np.random.default_rng(6).integers(-99, 99, (256, 256)).astype(np.int32)
    want = evaluate(g, [x])[0]
    with ThreadPoolExecutor(12) as pool:
        for out in pool.map(lambda _: b.execute(art, [x]).outputs[0], range(60), timeout=60):
            np.testing.assert_array_equal(out, want)
    b.close()


# A check that cannot fail proves nothing: break the emitter, and expect to hear.
@needs_cc
@pytest.mark.parametrize("dialect,old,new", [("c", "* b % p", "* b % (p + 1u)"), ("c", "<< s) >> s", "<< s) >> (s - 1)")])
def test_a_planted_emitter_bug_is_caught(monkeypatch, dialect, old, new):
    D = codegen.DIALECTS[dialect]
    good = D.helpers()
    assert old in good
    monkeypatch.setattr(type(D), "helpers", lambda self: good.replace(old, new))
    b, wrong = CpuBackend(), 0
    for s in range(12):
        for d in (oc.gf(7), oc.fixed(6, 10)):
            g, x = random_graph(s, d)
            try:
                agree(b.execute(b.compile(g), x).outputs, evaluate(g, x))
            except AssertionError:
                wrong += 1
    assert wrong
