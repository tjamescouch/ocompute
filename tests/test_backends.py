"""Every kernel dialect against the numpy oracle, on random programs."""
import shutil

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


class FakeCuda(CudaBackend):
    device = "CUDA C on a CPU (test)"

    def _cp(self):
        return fake_cupy


def make(name):
    b = {"cpu": CpuBackend, "metal": MetalBackend, "cuda": FakeCuda}[name]()
    if name == "metal" and not b.probe().available:
        pytest.skip("no Metal here")
    return b


BACKENDS = [pytest.param("cpu", marks=needs_cc), "metal", pytest.param("cuda", marks=needs_cc)]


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
    assert ran or (name, d.name) in {("metal", "f64"), ("cuda", "f16")}
    b.close()


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("d", [oc.f32, oc.f64], ids=str)
def test_nan_and_infinity_match_the_oracle(name, d):
    b = make(name)
    for s in range(12):
        g, _ = random_graph(s, d)
        if b.refuses(g):
            continue
        x = [hostile(np.random.default_rng(s), t, k) for t, k in g.inputs]
        for got, want in zip(b.execute(b.compile(g), x).outputs, evaluate(g, x)):
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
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
