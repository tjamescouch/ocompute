"""One test, at least, for each fault found in review. Each failed before its fix."""
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np
import pytest
from fuzz import agree, random_graph
from test_backends import BACKENDS, make
from test_remote import WORKER

import ocompute as oc
from ocompute.backends.base import BackendError
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.codegen import DIALECTS, lower
from ocompute.interp import eval_op, evaluate
from ocompute.ir import Graph
from ocompute.runtime import Runtime

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAN, INF = float("nan"), float("inf")


class Bent(OracleBackend):
    """The oracle's arithmetic under another name, then bent."""

    def __init__(self, name="bent", bend=lambda o: o, off_lan=False, auto=True, caps=("fp64", "exact")):
        super().__init__()
        self.name = self.label = name
        self.bend, self.off_lan, self.auto, self.capabilities = bend, off_lan, auto, frozenset(caps)
        self.ops_per_s, self.runs, self.fail, self.policies = 1e12, 0, False, []

    def compile(self, g, tier=1):
        a = super().compile(g, tier)
        a.label = self.name
        return a

    def execute_with(self, art, inputs, policy):
        self.policies.append(policy)
        return self.execute(art, inputs)

    def execute(self, art, inputs):
        self.runs += 1
        if self.fail:
            raise BackendError("boom", retryable=True)
        r = super().execute(art, inputs)
        r.outputs = [np.asarray(self.bend(np.array(o))).astype(o.dtype) for o in r.outputs]
        return r


@pytest.fixture
def world():
    made = []

    def build(*backends):
        made.append(Runtime(list(backends)))
        return made[-1]

    yield build
    for r in made:
        r.close()


def jit(fn, rt, via="auto"):
    return oc.omnijit(fn, rt=rt, via=via)


double = lambda a: a * 2  # noqa: E731
F32 = lambda *v: np.array(v, np.float32)  # noqa: E731

# ---------------------------------------------------------------- 1. independence


def test_a_target_never_vouches_for_itself(world):
    f = jit(double, world(Bent(bend=lambda o: o + 1)))
    for via in ("auto", "(auto, strict=false)"):
        with pytest.raises((ValueError, oc.RoutingError)):
            f(F32(1, 2)).verify(via)


def test_a_referee_cannot_fall_back_to_the_target_it_checks(world):
    broken = Bent("broken", auto=False)
    broken.fail = True
    rt = world(Bent(bend=lambda o: o + 1), broken)
    w = jit(double, rt)(F32(1, 2))
    with pytest.raises((ValueError, oc.RoutingError, BackendError)):
        w.verify("(broken, strict=false)")
    rt.register(Bent("other"))
    v = w.verify("(broken, strict=false)")
    assert v.trust == "DISAGREE" and v.evidence[-1].detail["by"] == "other"
    assert jit(double, world(Bent(), Bent("other")))(F32(1, 2)).verify("auto").evidence[-1].detail["by"] == "other"


def test_the_interpreter_does_not_vouch_for_itself_under_another_name(world):
    rt = world(OracleBackend(), CpuBackend(oracle=True))  # a machine with no C compiler
    w = jit(double, rt, "cpu")(F32(1, 2))
    assert w.provenance[0].label == "cpu-numpy" and w.verify().trust == "UNVERIFIED"


# ---------------------------------------------------------------- 2. the comparison


@pytest.mark.parametrize("x,fn,bend", [
    (np.array([2**59], np.uint64), lambda a: a + a, lambda o: o + np.uint64(1)),
    (np.array([2**60], np.int64), lambda a: a + a, lambda o: o + np.int64(1)),
    (np.full(3, 3e-5, np.float32), double, lambda o: o * 0),
    (np.full(3, 3e-30, np.float64), double, lambda o: o * 0),
    (F32(1e6, 1e-3), double, lambda o: np.where(o < 1, 0, o)),
], ids=["u64", "i64", "small-f32", "small-f64", "small-beside-large"])
def test_a_wrong_answer_is_seen_at_any_size(world, x, fn, bend):
    rt = world(Bent(bend=bend), OracleBackend())
    assert jit(fn, rt)(x).verify().trust == "DISAGREE"
    rt.router.backends["bent"].bend = lambda o: o
    rt = world(Bent(), OracleBackend())
    assert jit(fn, rt)(x).verify().trust == "AGREE"


@pytest.mark.parametrize("d,by", [(oc.f16, 1.015), (oc.f32, 1 + 9e-5), (oc.f64, 1 + 9e-10)], ids=["f16", "f32", "f64"])
def test_a_small_error_that_rounding_cannot_explain_is_a_fault(world, d, by):
    """Doubling is exact, so even an error under the flat tolerance is a fault."""
    x = np.linspace(1, 2, 64).astype(d.storage)
    assert jit(double, world(Bent(bend=lambda o: o * by), OracleBackend()))(x).verify().trust == "DISAGREE"
    assert jit(double, world(Bent(), OracleBackend()))(x).verify().trust == "AGREE"


def test_one_loose_input_does_not_loosen_another_output(world):
    rt = world(Bent(bend=lambda o: o * 1.01 if o.dtype == np.float64 else o), OracleBackend())
    w = jit(lambda a, b: (a * 2, b + b), rt)(np.ones(3), np.ones(3, np.float16))
    assert w.verify().trust == "DISAGREE"


# ---------------------------------------------------------------- 3. == and !=


def test_equality_is_traced(world):
    rt = world(CpuBackend(), OracleBackend())
    a, b = np.arange(3, dtype=np.int32), np.array([0, 5, 2], np.int32)
    w = jit(lambda a, b: (a == b, a != b, a == 2, 2 != a), rt)(a, b)
    for got, want in zip(w.value, (a == b, a != b, a == 2, a != 2)):
        np.testing.assert_array_equal(got, want)
    with pytest.raises(oc.IRError, match="truth value"):
        jit(lambda a, b: a * 10 if a == b else a, rt)(a, b)
    with pytest.raises(oc.IRError):
        jit(lambda a: a if a == None else a * 2, rt)(a)  # noqa: E711
    d = oc.derivative(lambda x: x * x if x == 1 else x)
    with pytest.raises(oc.IRError, match="truth value"):
        jit(d, rt)(a, a)
    assert len({n for n in oc.trace(lambda a: a + a * 2, [(oc.i32, (3,))])[0].nodes}) == 5  # nodes still hash


# ---------------------------------------------------------------- 4. int64


@pytest.mark.parametrize("name", BACKENDS)
def test_int64_is_int64(name):
    x = np.array([100000, -3, 2**40, -(2**63)])
    fn = lambda a: (a * a, a >> 3, abs_(a), oc.cast(a, oc.f32), oc.cast(a, oc.gf(7)), a.min(), a - 1)  # noqa: E731
    abs_ = lambda a: oc.unary("abs", a)  # noqa: E731
    g, _ = oc.trace(fn, [(oc.i64, x.shape)])
    b = make(name)
    want = [x * x, x >> 3, np.abs(x), x.astype(np.float32), (x % 7).astype(np.uint32), x.min(), x - 1]
    agree(evaluate(g, [x]), want)
    agree(b.execute(b.compile(g), [x]).outputs, want)


def test_numpys_default_integer_is_not_narrowed(world):
    rt = world(CpuBackend(), OracleBackend())
    square = jit(lambda a: a * a, rt)
    for x in (np.array([100000]), 100000):
        w = square(x)
        np.testing.assert_array_equal(w.value, np.asarray(x) * np.asarray(x))
        assert w.value.dtype == np.int64
    with pytest.raises(oc.IRError, match="i64 and i32"):
        jit(lambda a, b: a + b, rt)(np.arange(3), np.arange(3, dtype=np.int32))


@pytest.mark.parametrize("name", BACKENDS)
def test_int64_matches_the_oracle(name):
    b = make(name)
    for s in range(12):
        g, x = random_graph(s, oc.i64)
        agree(b.execute(b.compile(g), x).outputs, evaluate(g, x))


# ---------------------------------------------------------------- 5. rented machines


RENT = """
import os, signal, sys
import numpy as np, ocompute as oc
b = oc.CloudBackend("gpu", {worker!r}, rate=1.0, session_budget=5, teardown=["touch", {flag!r}])
oc.runtime().register(b)
print(oc.omnijit(lambda a: a * 2, via="gpu(budget=2)")(np.arange(3.0)).value, flush=True)
{end}
"""


@pytest.mark.parametrize("end,code", [("", 0), ("raise SystemExit(3)", 3), ("1 / 0", 1), ("os._exit(4)", 4), ("b.close()", 0),
                                      ("os.kill(os.getpid(), signal.SIGTERM)", -15), ("os.kill(os.getpid(), signal.SIGKILL)", -9)],
                         ids=["end", "exit", "exception", "_exit", "close", "SIGTERM", "SIGKILL"])
def test_a_rented_machine_is_torn_down_however_the_script_ends(tmp_path, end, code):
    flag = tmp_path / "down"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-c", RENT.format(worker=WORKER, flag=str(flag), end=end)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == code and "[0. 2. 4.]" in r.stdout, r.stderr
    stop = time.monotonic() + 10
    while not flag.exists() and time.monotonic() < stop:
        time.sleep(0.05)
    assert flag.exists()


def test_a_teardown_runs_once_and_its_failure_is_said(tmp_path, world, capfd):
    log = tmp_path / "log"
    b = oc.CloudBackend("gpu", WORKER, rate=1.0, session_budget=5, teardown=["sh", "-c", f"echo x >> {log}; exit 7"])
    rt = world(b)
    jit(double, rt, "gpu(budget=1)")(F32(1))
    b.close()
    b.close()
    time.sleep(1)
    assert log.read_text() == "x\n" and "teardown" in capfd.readouterr().err


# ---------------------------------------------------------------- 6. quarantine


def test_a_kernel_known_to_be_wrong_is_not_used_again(world):
    rt = world(Bent(bend=lambda o: o + 1), Bent("other"), OracleBackend())
    f = jit(double, rt, "bent")
    assert f(F32(1, 2)).verify().trust == "DISAGREE"
    w = f(F32(1, 2))
    np.testing.assert_array_equal(w.value, [2, 4])
    assert w.provenance[0].target == "other" and any("bent" in n and "disagreed" in n for n in w.notes)
    with pytest.raises(BackendError, match="disagreed"):
        jit(double, rt, "(bent, strict=true)")(F32(1, 2))


def test_when_two_targets_differ_neither_is_blamed_but_it_is_said(world):
    rt = world(Bent(), Bent("wrong", lambda o: o + 1), OracleBackend())
    f = jit(double, rt, "bent")
    assert f(F32(1, 2)).verify("wrong").trust == "DISAGREE"
    w = f(F32(1, 2))
    assert w.provenance[0].target == "bent" and any("disagreed" in n for n in w.notes)


@pytest.mark.parametrize("bad", ["a", "b"])
def test_a_fault_in_a_pipeline_is_pinned_on_the_stage_that_made_it(world, bad):
    rt = world(*(Bent(n, (lambda o: o + 1) if n == bad else lambda o: o) for n in "ab"), OracleBackend())
    f = jit(lambda a: (a * 2 + 3) * a, rt, "pipeline(a, b)")
    x = np.arange(4, dtype=np.int32)
    assert f(x).verify().trust == "DISAGREE"
    assert {t for _, t in rt.jit.wrong} == {bad} and not rt.jit.suspects
    w = f(x)
    assert bad not in {r.target for r in w.provenance} and any("disagreed" in n for n in w.notes)
    np.testing.assert_array_equal(w.value, (x * 2 + 3) * x)


def test_a_fault_that_does_not_show_again_is_pinned_on_nobody(world):
    b = Bent("b", lambda o: o + 1)
    rt = world(Bent("a"), b, OracleBackend())
    f = jit(lambda a: (a * 2 + 3) * a, rt, "pipeline(a, b)")
    w = f(np.arange(4, dtype=np.int32))
    b.bend = lambda o: o
    assert w.verify().trust == "DISAGREE" and not rt.jit.wrong
    assert any("which was wrong is not known" in n for n in f(np.arange(4, dtype=np.int32)).notes)


# ---------------------------------------------------------------- 7. false alarms


def nudge(o):
    return ~o.astype(bool) if o.dtype == np.uint8 else o


def test_a_tie_that_rounding_decides_is_not_a_fault(world):
    rt = world(Bent(bend=nudge), OracleBackend())
    f = jit(lambda a: a.sum(1) < 6.4, rt)
    w = f(np.full((4, 64), 0.1, np.float32)).verify()
    assert w.trust == "UNVERIFIED" and w.evidence[-1].status == "UNDECIDED"
    assert not any("disagreed" in n for n in f(np.full((4, 64), 0.1, np.float32)).notes)
    assert f(np.full((4, 64), 0.2, np.float32)).verify().trust == "DISAGREE"  # nowhere near a tie
    pick = jit(lambda a: oc.where(a.sum(1) < 6.4, a[:, 0] * 100, a[:, 0]), world(CpuBackend(), OracleBackend()))
    assert pick(np.full((4, 64), 0.1, np.float32)).verify().trust in ("AGREE", "UNVERIFIED")


def test_overflow_is_what_f32_says_it_is(world):
    rt = world(CpuBackend(), OracleBackend())
    for fn in (lambda a: a * a, lambda a: a * a / a, lambda a: a * a - a * a * 2, lambda a: a * a < 1e38):
        assert jit(fn, rt, "cpu")(F32(1e30, 2.0)).verify().trust == "AGREE"
    big, swap = np.array([1.5e308, 1.5e308, -INF]), Bent(bend=lambda o: np.where(np.isnan(o), -INF, o))
    w = jit(lambda a: a.sum(), world(swap, OracleBackend()))(big).verify()  # nan or -inf, by the order of adding
    assert w.trust in ("UNVERIFIED", "AGREE")
    bad = world(Bent(bend=lambda o: np.where(np.isinf(o), 0, o)), OracleBackend())
    assert jit(lambda a: a * a, bad)(F32(1e30)).verify().trust == "DISAGREE"


@pytest.mark.parametrize("name", ["cpu", "metal"])
def test_correct_f32_programs_are_never_called_wrong(name, world):
    b = make(name)
    rt = world(b, OracleBackend())
    said = {"AGREE": 0, "UNVERIFIED": 0, "DISAGREE": 0}
    for s in range(60):
        g, x = random_graph(s, oc.f32)
        said[rt.run(g, x, name, False).verify().trust] += 1
    assert said["DISAGREE"] == 0 and said["AGREE"] >= 50, said


@pytest.mark.parametrize("name", ["cpu", "metal"])
@pytest.mark.parametrize("d", [oc.f16, oc.f32, oc.f64], ids=str)
def test_no_correct_function_is_called_wrong(name, d, world):
    """Every elementary function over its useful range, and sums, divisions and products of them."""
    b = make(name)
    rt = world(b, OracleBackend())
    u = oc.unary
    fns = [lambda x: u("exp", x), lambda x: u("log", u("abs", x) + 0.01), lambda x: u("sqrt", u("abs", x)), lambda x: u("tanh", x), lambda x: u("sin", x), lambda x: u("cos", x),
           lambda x: 1.0 / (x * x + 0.1), lambda x: (x / 3.0).sum(0), lambda x: (x * x).sum(), lambda x: x @ x.T, lambda x: u("exp", -x * x) * u("sin", x) / (1.0 + u("exp", x))]
    for scale in (0.01, 1.0, 4.0):
        x = (np.random.default_rng(0).normal(size=(48, 48)) * scale).astype(d.storage)
        for i, fn in enumerate(fns):
            g, _ = oc.trace(fn, [(d, x.shape)])
            if not b.refuses(g) and (d is not oc.f64 or "fp64" in b.capabilities):
                w = rt.run(g, [x], name).verify()
                assert w.trust != "DISAGREE", (i, scale, w.evidence[-1].detail)


def test_wrong_f32_programs_are_still_caught(world):
    rt = world(Bent(bend=lambda o: o * 1.01 if o.dtype == np.float32 else o), OracleBackend())
    r = np.random.default_rng(0)
    a = (r.normal(size=(40, 40)) / 40**0.5).astype(np.float32)

    def deep(a):
        x = a
        for _ in range(6):
            x = oc.unary("tanh", x @ a + x)
        return x

    assert jit(deep, rt)(a).verify().trust == "DISAGREE"


# ---------------------------------------------------------------- 8 and 9. what verify may do


def test_verify_spends_nothing_more_off_the_lan(world):
    c = Bent("cloud", off_lan=True, auto=False)
    rt = world(c, Bent("near"), OracleBackend())
    x = oc.array([1, 2, 3], oc.gf(7))
    w = jit(lambda a: a * a, rt, "cloud(budget=1)")(x).verify()
    assert w.trust == "AGREE" and c.runs == 1 and "points" not in w.evidence[-1].detail
    assert "budget" in w.evidence[-1].detail["points_skipped"]
    w = jit(lambda a: a * a, rt, "near")(x).verify("cloud(budget=1)")
    assert w.trust == "AGREE" and c.runs == 2


def test_extra_points_keep_the_options_of_the_first_run(world):
    b = Bent("ring", auto=False)
    jit(lambda a: a * a, world(b, OracleBackend()), "ring(peers=3)")(oc.array([1, 2], oc.gf(7))).verify()
    assert len(b.policies) == 3 and all(p.opt("peers") == 3 for p in b.policies)


def test_an_answer_survives_a_check_that_cannot_run(world):
    bad = Bent("metal")
    bad.fail = True
    rt = world(bad, Bent("cpu"))
    w = jit(double, rt, "(metal, verify=cpu)")(F32(1, 2))
    np.testing.assert_array_equal(w.value, [2, 4])
    assert w.trust == "UNVERIFIED" and any("not checked" in n for n in w.notes)
    for via, err in (("(cpu, verify=cpu)", ValueError), ("(cpu, verify=nobody)", oc.RoutingError)):
        n = rt.router.backends["cpu"].runs
        with pytest.raises(err):
            jit(double, rt, via)(F32(1, 2))
        assert rt.router.backends["cpu"].runs == n  # refused before running


# ---------------------------------------------------------------- 10 and 11. NaN and casts


A = [NAN, 1, NAN, 0.5, INF, -INF, 3]
B = [1, NAN, NAN, 1, 1, NAN, 3]


@pytest.mark.parametrize("name", ["oracle", *BACKENDS])
@pytest.mark.parametrize("d", [oc.f32, oc.f64], ids=str)
def test_nan_means_the_same_everywhere(name, d):
    b = OracleBackend() if name == "oracle" else make(name)
    a, c = (np.array(v, d.storage) for v in (A, B))
    fn = lambda x, y: (x <= y, x >= y, x < y, x > y, x == y, x != y, oc.binary("min", x, y), oc.binary("min", y, x), oc.binary("max", x, y), oc.binary("max", y, x),  # noqa: E731
                       x.min(), x.max(), y.min(), oc.arg_reduce("argmin", x), oc.arg_reduce("argmax", y), x[3:].min(), oc.arg_reduce("argmin", x[3:]),
                       oc.contract(oc.reshape(x[3:], (1, 4)), oc.reshape(y[3:], (4, 1)), "min_plus"), x[:1].min())
    g, _ = oc.trace(fn, [(d, a.shape)] * 2)
    if b.refuses(g):
        pytest.skip(b.refuses(g))
    with np.errstate(all="ignore"):
        want = [a <= c, a >= c, a < c, a > c, a == c, a != c, np.minimum(a, c), np.minimum(c, a), np.maximum(a, c), np.maximum(c, a), a.min(), a.max(), c.min(),
                a.argmin(), c.argmax(), a[3:].min(), a[3:].argmin(), (a[3:] + c[3:]).min(keepdims=True)[None], a[0]]
    for got, w, o in zip(b.execute(b.compile(g), [a, c]).outputs, want, g.outputs):
        np.testing.assert_array_equal(got, np.asarray(w).astype(o.dtype.storage))


def test_a_long_reduction_keeps_its_nan():
    x = np.ones(5000, np.float32)
    x[4017] = NAN
    g, _ = oc.trace(lambda a: (a.min(), a.max()), [(oc.f32, (5000,))])
    b = make("cpu")
    assert all(np.isnan(o) for o in b.execute(b.compile(g), [x]).outputs + evaluate(g, [x]))


@pytest.mark.parametrize("name", ["oracle", *BACKENDS])
@pytest.mark.parametrize("s", [oc.f16, oc.f32, oc.f64], ids=str)
def test_casts_from_reals_saturate(name, s):
    b = OracleBackend() if name == "oracle" else make(name)
    with np.errstate(over="ignore"):
        x = np.array([3e9, -3e9, 5e9, 1e30, -1e30, INF, -INF, NAN, -1.0, -0.5, 2.7, -2.7, 65504], s.storage)
    to = [oc.i32, oc.u32, oc.i64, oc.u64, oc.fixed(16, 16), oc.fixed(6, 10)]
    for d in to:
        g, _ = oc.trace(lambda a: oc.cast(a, d), [(s, x.shape)])
        if b.refuses(g):
            pytest.skip(b.refuses(g))
        k = 1 << d.param if d.kind == "fixed" else 1
        lo, hi = (0, 2**d.bits - 1) if d.kind == "uint" else (-(2 ** (d.bits - 1)), 2 ** (d.bits - 1) - 1)
        rnd = (lambda v: v // 1) if d.kind == "fixed" else int
        want = [0 if np.isnan(v) else lo if v * k <= lo else hi if v * k >= hi else int(rnd(float(v) * k)) for v in x.tolist()]
        np.testing.assert_array_equal(b.execute(b.compile(g), [x]).outputs[0], np.array(want, object).astype(d.storage), err_msg=str(d))


# ---------------------------------------------------------------- 12. the cache


def test_the_cache_is_bounded_and_never_stale(world):
    b = CpuBackend()
    rt = world(b, OracleBackend())
    rt.jit.max_entries = 8
    k = 0.0
    f = jit(lambda a: a * k, rt, "cpu")
    x = np.ones(3)
    for i in [*range(20), 3, 3]:
        k = i + 0.5
        np.testing.assert_array_equal(f(x).value, x * k)
    assert len(rt.jit.entries) <= 8 and f(x).provenance[0].cached
    assert len(os.listdir(b.dir.name)) <= 16


def test_eviction_does_not_forgive_a_wrong_kernel(world):
    rt = world(Bent(bend=lambda o: o + 1), Bent("other"), OracleBackend())
    rt.jit.max_entries = 2
    jit(double, rt, "bent")(F32(1)).verify()
    for i in range(5):
        jit(lambda a: a * (i + 3.0), rt, "other")(F32(1))
    assert jit(double, rt, "bent")(F32(1)).provenance[0].target == "other"


# ---------------------------------------------------------------- 13. graphs from outside


def _good():
    def fn(a, b, i):
        c = oc.concat([a, a[:, ::2]], 1)
        s = oc.iterate(lambda t, x: oc.roll(x, 1, 0) * 2 + b.T[:4, :4].sum() + t, a, 3)
        return c.T, s @ b, oc.arg_reduce("argmin", a), oc.take(a, i, 0), oc.where(a < 1, a, a << 2), oc.cast(a, oc.f32), a.max(0)

    return json.loads(oc.trace(fn, [(oc.i32, (4, 4)), (oc.i32, (4, 5)), (oc.i32, (2,))])[0].to_json())


def test_a_graph_survives_the_wire():
    j = json.dumps(_good())
    assert Graph.from_json(j).to_json() == j
    for d in (oc.f32, oc.i32, oc.u1, oc.gf(7), oc.fixed(6, 10)):
        for s in range(25):
            g, _ = random_graph(s, d)
            assert Graph.from_json(g.to_json(), g.hash).hash == g.hash


def _mutants():
    def each(nodes, path=()):
        for i, n in enumerate(nodes):
            yield (*path, i), n
            if "body" in n:
                yield from each(n["body"]["nodes"], (*path, i))

    def at(j, path):
        for i in path[:-1]:
            j = j["nodes"][i]["body"]
        return j["nodes"][path[-1]]

    for path, n in each(_good()["nodes"]):
        edits = [("shape", [s * 1024 for s in n["shape"]] or [4096]), ("shape", [*n["shape"], 1]), ("dtype", "u64" if n["dtype"] != "u64" else "i32"), ("args", [-1] * len(n["args"]) or [0])]
        edits += [(("attrs", k), v) for k in n["attrs"] for v in (10**6, -7, "x", None, [9, 9])]
        for key, v in edits:
            j = _good()
            m = at(j, path)
            if isinstance(key, tuple):
                if m["attrs"][key[1]] == v or (key[1] == "steps" and v == 10**6):
                    continue
                m["attrs"][key[1]] = v
            else:
                if m[key] == v:
                    continue
                m[key] = v
            yield f"{n['op']}{path}.{key}={v}", j


def test_a_graph_that_lies_is_refused():
    took, tried, known = [], 0, Graph.from_json(json.dumps(_good())).hash
    x = [np.arange(16, dtype=np.int32).reshape(4, 4), np.arange(20, dtype=np.int32).reshape(4, 5), np.array([0, 3], np.int32)]
    for name, j in _mutants():
        tried += 1
        try:
            g = Graph.from_json(json.dumps(j))
        except oc.IRError:
            continue
        took.append(name)  # allowed only if it is a different program that tells the truth
        assert g.hash != known, name
        env = {}
        for n in g.nodes:
            if n.op in ("input", "loop", "proj"):
                env[n.hash] = x[n.attr("index")] if n.op == "input" else evaluate(Graph(g.inputs, (n,)), x)[0] if n.op == "proj" else None
                continue
            env[n.hash] = eval_op(n, [env[a.hash] for a in n.args])
            assert env[n.hash].shape == n.shape, name
    assert tried > 150 and len(took) < 6, (tried, took)
    for edit in (lambda j: j["inputs"][0].__setitem__(1, [2, 2]), lambda j: j["outputs"].append(-1), lambda j: j["outputs"].append(999), lambda j: j.pop("inputs"),
                 lambda j: j["nodes"][0].pop("attrs"), lambda j: j["nodes"][0].__setitem__("op", "exec")):
        j = _good()
        edit(j)
        with pytest.raises(oc.IRError):
            Graph.from_json(json.dumps(j))
    j = json.loads(oc.trace(lambda a: a & oc.const(np.array([True, False]), oc.u1), [(oc.u1, (2,))])[0].to_json())
    next(n for n in j["nodes"] if n["op"] == "const")["data"] = "AgA="  # a "bool" of 2
    with pytest.raises(oc.IRError):
        Graph.from_json(json.dumps(j))


# ---------------------------------------------------------------- 14. the README


def test_the_readme_tells_the_truth():
    text = (ROOT / "README.md").read_text()
    assert "Early-stage" not in text and "under active design" not in text and "exact over any carrier" not in text
    first = text[: text.index("\n## ")]
    pics = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", first)
    assert pics and all((ROOT / p).read_bytes()[:4] == b"\x89PNG" for p in pics)
    code = re.search(r"```python\n(.*?)```", text, re.S)[1]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0 and "trust: AGREE" in r.stdout, r.stderr


# ---------------------------------------------------------------- found on the way


def test_no_variable_takes_the_name_of_a_type():
    def f(a):
        return sum(oc.roll(oc.roll(a, i, 0), j, 1) for i in range(5) for j in range(5))

    for name, d in DIALECTS.items():
        text = "".join(k.source for k in lower(oc.trace(f, [(oc.i32, (7, 9))])[0], name).kernels())
        made = set(re.findall(r"(?:let|const|uint|int|var) (\w+) (?:: \w+ )?=", text))
        assert len(made) > 40 and not made & {*d.types, *d.types.values()}, name


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("d", [oc.i32, oc.i64], ids=str)
def test_signed_overflow_wraps_whatever_follows_it(name, d):
    """A compiler may assume that signed overflow never happens, and so that a square is never negative."""
    top, r = 2 ** (d.bits - 1), np.random.default_rng(0)
    x = np.array([*r.integers(-top, top - 1, 500), -top, top - 1, 0, -1], d.storage)
    fn = lambda a: ((a * a) >> 4, a * a < 0, (a + 1) > a, (a - 1) < a, -a < 0, oc.unary("abs", a) < 0, (a << 1) >> 1, (a * a).sum() >> 3)  # noqa: E731
    g, _ = oc.trace(fn, [(d, x.shape)])
    b = make(name)
    agree(b.execute(b.compile(g), [x]).outputs, evaluate(g, [x]))
