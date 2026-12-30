import json
import secrets
import threading
import time

import numpy as np
import pytest

import ocompute as oc
from ocompute.backends.base import BackendError, Telemetry, host_telemetry
from ocompute.backends.fpga import FpgaBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.router import parse_via
from ocompute.runtime import Runtime
from ocompute.witness import scrub

F = oc.gf(101)


class Toy(OracleBackend):
    """The oracle under another name, with faults on request."""

    def __init__(self, name, caps=("fp64", "exact"), auto=True, off_lan=False, speed=1e9):
        super().__init__()
        self.name = self.label = name
        self.capabilities, self.auto, self.off_lan, self.ops_per_s = frozenset(caps), auto, off_lan, speed
        self.health = {}
        self.compiles = self.runs = self.probes = 0
        self.fail = None
        self.bend = lambda outs: outs

    def probe(self):
        self.probes += 1
        return Telemetry(**{"available": True, "device": self.name, **host_telemetry(), **self.health})

    def compile(self, g, tier=1):
        self.compiles += 1
        if self.fail == "compile":
            raise BackendError("the shader compiler said no")
        a = super().compile(g, tier)
        a.label = f"{self.name}-tier{tier}"
        return a

    def execute(self, art, inputs):
        self.runs += 1
        if self.fail == "run":
            raise BackendError("lost the device", retryable=True)
        r = super().execute(art, inputs)
        r.outputs = self.bend([np.array(o) for o in r.outputs])
        return r


def bump(outs):
    outs[0].reshape(-1)[0] += 1
    return outs


@pytest.fixture
def world():
    a, b = Toy("fast", speed=1e12), Toy("slow")
    rt = Runtime([a, b, OracleBackend()])
    yield rt, a, b
    rt.close()


def mul(rt, **k):
    return oc.omnijit(lambda x: x * x + 1, rt=rt, **k)


X = np.arange(6.0)

# ---------------------------------------------------------------- stale answers


def test_a_changed_scalar_is_never_answered_from_the_cache(world):
    rt, *_ = world
    k = 2.0

    @oc.omnijit(rt=rt)
    def f(x, s):
        return x * k + s

    np.testing.assert_array_equal(f(X, 1.0).value, X * 2 + 1)
    np.testing.assert_array_equal(f(X, 5.0).value, X * 2 + 5)  # as an argument
    k = 3.0
    np.testing.assert_array_equal(f(X, 5.0).value, X * 3 + 5)  # as a closure
    table = np.array(X)
    g = oc.omnijit(lambda x: x + oc.const(table, oc.f64), rt=rt)
    np.testing.assert_array_equal(g(X).value, 2 * X)
    table[:] = 7
    np.testing.assert_array_equal(g(X).value, X + 7)  # changed in place


# ---------------------------------------------------------------- the monad


def same(a, b):
    np.testing.assert_array_equal(a.value, b.value)
    shape = lambda w: [(r.stage, r.target, len(r.parents)) for r in w.provenance]  # noqa: E731
    assert shape(a) == shape(b)


def test_monad_laws(world):
    rt, *_ = world
    f = mul(rt)
    g = oc.omnijit(lambda x: x - 3, rt=rt)
    m = f(X)
    same(oc.pure(X).bind(f), f(X))
    assert m.bind(oc.pure).provenance == m.provenance and m.bind(oc.pure).value is m.value
    same(m.bind(f).bind(g), m.bind(lambda x: f(x).bind(g)))
    np.testing.assert_array_equal(m.map(lambda v: v + 1).value, m.value + 1)
    with pytest.raises(TypeError, match="use map"):
        m.bind(lambda x: x)


def test_provenance_is_a_dag(world):
    rt, *_ = world
    f = mul(rt)
    add = oc.omnijit(lambda x, y: x + y, rt=rt)
    root = f(X)
    w = add(f(root), f(root))
    ids = [r.id for r in w.provenance]
    assert len(ids) == len(set(ids)) == 4  # the shared root is there once
    assert len(w.provenance[-1].parents) == 2


def test_all_runs_branches_side_by_side():
    gate = threading.Barrier(2, timeout=10)
    w = oc.Witness.all([lambda: (gate.wait(), oc.pure(1))[1], lambda: (gate.wait(), oc.pure(2))[1]])
    assert w.value == (1, 2)
    assert oc.pure(1).zip(oc.pure(2), oc.pure(3)).value == (1, 2, 3)


def test_a_check_does_not_vouch_for_later_work(world):
    rt, *_ = world
    w = mul(rt)(X).verify()
    assert w.trust == "AGREE"
    w = w.bind(mul(rt))
    assert w.trust == "PARTIAL"
    with pytest.raises(ValueError, match="cannot be re-run"):
        w.map(lambda v: v).verify()
    assert json.loads(w.to_json())["trust"] == "PARTIAL" and "PARTIAL" in w.summary()


# ---------------------------------------------------------------- verification


@pytest.mark.parametrize("bend,x", [(bump, oc.array([1, 2, 3], F)), (lambda o: [o[0] * 1.01], X)], ids=["exact", "real"])
def test_a_wrong_answer_is_flagged_and_can_be_replaced(world, bend, x):
    rt, a, _ = world
    f = mul(rt)
    good = f.on("oracle")(x).value
    a.bend = bend
    w = f(x)
    assert w.verify().trust == "DISAGREE"
    assert not np.array_equal(w.value, good)
    fixed = w.verify(on_disagree="reference")  # not f(x): the target is quarantined now
    np.testing.assert_array_equal(fixed.value, good)
    assert fixed.trust == "DISAGREE"  # still said out loud


def test_random_points_catch_what_the_given_input_hides(world):
    rt, a, _ = world
    a.bend = lambda o: [np.where(o[0] == 1, o[0], (o[0] + 1) % 101)]  # right only where x = 0
    w = mul(rt)(oc.array(np.zeros(40, int), F))
    v = w.verify()
    assert v.evidence[-1].detail["max_abs_err"] == 0 and v.trust == "DISAGREE"
    a.bend = lambda o: o
    rt.jit.wrong.clear()  # mended
    d = w.verify(rounds=3).evidence[-1].detail
    assert d["false_agree_bound"] == pytest.approx((2 / 101) ** 3)


def test_nothing_verifies_itself(world):
    rt, *_ = world
    with pytest.raises(ValueError, match="cannot verify itself"):
        mul(rt)(X).verify("fast")
    assert mul(rt, via="(fast, verify=slow)")(X).trust == "AGREE"


def test_nan_and_inf_are_compared(world):
    rt, a, _ = world
    f = oc.omnijit(lambda x: oc.unary("sqrt", x), rt=rt)
    x = np.array([-1.0, 4.0])
    assert f(x).verify().trust == "AGREE"
    a.bend = lambda o: [np.array([0.0, 2.0])]
    assert f(x).verify().trust == "DISAGREE"


# ---------------------------------------------------------------- the cache


def test_a_hit_compiles_nothing_and_a_new_shape_compiles_once(world):
    rt, a, _ = world
    f = mul(rt)
    assert [f(X).provenance[0].cached for _ in range(3)] == [False, True, True] and a.compiles == 1
    f(X[:3])
    f(X.astype(np.float32))
    assert a.compiles == 3


def test_racing_callers_share_one_compile(world):
    rt, a, _ = world
    f = mul(rt)
    oc.Witness.all([lambda: f(X)] * 8)
    assert a.compiles == 1


def hot(bend=lambda o: o):
    t = Toy("fab", caps=("fpga", "exact"))
    raw = t.execute

    def execute(art, inputs):
        r = raw(art, inputs)
        if art.tier == 2:
            r.outputs = bend(r.outputs)
        return r

    t.execute = execute
    return t


def test_tier_two_takes_over_only_after_it_matches():
    x = oc.array([1, 2, 3], F)
    for bend, tier in ((lambda o: o, "fab-tier2"), (bump, "fab-tier1")):
        rt = Runtime([hot(bend), OracleBackend()], hot_after=3)
        f = mul(rt)
        assert [f(x).provenance[0].label for _ in range(3)] == ["fab-tier1"] * 3
        rt.jit.wait()
        assert f(x).provenance[0].label == tier, rt.jit.log
        rt.close()


def test_a_bad_tier_two_is_quarantined_for_good():
    rt = Runtime([fab := hot(), OracleBackend()], hot_after=1)
    f, x = mul(rt), oc.array([1, 2, 3], F)
    f(x)
    rt.jit.wait()
    assert f(x).provenance[0].label == "fab-tier2"
    raw = fab.execute
    fab.execute = lambda art, i: (lambda r: (setattr(r, "outputs", bump(r.outputs)) if art.tier == 2 else None, r)[1])(raw(art, i))
    v = f(x).verify()
    assert v.trust == "DISAGREE" and "quarantined" in v.evidence[-1].detail["quarantine"]
    for _ in range(3):
        w = f(x)
    rt.jit.wait()
    assert w.provenance[0].label == "fab-tier1" and w.verify().trust == "AGREE"
    rt.close()


def test_promotion_does_not_block_callers():
    slow, go = hot(), threading.Event()
    raw = slow.compile
    slow.compile = lambda g, tier=1: (go.wait(10) if tier == 2 else None, raw(g, tier))[1]
    rt = Runtime([slow], hot_after=1)
    f, x = mul(rt), oc.array([1, 2, 3], F)
    t = time.monotonic()
    assert [f(x).provenance[0].label for _ in range(4)] == ["fab-tier1"] * 4
    assert time.monotonic() - t < 5
    go.set()
    rt.close()


# ---------------------------------------------------------------- routing


def test_auto_takes_the_fastest_and_falls_back_with_a_note(world):
    rt, a, _ = world
    f = mul(rt)
    assert f(X).provenance[0].target == "fast"
    for fault in ("compile", "run"):
        a.fail = fault
        rt.jit.entries.clear()
        w = f(X)
        assert w.provenance[0].target == "slow" and any("fast failed" in n for n in w.notes)
        with pytest.raises(BackendError):
            f.on("(fast, strict=true)")(X)


@pytest.mark.parametrize("sick", [{"throttled": True}, {"load": 9.0}, {"mem_free": 1 << 20}, {"disk_free": 1 << 20}, {"available": False, "reason": "gone"}], ids=str)
def test_an_unhealthy_target_is_passed_over(world, sick):
    rt, a, _ = world
    a.health = sick
    w = mul(rt, via="fast")(X)
    assert w.provenance[0].target == "slow" and any("asked for fast" in n for n in w.notes)


def test_a_queued_stage_waits_for_its_target(world):
    rt, a, _ = world
    a.health = {"load": 9.0}
    threading.Timer(0.4, a.health.clear).start()
    w = mul(rt, via="(fast, strict=true, queue=5)")(X)
    assert w.provenance[0].target == "fast" and "waited" in w.notes[0]


def test_f64_is_never_silently_narrowed():
    lo = Toy("half", caps=("gpu",), speed=1e15)
    rt = Runtime([lo, Toy("full")])
    f = mul(rt)
    assert f(X).provenance[0].target == "full"
    assert f(X.astype(np.float32)).provenance[0].target == "half"
    assert f.on("(auto, downcast=true)")(X).provenance[0].target == "half"
    rt.close()


def test_off_lan_needs_a_name_and_a_budget(world):
    rt, *_ = world
    c = rt.register(Toy("cloud", off_lan=True, speed=1e18))
    f = mul(rt)
    assert f(X).provenance[0].target == "fast"
    for bad in ("cloud", "(cloud, strict=true)", "pipeline(fast, cloud)"):
        with pytest.raises(oc.OffLanError):
            f.on(bad)(X)
    assert c.probes == c.compiles == c.runs == 0  # not even a probe
    assert f.on("cloud(budget=1)")(X).provenance[0].target == "cloud"


def test_a_pipeline_crosses_targets(world):
    rt, *_ = world
    f = oc.omnijit(lambda x: ((x @ x) + 1) @ x, rt=rt)
    m = np.random.default_rng(0).normal(size=(5, 5))
    w = f.on("pipeline(fast, slow)")(m)
    assert [r.target for r in w.provenance] == ["fast", "slow"] and w.provenance[1].parents == (w.provenance[0].id,)
    np.testing.assert_allclose(w.value, (m @ m + 1) @ m, rtol=1e-12)
    assert w.verify().trust == "AGREE"


@pytest.mark.parametrize("bad", ["", "a b", "x(y)", "pipeline(a)", "(a, b)", "a(strict=maybe)", "a(b(c))"])
def test_bad_policies_are_refused(bad):
    if bad == "":
        assert parse_via(bad).targets == ()
        return
    with pytest.raises(oc.IRError):
        parse_via(bad)


def test_policies_parse():
    p = parse_via("via (fpga, verify=metal, strict=true)")
    assert p.targets == ("fpga",) and p.verify == "metal" and p.strict
    assert parse_via("browser-ring(peers=4)").opt("peers") == 4 and parse_via("colab(budget=2)").budget == 2


# ---------------------------------------------------------------- secrets


def test_credentials_never_reach_a_record(monkeypatch, world):
    rt, a, _ = world
    fake, word = secrets.token_hex(8), secrets.token_hex(6)  # made up on each run
    monkeypatch.setenv("MY_API_KEY", fake)
    a.fail = "run"

    def execute(*_):
        raise BackendError(f"401 for {fake} at https://bob:{word}@host/ with /Users/bob/.ssh/id_x")

    a.execute = execute
    w = mul(rt)(X)
    text = w.to_json() + w.summary()
    assert "[removed]" in text
    for s in (fake, word, "id_x"):
        assert s not in text
    assert "MIIE" not in scrub("-----BEGIN PRIVATE KEY-----\nMIIEabc\n")


def test_the_simulator_is_never_chosen_automatically():
    assert not FpgaBackend("sim").auto and "simulated" in FpgaBackend("sim").device
