import concurrent.futures as cf
import itertools
import pathlib
import sys
import threading
import time

import numpy as np
import pytest
from fuzz import CARRIERS, random_graph

import ocompute as oc
from ocompute import cluster
from ocompute.backends.base import BackendError, Telemetry, host_telemetry
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.backends.remote import RemoteBackend
from ocompute.cluster import cut, numeric_class
from ocompute.interp import evaluate
from ocompute.ir import IRError, f32, gf, trace
from ocompute.router import RoutingError, TooHotError, parse_via
from ocompute.runtime import Runtime

F = gf(2147483647)
SRC = pathlib.Path(__file__).parents[1] / "src"
WORKER = [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(SRC)!r}); from ocompute.worker import main; main()"]


class Toy(OracleBackend):
    """The interpreter dressed as a machine, with a speed, a temperature and faults."""

    auto = True

    def __init__(self, name, delay=0.0, wild=False):
        super().__init__()
        self.name = self.label = self.host = name
        self.delay, self.wild, self.temp, self.runs, self.fail, self.up = delay, wild, 0, 0, None, True
        self.hook = lambda: None

    def heat(self):
        return self.temp, "toy"

    def probe(self):
        return Telemetry(self.up, "" if self.up else "unplugged", self.name, **host_telemetry())

    def compile(self, g, tier=1):
        art = super().compile(g, tier)
        art.label = f"{self.name}-jit"
        return art

    def execute(self, art, inputs):
        self.runs += 1
        self.hook()
        time.sleep(self.delay)
        if self.fail:
            raise self.fail
        r = super().execute(art, inputs)
        if self.wild:  # a machine that rounds its own way
            r.outputs = [np.nextafter(o, np.inf, dtype=o.dtype) if o.dtype.kind == "f" else o for o in r.outputs]
        return r


@pytest.fixture(autouse=True)
def small_pieces(monkeypatch):
    monkeypatch.setattr(cluster, "MIN_OPS", 200)
    monkeypatch.setattr(cluster, "ALONE", 2)  # these jobs are tiny, and most tests are about sharing them


@pytest.fixture
def make():
    made = []

    def f(*bs):
        made.append(Runtime([*bs, OracleBackend()]))
        return made[-1]

    yield f
    for rt in made:
        rt.close()


def product(rt, seed=0, via="cluster", n=24):
    r = np.random.default_rng(seed)
    a, b = (oc.array(r.integers(0, F.param, (n, n)), F) for _ in "ab")
    return oc.omnijit(lambda a, b: a @ b, via=via, rt=rt)(a, b)


def ran(w):
    return {r.target for r in w.provenance}


def test_every_subset_of_members_gives_the_same_bytes(make):
    seen = set()
    for k in (1, 2, 3):
        for names in itertools.combinations("abc", k):
            w = product(make(*[Toy(n, wild=n == "b") for n in names]))
            assert ran(w) <= set(names) and len(w.provenance) > 4
            seen.add(np.asarray(w.value).tobytes())
    assert len(seen) == 1


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("d", [d for d in CARRIERS if d.exact], ids=lambda d: d.name)
def test_random_programs_match_the_interpreter(make, d, seed):
    g, xs = random_graph(seed, d)
    outs, _ = make(Toy("a"), Toy("b")).run_encoded(g, xs, "cluster")
    for x, y in zip(outs, evaluate(g, xs)):
        np.testing.assert_array_equal(x, y)


def test_cuts_come_from_the_program_alone(make):
    g, _ = trace(lambda a, b: a @ b, [(F, (24, 24))] * 2)
    want = {f"{a}:{b}" for a, b in cut(g)[1]}
    for bs in ([Toy("a")], [Toy("a"), Toy("b", 0.01), Toy("c")]):
        w = product(make(*bs))
        assert {dict(r.counters)["shard"].split("[")[1][:-1] for r in w.provenance} == want


def test_a_slow_member_does_less_and_does_not_hold_up_the_end(make):
    fast, slow = Toy("fast", 0.005), Toy("slow", 0.25)
    rt = make(fast, slow)
    product(rt)  # learns the pace
    fast.runs = slow.runs = 0
    t0 = time.monotonic()
    product(rt)
    assert fast.runs > 5 * max(slow.runs, 1) and time.monotonic() - t0 < 0.6


def test_a_cold_compile_is_not_taken_for_slowness(make):
    class Cold(Toy):
        def compile(self, g, tier=1):
            t0 = time.perf_counter()
            time.sleep(0.2)
            art = super().compile(g, tier)
            art.compile_s = time.perf_counter() - t0
            return art

    rt = make(Cold("cold", 0.005), Toy("other", 0.005))
    w = product(rt)
    assert max((s for (_, n), s in rt.cluster.pace.items() if n == "cold"), default=0) < 0.05
    assert "cold" in ran(w) | ran(product(rt))


def test_a_member_lost_mid_job_is_replaced_and_may_come_back(make, monkeypatch):
    monkeypatch.setattr(cluster, "LOST_S", 0.3)
    a, b = Toy("a", 0.005), Toy("b", 0.005)
    rt = make(a, b)
    good = product(rt).value

    def die():
        if a.runs == 3:
            a.fail, a.up = BackendError("a: gone", retryable=True), False

    a.runs, a.hook = 0, die
    w = product(rt)
    np.testing.assert_array_equal(w.value, good)
    assert any("moved on from a" in n for n in w.notes)
    a.hook, a.fail, a.up = lambda: None, None, True
    time.sleep(0.35)
    assert any("a" in ran(product(rt)) for _ in range(3))


def test_a_real_worker_killed_mid_job(make):
    far, near = RemoteBackend("far", WORKER, target="cpu"), Toy("near", 0.02)
    rt = make(far, near)
    good = product(rt).value
    count = itertools.count()
    ask = far.pipe.ask

    def cut_off(head, *a, **k):
        if head["op"] == "run" and next(count) == 2:
            far.pipe.command = ["false"]
            far.pipe.proc.kill()
            far.pipe.proc.wait()
        return ask(head, *a, **k)

    far.pipe.ask = cut_off
    w = product(rt)
    np.testing.assert_array_equal(w.value, good)
    assert "near" in ran(w)


def test_a_refusal_bars_a_member_from_that_program_only(make):
    a, b = Toy("a"), Toy("b", 0.002)
    rt = make(a, b)
    a.fail = BackendError("a: cannot do this one")
    assert ran(product(rt)) == {"b"}
    assert a.runs == 1  # one refusal is enough
    a.fail = None
    assert "a" in ran(product(rt, n=30))


def test_it_ends_when_nobody_is_left(make):
    bs = [Toy("a"), Toy("b")]
    for b in bs:
        b.fail = BackendError(f"{b.name}: gone", retryable=True)
    rt = make(*bs)
    with pytest.raises(RoutingError, match="no member"):
        product(rt)
    for b in bs:
        b.fail = None
    product(rt)  # a new job asks again, without waiting for LOST_S


def test_a_hot_member_gets_nothing_until_it_is_calm(make):
    a, b = Toy("hot-a", 0.002), Toy("hot-b", 0.002)
    rt = make(a, b)
    a.temp = 2
    assert ran(product(rt)) == {"hot-b"}
    a.temp = 0
    assert any("hot-a" in ran(product(rt)) for _ in range(3))


def test_when_all_are_hot_the_job_waits_then_gives_up(make):
    a, b = Toy("oven-a"), Toy("oven-b")
    a.temp = b.temp = 2
    rt = make(a, b)
    with pytest.raises(TooHotError, match="too hot"):
        product(rt, via="cluster(heat_wait=0.3)")
    assert a.runs == b.runs == 0
    threading.Timer(0.4, lambda: setattr(a, "temp", 0)).start()
    t0 = time.monotonic()
    product(rt)
    assert time.monotonic() - t0 > 0.3 and b.runs == 0


def test_a_member_that_stops_to_cool_is_neither_lost_nor_barred(make):
    a = Toy("sauna")
    rt = make(a)
    good = product(rt).value

    def overheat():
        if a.runs == 3:
            a.temp, a.fail = 2, BackendError("stopped to cool", retryable=True)
            threading.Timer(0.2, lambda: (setattr(a, "fail", None), setattr(a, "temp", 0))).start()

    a.runs, a.hook = 0, overheat
    np.testing.assert_array_equal(product(rt).value, good)


def test_jobs_at_once_share_the_members_and_fail_alone(make):
    a, b = Toy("a", 0.003), Toy("b", 0.003)
    rt = make(a, b)
    want = [product(rt, s).value for s in range(4)]
    bad = f32  # both refuse only this carrier
    for t in (a, b):
        run = t.execute
        t.execute = lambda art, xs, run=run: run(art, xs) if xs[0].dtype.kind != "f" else (_ for _ in ()).throw(BackendError("no reals here"))
    x = np.ones((24, 24), bad.storage)
    with cf.ThreadPoolExecutor(5) as pool:
        broken = pool.submit(lambda: oc.omnijit(lambda x: x @ x, via="cluster", rt=rt)(x))
        got = [pool.submit(product, rt, s) for s in range(4)]
        for g, w in zip(got, want):
            np.testing.assert_array_equal(g.result(20).value, w)
        with pytest.raises(RoutingError, match="no reals here"):
            broken.result(20)
    assert all(m.idle for m in rt.cluster.members.values())


def test_repeatable_keeps_reals_to_one_class(make):
    x = np.random.default_rng(0).standard_normal((40, 40)).astype(np.float32)
    f = lambda rt, via: oc.omnijit(lambda x: (x @ x).sum(1), via=via, rt=rt)(x)
    slow, fast = Toy("slow", 0.002), Toy("fast", wild=True)
    fast.ops_per_s = 4e8
    rt = make(slow, fast)
    got = [f(rt, "cluster(repeatable=true)") for _ in range(4)]
    assert all(ran(w) == {"fast"} for w in got) and len({w.value.tobytes() for w in got}) == 1
    assert any("numeric class fast" in n for n in got[0].notes)
    assert ran(product(rt, via="cluster(repeatable=true)")) == {"slow", "fast"}  # exact carriers need no such care


def test_like_workers_share_a_numeric_class(make):
    far = [RemoteBackend(n, WORKER, target="cpu") for n in ("far-1", "far-2")]
    other = RemoteBackend("far-3", WORKER)  # may pick its own engine, so it stands alone
    for b in (*far, other):
        assert b.probe().available
    assert numeric_class(far[0]) == numeric_class(far[1]) == numeric_class(CpuBackend())
    assert numeric_class(other) == "far-3"
    for b in (*far, other):
        b.close()


def test_what_cannot_be_cut_runs_whole(make):
    rt = make(Toy("a"), Toy("b"))
    x = oc.array(np.arange(5000) % 7, gf(7))
    w = oc.omnijit(lambda x: oc.roll(x, 1, 0) * x + oc.roll(x, 2, 0), via="cluster", rt=rt)(x)
    assert len(w.provenance) == 1 and w.verify().trust == "AGREE"


def test_verify_agrees_and_a_referee_runs_no_piece(make):
    rt = make(Toy("a"), Toy("b"), Toy("c"))
    w = product(rt).verify()
    assert w.trust == "AGREE" and w.evidence[-1].detail["points"] == 2
    w = product(rt, via="cluster(verify=c)")
    assert w.trust == "AGREE" and "c" not in ran(w)


def test_off_lan_members_are_never_drafted(make):
    away = Toy("away")
    away.off_lan = True
    assert ran(product(make(away, Toy("a")))) == {"a"} and away.runs == 0


@pytest.mark.parametrize("via", ["shard(cluster, cpu)", "pipeline(cluster, cpu)", "cpu(repeatable=true)", "cluster(repeatable=1)", "cluster(heat_wait=soon)"])
def test_policies_that_make_no_sense(via):
    with pytest.raises(IRError):
        parse_via(via)


def test_a_hopeless_member_is_not_even_asked(make):
    good, hopeless = Toy("good"), Toy("hopeless")
    hopeless.ops_per_s = good.ops_per_s / 1e5
    assert ran(product(make(good, hopeless))) == {"good"} and hopeless.runs == 0


def test_a_hopeless_member_still_serves_when_it_is_all_there_is(make):
    slow = Toy("slow")
    slow.ops_per_s = 1e3
    assert product(make(slow)).verify().trust == "AGREE"


def test_a_refusal_is_remembered_between_runs(make):
    good, unable = Toy("good"), Toy("unable")
    unable.fail = BackendError("too many gates")
    rt = make(good, unable)
    product(rt)
    n = unable.runs
    product(rt)
    assert n >= 1 and unable.runs == n


def test_a_dominant_member_takes_a_short_exact_job_whole(make, monkeypatch):
    monkeypatch.setattr(cluster, "ALONE", 0.8)
    best, weak = Toy("best"), Toy("weak")
    for t, speed in ((best, 1e12), (weak, 2e11)):
        t.latency_s, t.ops_per_s, t.bytes_per_s = 0, speed, 1e15
    look = best.probe
    best.probe = lambda: (time.sleep(0.2), look())[1]  # as a GPU's first probe does
    rt = make(best, weak)
    for _ in range(3):
        w = product(rt)
        assert ran(w) == {"best"} and len(w.provenance) == 1
    monkeypatch.setattr(cluster, "ALONE", 2)
    assert w.value.tobytes() == product(make(weak)).value.tobytes()


def test_reals_are_cut_the_same_even_for_one_member(make, monkeypatch):
    monkeypatch.setattr(cluster, "ALONE", 0.8)
    x = np.random.default_rng(0).standard_normal((40, 40)).astype(np.float32)
    f = lambda *bs: oc.omnijit(lambda x: (x @ x).sum(1), via="cluster", rt=make(*bs))(x)
    one, three = f(Toy("a")), f(Toy("a"), Toy("b"), Toy("c"))
    assert len(one.provenance) == len(three.provenance) > 1 and one.value.tobytes() == three.value.tobytes()


def test_a_slow_first_run_does_not_bar_a_fast_member(make, monkeypatch):
    monkeypatch.setattr(cluster, "PIECES", 2)
    fast, slow = Toy("fast"), Toy("slow", 0.02)
    fast.hook = lambda: time.sleep(0.3 if fast.runs == 1 else 0)
    rt = make(fast, slow)
    for _ in range(4):
        w = product(rt)
    assert "fast" in ran(w)
