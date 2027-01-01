"""The cluster scheduler: the same answer whoever computes it, and whoever is lost."""
import io
import os
import signal
import threading
import time

import numpy as np
import pytest
from fuzz import CARRIERS, random_graph
from test_sharding import ShardToy

import ocompute as oc
from ocompute import cluster, wire, worker
from ocompute.backends import remote
from ocompute.backends.base import BackendError
from ocompute.backends.cpu import CpuBackend
from ocompute.interp import evaluate
from ocompute.ir import IRError, analyze_shards, f32, f64, gf, i32
from ocompute.router import Limits, parse_via
from ocompute.runtime import Runtime

P = gf(2147483647)
product = lambda a, b: a @ b  # noqa: E731


def runtime(*backends):
    return Runtime(list(backends), hot_after=10**9)


@pytest.fixture
def toys():
    rt = runtime(*[ShardToy(n) for n in "abc"])
    yield rt, *rt.router.backends.values()
    rt.close()


@pytest.fixture
def two():
    """Two real worker processes."""
    rt = runtime(*oc.local_workers(2, threads=2))
    rt.router.limits = Limits(max_load=1e9)  # a busy test machine must not change what is tested
    yield rt, *rt.router.backends.values()
    rt.close()


def operands(n=64, m=16, k=8, seed=0):
    r = np.random.default_rng(seed)
    return [r.integers(0, P.param, s).astype(np.uint32) for s in ((n, m), (m, k))]


def graph(fn, *sig):
    return oc.trace(fn, sig)[0]


GF = graph(product, (P, (64, 16)), (P, (16, 8)))


def counters(recs, key="tiles"):
    out = {}
    for r in recs:
        out[r.target] = out.get(r.target, 0) + dict(r.counters).get(key, 0)
    return out


# ---------------------------------------------------------------- the policy


@pytest.mark.parametrize("bad", ["cluster(a, a)", "cluster(tile=0)", "cluster(tile=1.5)", "cluster(auto)", "cluster(k=3)", "cluster(tile=true)"])
def test_a_bad_policy_is_refused(bad):
    with pytest.raises(IRError):
        parse_via(bad)


def test_the_policy_reads():
    assert parse_via("cluster").cluster and parse_via("cluster").targets == ()
    p = parse_via("cluster(a, b, tile=4, strict=true, verify=oracle)")
    assert p.targets == ("a", "b") and p.opt("tile") == 4 and p.strict and p.verify == "oracle" and not p.shard


def test_a_rented_machine_is_never_used(toys):
    rt, *_ = toys
    far = rt.register(ShardToy("far", off_lan=True))
    rt.run_encoded(GF, operands(), "cluster(tile=4)")
    assert not far.runs
    with pytest.raises(oc.OffLanError):
        rt.run_encoded(GF, operands(), "cluster(a, far, tile=4)")
    assert not far.runs


def test_local_workers_and_cpu_do_not_share_cores():
    rt = runtime(CpuBackend(), *oc.local_workers(1))
    try:
        assert [b.name for b in rt.router.cluster_targets(parse_via("cluster"))] == ["local-0"]
        assert [b.name for b in rt.router.cluster_targets(parse_via("cluster(cpu, local-0)"))] == ["cpu", "local-0"]
    finally:
        rt.close()


# ---------------------------------------------------------------- the answer


@pytest.mark.parametrize("d", CARRIERS, ids=str)
def test_random_programs_match_the_interpreter(toys, d):
    rt, *_ = toys
    spread = 0
    for seed in range(25):
        g, x = random_graph(seed, d)
        got, recs = rt.run_encoded(g, x, "cluster(tile=1)")
        spread += any("tiles" in dict(r.counters) for r in recs)
        for a, b, o in zip(got, evaluate(g, x), g.outputs):
            if d.exact:
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4 * max(1, float(np.abs(b).max(initial=0))))
    assert spread > 3


def test_every_way_of_putting_results_together(toys):
    rt, *_ = toys
    x = np.random.default_rng(1).integers(-50, 50, (97, 5)).astype(np.int32)
    g = graph(lambda x: (x * 2, x.sum(0), x.max(0), oc.arg_reduce("argmin", x, 0), oc.broadcast(oc.const(3, i32), (2,))), (i32, x.shape))
    got, _ = rt.run_encoded(g, [x], "cluster(tile=3)")
    for a, b in zip(got, evaluate(g, [x])):
        np.testing.assert_array_equal(a, b)


def test_a_float_sum_does_not_depend_on_who_ran_what():
    x = np.random.default_rng(0).normal(size=(500, 3)).astype(np.float32) * 1e3
    g = graph(lambda x: (x * x).sum(0), (f32, x.shape))
    seen = set()
    for names, slow in (("a", 0), ("ab", 0), ("abc", 0.002), ("abcde", 0.001)):
        rt = runtime(*[ShardToy(n) for n in names])
        rt.router.backends["a"].hook = lambda s=slow: time.sleep(s)
        for _ in range(3):
            seen.add(rt.run_encoded(g, [x], "cluster(tile=7)")[0][0].tobytes())
        rt.close()
    assert len(seen) == 1


def test_blocks_give_the_bits_of_tiles():
    rt = runtime(CpuBackend())
    x = np.random.default_rng(0).normal(size=(640, 32)).astype(np.float32)
    y = np.random.default_rng(1).normal(size=(32, 9)).astype(np.float32)
    g = graph(product, (f32, x.shape), (f32, y.shape))
    try:
        runs = [rt.run_encoded(g, [x, y], "cluster(cpu, tile=2)") for _ in range(3)]
        whole, _ = rt.run_encoded(g, [x, y], "cpu")
        assert len({r.stage for _, recs in runs for r in recs}) > 1, "no block was ever run"
        assert all(np.array_equal(o[0], whole[0]) for o, _ in runs)
    finally:
        rt.close()


# ---------------------------------------------------------------- compiling


def test_few_kernel_shapes_however_many_tiles(toys):
    rt, a, b, c = toys
    x = operands(n=1003)
    g = graph(product, (P, (1003, 16)), (P, (16, 8)))
    for _ in range(4):
        rt.run_encoded(g, x, "cluster(tile=2)")
    for t in (a, b, c):
        assert t.compiles <= len(cluster.BLOCKS) + 1
    before = [t.compiles for t in (a, b, c)]
    rt.jit.max_entries = 10**6
    y = np.random.default_rng(0).normal(size=(1003, 3))
    s = graph(lambda x: (x * x).sum(0), (f64, y.shape))
    for _ in range(3):
        rt.run_encoded(s, [y], "cluster(tile=2)")
    assert all(t.compiles - n <= 2 for t, n in zip((a, b, c), before)), "a float sum runs only as tiles"


def test_the_program_alone_sets_the_tile():
    spec = analyze_shards(graph(product, (P, (4096, 512)), (P, (512, 512))))
    w = cluster.tile_width(spec)
    assert 1 <= w and -(-spec.extent // w) <= cluster.MAX_TILES
    small = analyze_shards(GF)
    assert cluster.tile_width(small) == small.extent  # not worth cutting up
    assert cluster.blocks(75, True) == [64, 8, 1, 1, 1] and cluster.blocks(3, False) == [1, 1, 1]


def test_small_or_coupled_work_runs_whole(toys):
    rt, *_ = toys
    _, (r,) = rt.run_encoded(GF, operands(), "cluster")
    assert any("too little work" in n for n in r.notes)
    g = graph(lambda x: oc.roll(x, 1, 0), (i32, (8,)))
    _, (r,) = rt.run_encoded(g, [np.arange(8, dtype=np.int32)], "cluster")
    assert any("no independent axis" in n for n in r.notes)
    with pytest.raises(IRError):
        rt.run_encoded(g, [np.arange(8, dtype=np.int32)], "cluster(a, b, strict=true)")


# ---------------------------------------------------------------- balance and loss


def test_a_fast_machine_does_more(toys):
    rt, a, b, c = toys
    a.hook = lambda: time.sleep(0.02)
    b.hook = lambda: time.sleep(0.002)
    x = np.random.default_rng(0).normal(size=(200, 3))
    g = graph(lambda x: (x * x).sum(0), (f64, x.shape))
    _, recs = rt.run_encoded(g, [x], "cluster(a, b, tile=1)")
    n = counters(recs)
    assert sum(n.values()) == 200 and n["b"] > 3 * n["a"]


@pytest.mark.parametrize("fail", ["run", "compile"])
def test_a_failing_machine_is_let_go(toys, fail):
    rt, a, b, c = toys
    b.fail = fail
    a.hook = c.hook = lambda: time.sleep(0.005)  # leave b time to try
    x = operands()
    got, recs = rt.run_encoded(GF, x, "cluster(a, b, c, tile=1)")
    np.testing.assert_array_equal(got[0], evaluate(GF, x)[0])
    assert "b" not in counters(recs) and b.runs <= cluster.STRIKES
    assert any(n.startswith("b ") for r in recs for n in r.notes)
    with pytest.raises(BackendError, match="b"):
        rt.run_encoded(GF, x, "cluster(b, a, tile=1, strict=true)")


def test_a_fault_that_passes_is_tried_again(toys):
    rt, a, *_ = toys
    left = [1]

    def once():
        if left and left.pop():
            raise BackendError("a hiccup", retryable=True)
    a.hook = once
    x = operands()
    got, _ = rt.run_encoded(GF, x, "cluster(a, tile=4)")
    np.testing.assert_array_equal(got[0], evaluate(GF, x)[0])


def test_when_all_are_lost_the_error_says_why(toys):
    rt, a, b, c = toys
    a.fail, b.fail, c.health = "run", "compile", {"available": False, "reason": "unplugged"}
    with pytest.raises(BackendError) as e:
        rt.run_encoded(GF, operands(), "cluster(tile=4)")
    for said in ("device lost", "compile failed", "unplugged"):
        assert said in str(e.value)


def test_a_backend_that_breaks_its_contract_cannot_hang_the_job(toys):
    rt, a, *_ = toys

    def broken():
        raise RuntimeError("not a BackendError")
    a.probe = broken
    with pytest.raises(BackendError, match="not a BackendError"):
        rt.run_encoded(GF, operands(), "cluster(a, tile=4)")


def test_a_hung_machine_does_not_hold_up_the_answer(toys):
    rt, a, b, c = toys
    gate = threading.Event()
    a.hook = lambda: gate.wait(30)
    x = operands()
    t0 = time.monotonic()
    try:
        got, recs = rt.run_encoded(GF, x, "cluster(a, b, tile=1)")
        assert time.monotonic() - t0 < 10
        np.testing.assert_array_equal(got[0], evaluate(GF, x)[0])
        assert counters(recs) == {"b": 64} and counters(recs, "rescued")["b"] >= 1
    finally:
        gate.set()


def test_the_first_to_start_leaves_a_share_for_the_rest():
    lanes = [cluster.Lane(ShardToy(str(i)), {1: 1e9, 8: 2e9, 64: 3e9}) for i in range(8)]
    board = cluster.Board(256, lanes, 256, False)
    board.join(lanes[0], "ready")
    x = board.take(lanes[0])
    assert x.last - x.first <= 256 / 8


def test_a_lease_answered_twice_counts_once():
    a, b = (cluster.Lane(ShardToy(n), {1: 1e9}, state="ready") for n in "ab")
    board = cluster.Board(2, [a, b], 1, False)
    slow = board.take(a)
    board.finish(board.take(b), [["second"]], {}, 0.01)
    slow.since -= 60
    rescue = board.take(b)
    assert rescue.copy and rescue.first == slow.first
    board.finish(rescue, [["first"]], {}, 0.01)
    board.finish(slow, [["too late"]], {}, 60)
    assert board.left == 0 and sorted(board.results) == [(0, [["first"]]), (1, [["second"]])]
    assert (a.leases, b.leases, b.copies) == (0, 2, 1)


def test_a_busy_machine_is_kept_in_reserve(toys):
    rt, a, b, c = toys
    a.health = {"load": 99.0}
    _, recs = rt.run_encoded(GF, operands(), "cluster(a, b, tile=4)")
    assert "a" not in counters(recs)
    b.health = {"load": 99.0}
    _, recs = rt.run_encoded(GF, operands(), "cluster(a, b, tile=4)")
    assert sum(counters(recs).values()) == 16  # but used when there is nothing better


# ---------------------------------------------------------------- trust


def test_a_witness_covers_the_whole_cluster(toys):
    rt, a, b, c = toys
    rt.register(__import__("ocompute.backends.oracle", fromlist=["x"]).OracleBackend())
    f = oc.omnijit(product, rt=rt)
    x = [oc.array(v, P) for v in operands()]
    w = f.on("cluster(a, b, tile=2)")(*x).verify()
    assert w.trust == "AGREE" and w.evidence[-1].detail["points"] == 2
    with pytest.raises(ValueError):
        w.verify(w.provenance[0].target)
    b.bend = lambda outs: [o ^ 1 for o in outs]
    a.hook = lambda: time.sleep(0.005)  # so that b does some
    assert f.on("cluster(a, b, tile=2)")(*x).verify().trust == "DISAGREE"


@pytest.mark.parametrize("via", ["cluster(a, b, tile=2)", "cluster(tile=2)", "shard(a, b)"])
def test_only_the_machine_that_was_wrong_is_barred(toys, via):
    rt, a, b, c = toys
    rt.register(__import__("ocompute.backends.oracle", fromlist=["x"]).OracleBackend()).auto = False
    f = oc.omnijit(product, rt=rt)
    x = [oc.array(v, P) for v in operands()]
    b.bend = lambda outs: [o ^ 1 for o in outs]
    a.hook = c.hook = lambda: time.sleep(0.005)  # so that b does some
    v = f.on(via)(*x).verify()
    assert v.trust == "DISAGREE" and "b disagreed with" in v.evidence[-1].detail["quarantine"]
    assert {t for _, t in rt.jit.wrong} == {"b"} and not rt.jit.suspects
    b.runs = 0
    for again in (via, "cluster(b, a, tile=4)", "b"):  # nor in tiles of another size, nor whole
        w = f.on(again)(*x)
        assert not b.runs and w.verify().trust == "AGREE" and any("disagreed" in n for n in w.notes), again
    with pytest.raises(BackendError, match="disagreed"):
        f.on("cluster(a, b, tile=2, strict=true)")(*x)
    with pytest.raises(BackendError, match="disagreed"):
        f.on("cluster(b, tile=2)")(*x)
    oc.omnijit(lambda p, q: p @ q + p @ q, rt=rt).on("(b, strict=true)")(*x)  # another program may still use it
    assert b.runs


# ---------------------------------------------------------------- real processes


@pytest.fixture
def hung(two):
    """Two workers, one of them stopped while it holds a lease of a job that has ended."""
    rt, a, b = two
    x = np.random.default_rng(0).normal(size=(600, 400))
    f = oc.omnijit(lambda x: oc.reduce("add", oc.unary("tanh", x) * x, (0, 1)), rt=rt)
    want = f.on("cluster(tile=2)")(x).value
    a.timeout, proc = 100.0, a.pipe.proc
    os.kill(proc.pid, signal.SIGSTOP)
    try:
        assert f.on("cluster(tile=2)")(x).value.tobytes() == want.tobytes()
        yield f, x, a, proc
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)


needs_stop = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP")


@needs_stop
def test_later_calls_do_not_wait_for_a_hung_worker(monkeypatch, request):
    monkeypatch.setattr(remote, "GRACE_S", 90.0)  # so that it is still hung at the end, however slow the machine
    f, x, a, proc = request.getfixturevalue("hung")
    for via in ("local-1", "auto", "cluster(tile=2)"):
        w = f.on(via)(x)
        # No clock: a busy machine is slow for reasons of its own. The worker still being hung shows that nobody waited for it.
        assert proc.poll() is None and not a.lock.acquire(blocking=False), via
        assert "local-0" not in {r.target for r in w.provenance}, (via, w.notes)


@needs_stop
def test_a_hung_worker_is_stopped_and_started_again(monkeypatch, request):
    monkeypatch.setattr(remote, "GRACE_S", 1.0)
    f, x, a, proc = request.getfixturevalue("hung")
    assert proc.wait(30) == -signal.SIGKILL
    with a.lock:  # once the lease has been given up
        assert a.pipe.proc is not proc
    a._busy_until = 0.0
    w = f.on("(local-0, strict=true)")(x)
    assert w.provenance[0].target == "local-0" and a.pipe.proc.poll() is None


def test_workers_agree_and_shared_inputs_go_over_once(two):
    rt, a, b = two
    r = np.random.default_rng(0)
    big = [r.integers(0, P.param, s).astype(np.uint32) for s in ((96, 256), (256, 64))]
    g = graph(product, (P, (96, 256)), (P, (256, 64)))
    sent = []
    for t in (a, b):
        ask = t.pipe.ask
        t.pipe.ask = lambda head, arrays=(), timeout=60, _a=ask, _n=t.name: (sent.append((_n, head.get("op"), [x.shape for x in arrays])), _a(head, arrays, timeout))[1]
    for _ in range(2):
        got, _ = rt.run_encoded(g, big, "cluster(tile=1)")
        np.testing.assert_array_equal(got[0], evaluate(g, big)[0])
    leases = [(n, s) for n, op, s in sent if op == "tiles"]
    carried = [n for n, s in leases if (256, 64) in s]
    assert len(leases) > len(carried) and sorted(carried) == sorted({n for n, _ in leases})  # once to each that worked


def test_a_worker_killed_mid_job_costs_nothing_but_time(two):
    rt, a, b = two
    x = np.random.default_rng(0).normal(size=(600, 400))
    g = graph(lambda x: oc.reduce("add", oc.unary("tanh", x) * x, (0, 1)), (f64, x.shape))
    want = rt.run_encoded(g, [x], "cluster(tile=2)")[0][0]
    rt.cluster.rates.clear()
    killed = []

    def kill():
        end = time.monotonic() + 20
        while not killed and time.monotonic() < end:
            if any(k.startswith("ocompute-local-0") for k in [t.name for t in threading.enumerate()]) and a.pipe.proc:
                os.kill(a.pipe.proc.pid, signal.SIGKILL)
                killed.append(1)
    t = threading.Thread(target=kill)
    t.start()
    got = rt.run_encoded(g, [x], "cluster(tile=2)")[0][0]
    t.join()
    assert killed and got.tobytes() == want.tobytes()
    assert rt.run_encoded(g, [x], "cluster(local-0, tile=2)")[0][0].tobytes() == want.tobytes()  # it is started again


def test_an_old_worker_is_named_as_such(two, monkeypatch):
    rt, a, b = two
    monkeypatch.setattr("ocompute.backends.remote.PROTOCOL", 99)
    with pytest.raises(BackendError, match="update ocompute"):
        rt.run_encoded(GF, operands(), "cluster(local-0, tile=4)")


# ---------------------------------------------------------------- the worker, fed by hand


def talk(*frames, store=None, monkeypatch=None):
    if store is not None:
        monkeypatch.setattr(worker, "STORE_BYTES", store)
    fin, fout = io.BytesIO(), io.BytesIO()
    for head, arrays in frames:
        wire.write(fin, head, arrays)
    fin.seek(0)
    rt = runtime(ShardToy("cpu"))
    worker.serve(fin, fout, rt)
    rt.close()
    fout.seek(0)
    out = []
    while (m := wire.read(fout)) is not None:
        out.append(m)
    return out


def lease(x, y, *, graph=True, sent=True, **over):
    g = analyze_shards(GF).graph_for(4)
    n = x.shape[0] // 4
    h = {"op": "tiles", "graphs": {g.hash: g.to_json() if graph else None}, "widths": [[4, g.hash]] * n,
         "inputs": [{"axis": 0}, {"axis": None, "blob": cluster.digest(y), "sent": sent}], "folds": [], "tile": 4, "target": "cpu", **over}
    return h, [x, y] if sent else [x]


def test_a_worker_remembers_and_says_when_it_forgot(monkeypatch):
    x, y = operands(8)
    want = evaluate(graph(product, (P, (8, 16)), (P, (16, 8))), [x, y])[0]
    full, brief = lease(x, y), lease(x, y, graph=False, sent=False)
    for h, outs in talk(full, brief):
        assert h["ok"], h
        np.testing.assert_array_equal(np.concatenate(outs), want)
    (first, _), (second, _) = talk(full, brief, store=10, monkeypatch=monkeypatch)
    assert first["ok"] and not second["ok"] and cluster.digest(y) in second["missing"]


def test_a_forgetful_worker_is_sent_everything_again(two, monkeypatch):
    rt, a, b = two
    big = [np.random.default_rng(0).integers(0, P.param, s).astype(np.uint32) for s in ((64, 256), (256, 64))]
    g = graph(product, (P, (64, 256)), (P, (256, 64)))
    rt.run_encoded(g, big, "cluster(local-0, tile=4)")
    a.pipe.has |= {cluster.digest(big[1] ^ 1), *[analyze_shards(g).graph_for(w).hash for w in (3,)]}  # things it never had
    other = [big[0], big[1] ^ 1]
    np.testing.assert_array_equal(rt.run_encoded(g, other, "cluster(local-0, tile=3)")[0][0], evaluate(g, other)[0])


def test_a_worker_refuses_what_does_not_add_up():
    x, y = operands(8)
    h, arrays = lease(x, y)
    bad = [
        (h, [x, y ^ 1]),  # not the tensor its hash names
        (h, [x[:4], y]),  # fewer rows than the widths say
        (h, [x.astype(np.int32), y]),
        (h, [np.full_like(x, 0xFFFFFFFF), y]),  # not a value of GF(p)
        (h, [x]),  # an input short
        ({**h, "widths": [[5, h["widths"][0][1]]] * 2}, arrays),
        ({**h, "graphs": {"0" * 64: next(iter(h["graphs"].values()))}}, arrays),
        ({**h, "folds": [[7, "add"]]}, arrays),
        ({k: v for k, v in h.items() if k != "inputs"}, arrays),
        ({**h, "tile": 0}, arrays),
        ({**h, "widths": []}, arrays),
    ]
    answers = talk(*bad, (h, arrays))
    assert [a["ok"] for a, _ in answers] == [False] * len(bad) + [True]
