import pathlib
import sys
import threading

import numpy as np
import pytest
from fuzz import CARRIERS, agree, hostile, random_graph, sample

import ocompute as oc
from ocompute.backends.base import BackendError, Telemetry, host_telemetry
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.fpga import FpgaBackend
from ocompute.backends.metal import MetalBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.ir import Graph, analyze_shards, f16, fixed, gf, i32, i64, u1, u32, u64
from ocompute.router import Limits, parse_via
from ocompute.runtime import Runtime

F101 = gf(101)
FMERS = gf(2147483647)


class ShardToy(OracleBackend):
    """Configurable shard backend for concurrency, telemetry, and fault-planting tests."""

    def __init__(self, name: str, caps=("fp64", "exact"), speed: float = 1e9, off_lan: bool = False, auto: bool = True):
        super().__init__()
        self.name = self.label = name
        self.capabilities = frozenset(caps)
        self.ops_per_s = speed
        self.off_lan = off_lan
        self.auto = auto
        self.health: dict = {}
        self.compiles = self.runs = self.probes = 0
        self.fail: str | None = None
        self.bend = lambda outs: outs
        self.hook = lambda: None

    def probe(self):
        self.probes += 1
        return Telemetry(**{"available": True, "device": self.name, **host_telemetry(), **self.health})

    def compile(self, g: Graph, tier: int = 1):
        self.compiles += 1
        if self.fail == "compile":
            raise BackendError(f"{self.name}: compile failed")
        art = super().compile(g, tier)
        art.label = f"{self.name}-jit"
        return art

    def execute(self, art, inputs):
        self.runs += 1
        self.hook()
        if self.fail == "run":
            raise BackendError(f"{self.name}: device lost", retryable=True)
        r = super().execute(art, inputs)
        r.outputs = self.bend([np.array(o) for o in r.outputs])
        return r


@pytest.fixture
def trio():
    a = ShardToy("fast", speed=8e11)
    b = ShardToy("mid", speed=2e11)
    c = ShardToy("slow", speed=1e11)
    rt = Runtime([a, b, c, OracleBackend()])
    yield rt, a, b, c
    rt.close()


# ---------------------------------------------------------------- concurrency, cache & provenance


def test_shards_execute_concurrently_and_form_fork_join_dag(trio):
    rt, a, b, _ = trio
    barrier = threading.Barrier(2, timeout=5)
    a.hook = lambda: barrier.wait()
    b.hook = lambda: barrier.wait()

    prep = oc.omnijit(lambda x: x + 1, via="oracle", rt=rt)
    work = oc.omnijit(lambda x: x * x + 3, via="shard(fast, mid)", rt=rt)
    tail = oc.omnijit(lambda x: x.sum(0), via="slow", rt=rt)

    x = oc.array(np.arange(12, dtype=np.int32).reshape(6, 2), i32)
    w = prep(x).bind(work).bind(tail)
    want = (((np.arange(12, dtype=np.int32).reshape(6, 2) + 1) ** 2) + 3).sum(0)
    np.testing.assert_array_equal(w.value, want)

    # Provenance DAG: prep -> (fast || mid) -> slow
    assert len(w.provenance) == 4
    r_prep, r_s0, r_s1, r_tail = w.provenance
    assert (r_s0.target, r_s1.target) == ("fast", "mid")
    assert r_s0.parents == (r_prep.id,) and r_s1.parents == (r_prep.id,)
    assert r_tail.parents == (r_s0.id, r_s1.id)
    assert dict(r_s0.counters)["shard"] == "1/2[0:3]"
    assert dict(r_s1.counters)["shard"] == "2/2[3:6]"


def test_equal_width_shards_share_one_compile():
    same = ShardToy("dup")
    rt = Runtime([same, OracleBackend()])
    try:
        # Even with a sliced non-scalar constant (iota), equal-width shards have identical IR hashes.
        f = oc.omnijit(lambda x: (x + oc.reshape(oc.iota(8), (8, 1))) * 2, via="shard(dup, dup)", rt=rt)
        x = oc.array(np.arange(24, dtype=np.int32).reshape(8, 3), i32)
        w1 = f(x)
        w2 = f(x)
        assert same.compiles == 1 and same.runs == 4
        assert w1.provenance[0].stage == w1.provenance[1].stage
        np.testing.assert_array_equal(w2.value, (np.arange(24, dtype=np.int32).reshape(8, 3) + np.arange(8, dtype=np.int32)[:, None]) * 2)
    finally:
        rt.close()


# ---------------------------------------------------------------- real Metal + CPU heterogeneous sharding


def test_real_metal_and_cpu_flagship_gf_map_reduce():
    rt = oc.runtime()
    f = oc.omnijit(lambda a, b: (a @ b + a).sum(0), rt=rt)
    rng = np.random.default_rng(7)
    a = oc.array(rng.integers(0, 2147483647, (129, 64)), FMERS)
    b = oc.array(rng.integers(0, 2147483647, (64, 64)), FMERS)

    targets = "shard(metal, cpu)" if rt.router.backends["metal"].probe().available else "shard(cpu, cpu)"
    w = f.on(targets)(a, b).verify()
    ref = f.on("oracle")(a, b).value
    np.testing.assert_array_equal(w.value, ref)
    assert w.trust == "AGREE"
    assert w.evidence[-1].detail["points"] == 2


def test_real_swar64_bit_packed_batch_sharding():
    rt = oc.runtime()

    def step_batch(boards):
        # Batch of 1-D elementary Rule 110 / XOR cellular automata: shape (B, 128), outer axis B sharded
        return oc.iterate(lambda t, s: s ^ oc.roll(s, 1, axis=1) ^ (s & oc.roll(s, -1, axis=1)), boards, 16)

    f = oc.omnijit(step_batch, rt=rt)
    rng = np.random.default_rng(11)
    boards = oc.array(rng.integers(0, 2, (11, 128)), u1)
    targets = "shard(metal, cpu)" if rt.router.backends["metal"].probe().available else "shard(cpu, cpu)"
    w = f.on(targets)(boards).verify()
    np.testing.assert_array_equal(w.value, f.on("oracle")(boards).value)
    assert w.trust == "AGREE"
    # Trailing axis 128 % 64 == 0 stays intact, so SWAR64 is used on every shard.
    assert all("swar64" in r.label for r in w.provenance)


def test_four_way_real_heterogeneous_metal_cpu_fpga_and_remote_worker():
    src = pathlib.Path(oc.__file__).resolve().parents[1]
    worker_cmd = [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(src)!r}); from ocompute.worker import main; main()"]
    rt = Runtime([CpuBackend(), MetalBackend(), FpgaBackend("sim"), oc.RemoteBackend("far", worker_cmd), OracleBackend()])
    try:
        live = [name for name in ("metal", "cpu", "fpga", "far") if rt.router.backends[name].probe().available]
        if len(live) < 2:
            live = ["cpu", "far"]
        policy = f"shard({', '.join(live)}, strict=true)"
        F7 = gf(7)
        rng = np.random.default_rng(2026)
        a = oc.array(rng.integers(0, 7, (24, 4)), F7)
        b = oc.array(rng.integers(0, 7, (24, 4)), F7)

        f = oc.omnijit(lambda x, y: (x * y + x), rt=rt)
        w = f.on(policy)(a, b).verify()
        np.testing.assert_array_equal(w.value, f.on("oracle")(a, b).value)
        assert [r.target for r in w.provenance] == live
        assert w.trust == "AGREE"
    finally:
        rt.close()


# ---------------------------------------------------------------- exact invariance across ops & carriers


@pytest.mark.parametrize("carrier", [i32, i64, u32, u64, F101, FMERS, fixed(16, 16)], ids=str)
def test_exact_carriers_are_bit_identical_across_uneven_shards(trio, carrier):
    rt, *_ = trio
    rng = np.random.default_rng(42)
    if carrier.kind == "fixed":
        a = oc.array(rng.integers(-64, 64, (17, 7)) / 16.0, carrier)
        b = oc.array(rng.integers(-64, 64, (7, 5)) / 16.0, carrier)
        c = oc.array(rng.integers(-64, 64, (17, 5)) / 16.0, carrier)
    else:
        a = oc.array(sample(rng, carrier, (17, 7)), carrier)
        b = oc.array(sample(rng, carrier, (7, 5)), carrier)
        c = oc.array(sample(rng, carrier, (17, 5)), carrier)

    @oc.omnijit(rt=rt)
    def prog(x, y, z):
        p = (x @ y) + z - x[:, :5]
        return p, p.sum(0), p.sum()

    got = prog.on("shard(fast, mid, slow)")(a, b, c)
    want = prog.on("oracle")(a, b, c)
    for g_arr, w_arr in zip(got.value, want.value):
        np.testing.assert_array_equal(g_arr, w_arr)
    assert got.verify().trust == "AGREE"


@pytest.mark.parametrize("op", ["add", "mul", "min", "max", "and", "or", "xor"])
def test_all_associative_reducers_and_keepdims(trio, op):
    rt, *_ = trio
    d = u32 if op in ("and", "or", "xor") else i32
    rng = np.random.default_rng(19)
    x = oc.array(sample(rng, d, (19, 6)), d)

    f = oc.omnijit(lambda a: (oc.reduce(op, a, axis=0), oc.reduce(op, a, axis=0, keepdims=True), oc.reduce(op, a, axis=None)), rt=rt)
    got = f.on("shard(fast, mid, slow)")(x)
    want = f.on("oracle")(x)
    for g_arr, w_arr in zip(got.value, want.value):
        np.testing.assert_array_equal(g_arr, w_arr)


@pytest.mark.parametrize("arg_op", ["argmin", "argmax"])
def test_argmin_and_argmax_preserve_first_tie_and_first_nan(trio, arg_op):
    rt, *_ = trio
    # Column 0: tie across shard 0 and shard 2 -> first tie in shard 0 wins
    # Column 1: NaNs in shard 1 and shard 2 -> first NaN in shard 1 wins
    # Column 2: global winner in shard 2 -> offset-adjusted index in shard 2 wins
    # Column 3: NaN in shard 0 and finite winner in shard 2 -> first NaN in shard 0 wins
    data = np.array([
        [5.0,  1.0,  2.0, np.nan],
        [-3.0, 4.0,  3.0, 10.0],
        [9.0,  2.0,  1.0, -9.0],
        [0.0,  np.nan, 4.0, 8.0],
        [-3.0, np.nan, -8.0, 20.0],
        [5.0,  np.nan, 99.0, -20.0],
    ], dtype=np.float32)

    f = oc.omnijit(lambda a: oc.arg_reduce(arg_op, a, axis=0), rt=rt)
    got = f.on("shard(fast, mid, slow)")(data).verify()
    want = f.on("oracle")(data)
    np.testing.assert_array_equal(got.value, want.value)
    assert got.trust == "AGREE"


def test_complex_ir_constructs_and_json_roundtrip(trio):
    rt, *_ = trio
    rng = np.random.default_rng(99)
    table = oc.array(rng.integers(-50, 50, (32, 4), dtype=np.int32), i32)
    idx = oc.array(rng.integers(0, 32, (13, 5), dtype=np.int32), i32)
    mat = oc.array(rng.integers(-10, 10, (13, 13), dtype=np.int32), i32)

    @oc.omnijit(rt=rt)
    def rich(t, ids, m):
        # Batch take into replicated table, reshape, transpose, axis-orthogonal roll/slice/concat,
        # dual-use matrix `(m @ m) + m.T`, multi-carry iterate, plus an invariant output `t.sum()`.
        emb = oc.take(t, ids, axis=0)  # (13, 5, 4)
        flat = oc.reshape(emb, (13, 20))
        rolled = oc.roll(flat, 3, axis=1)[:, :13]  # (13, 13)
        dual = (m @ m) + m.T + rolled
        cat = oc.concat([dual, -dual], axis=1)  # (13, 26)
        s0, s1 = oc.iterate(lambda step, u, v: (u + v + step, u - oc.roll(v, 1, axis=1)), (cat, cat + 1), 3)
        return s0, s1.sum(0), t.sum()

    spec = analyze_shards(rich.graph(table, idx, mat))
    assert spec is not None and spec.extent == 13
    for w in (1, 4, 5, 13):
        sg = spec.graph_for(w)
        reloaded = Graph.from_json(sg.to_json(), sg.hash)
        assert reloaded.hash == sg.hash

    got = rich.on("shard(fast, mid, slow)")(table, idx, mat)
    want = rich.on("oracle")(table, idx, mat)
    for g_arr, w_arr in zip(got.value, want.value):
        np.testing.assert_array_equal(g_arr, w_arr)
    assert got.verify().trust == "AGREE"


# ---------------------------------------------------------------- router weights, memory caps & fallbacks


def test_weights_even_speed_and_memory(trio):
    rt, a, b, _ = trio
    x = oc.array(np.arange(100, dtype=np.int32).reshape(20, 5), i32)
    f = oc.omnijit(lambda m: m * 3, rt=rt)

    w_even = f.on("shard(fast, mid)")(x)
    assert [dict(r.counters)["shard"] for r in w_even.provenance] == ["1/2[0:10]", "2/2[10:20]"]

    # fast=8e11, mid=2e11 -> 4:1 split on remaining 18 elements -> ~15..16 vs 4..5
    w_speed = f.on("shard(fast, mid, weights=speed)")(x)
    s0 = int(dict(w_speed.provenance[0].counters)["shard"].split(":")[1].rstrip("]"))
    assert 15 <= s0 <= 17
    np.testing.assert_array_equal(w_speed.value, x.data * 3)

    a.health = {"mem_free": (1 << 30) + (200 << 20)}
    b.health = {"mem_free": (1 << 30) + (800 << 20)}
    w_mem = f.on("shard(fast, mid, weights=memory)")(x)
    m0 = int(dict(w_mem.provenance[0].counters)["shard"].split(":")[1].rstrip("]"))
    assert 3 <= m0 <= 6
    np.testing.assert_array_equal(w_mem.value, x.data * 3)

    # Pipeline also accepts weights=memory.
    pf = oc.omnijit(lambda m: ((m + 1) * 2) - 3, rt=rt)
    np.testing.assert_array_equal(pf.on("pipeline(fast, mid, weights=memory)")(x).value, (x.data + 1) * 2 - 3)


def test_memory_headroom_capping_shifts_load_away_from_tight_target():
    tight = ShardToy("tight")
    roomy = ShardToy("roomy")
    rt = Runtime([tight, roomy, OracleBackend()])
    rt.router.limits = Limits(min_free_mem=1 << 20)
    try:
        # Each row of (10, 4096) int32 input + output takes 2 * 4096 * 4 = 32768 bytes.
        # Give `tight` headroom for 2 rows (70 KiB above min_free_mem), `roomy` 10 MiB.
        tight.health = {"mem_free": (1 << 20) + 70_000}
        roomy.health = {"mem_free": (1 << 20) + (10 << 20)}
        x = oc.array(np.arange(10 * 4096, dtype=np.int32).reshape(10, 4096), i32)
        f = oc.omnijit(lambda a: a + 7, via="shard(tight, roomy, axis=0)", rt=rt)
        w = f(x)
        np.testing.assert_array_equal(w.value, x.data + 7)
        assert [r.target for r in w.provenance] == ["tight", "roomy"]
        assert dict(w.provenance[0].counters)["shard"] == "1/2[0:2]"
        assert dict(w.provenance[1].counters)["shard"] == "2/2[2:10]"
        assert any("capped tight shard to 2/10" in n for n in w.notes)
    finally:
        rt.close()


def test_short_axis_uses_prefix_targets_and_notes_unused(trio):
    rt, *_ = trio
    x = oc.array(np.array([[1, 2], [3, 4]], dtype=np.int32), i32)
    w = oc.omnijit(lambda a: a + 1, via="shard(fast, mid, slow)", rt=rt)(x)
    assert [r.target for r in w.provenance] == ["fast", "mid"]
    assert any("unused: slow" in n for n in w.notes)
    np.testing.assert_array_equal(w.value, x.data + 1)


def test_unshardable_graph_falls_back_or_refuses_under_strict(trio):
    rt, *_ = trio
    # 2-D periodic roll on both axes leaves no independent axis.
    life_step = oc.omnijit(lambda a: oc.roll(a, 1, axis=0) ^ oc.roll(a, 1, axis=1), rt=rt)
    grid = oc.array(np.ones((4, 4), dtype=np.uint8), u1)

    w = life_step.on("shard(fast, mid)")(grid)
    assert len(w.provenance) == 1 and w.provenance[0].target == "fast"
    assert any("no independent axis to shard; ran whole" in n for n in w.notes)

    with pytest.raises(oc.IRError, match="no independent axis"):
        life_step.on("shard(fast, mid, strict=true)")(grid)


@pytest.mark.parametrize("fn,inputs,axis,pattern", [
    (lambda x: x + 1, [np.ones((4, 4))], 3, "outside"),
    (lambda x: x + 1, [np.ones((1, 4))], 0, "length is 1"),
    (lambda x: oc.roll(x, 1, axis=0), [np.ones((4, 4))], 0, "roll"),
    (lambda x: x[1:3], [np.ones((4, 4))], 0, "slice"),
    (lambda x: oc.concat([x, x], axis=0), [np.ones((4, 4))], 0, "concat"),
    (lambda t, i: oc.take(t, i, axis=0), [np.ones((6, 4)), oc.array([0, 2, 4], i32)], 0, "take"),
    (lambda a, b: a @ b, [np.ones((4, 6)), np.ones((6, 4))], 1, "contract"),
    (lambda x: oc.reshape(x, (2, 16)), [np.ones((8, 4))], 0, "reshape"),
    (lambda x: oc.unary("exp", x.sum(0)), [np.ones((6, 4))], 0, "reduce\\(add\\).*followed by exp"),
    (lambda x: oc.reduce("mul", x, axis=0), [oc.array(np.ones((6, 4)), fixed(16, 16))], 0, "not associative"),
    (lambda x: oc.iterate(lambda t, s: oc.roll(s, 1, axis=0), x, 2), [np.ones((6, 4))], 0, "loop"),
])
def test_explicit_coupled_axis_is_refused_with_named_construct(trio, fn, inputs, axis, pattern):
    rt, *_ = trio
    f = oc.omnijit(fn, via=f"shard(fast, mid, axis={axis})", rt=rt)
    with pytest.raises(oc.IRError, match=pattern):
        f(*inputs)


def test_shard_target_failure_falls_back_or_raises_if_strict(trio):
    rt, _, b, _ = trio
    x = oc.array(np.arange(16, dtype=np.int32).reshape(8, 2), i32)
    f = oc.omnijit(lambda a: a * 5, rt=rt)

    for fault in ("compile", "run"):
        b.fail = fault
        rt.jit.entries.clear()
        w = f.on("shard(fast, mid)")(x)
        np.testing.assert_array_equal(w.value, x.data * 5)
        assert w.provenance[0].target == "fast" and w.provenance[1].target != "mid"
        assert any("mid failed" in n for n in w.notes)
        with pytest.raises(BackendError):
            f.on("shard(fast, mid, strict=true)")(x)


def test_off_lan_and_self_verification_guards_on_shards(trio):
    rt, *_ = trio
    cloud = rt.register(ShardToy("cloud", off_lan=True, speed=1e15))
    x = np.arange(10.0)
    f = oc.omnijit(lambda a: a + 2, rt=rt)

    with pytest.raises(oc.OffLanError):
        f.on("shard(fast, cloud)")(x)
    assert cloud.probes == cloud.compiles == cloud.runs == 0
    assert "cloud" in [r.target for r in f.on("shard(fast, cloud, budget=1)")(x).provenance]

    w = f.on("shard(fast, mid)")(x)
    for participant in ("fast", "mid"):
        with pytest.raises(ValueError, match="cannot verify itself"):
            w.verify(participant)
        with pytest.raises(ValueError, match="cannot verify itself"):
            f.on(f"shard(fast, mid, verify={participant})")(x)
    assert f.on("shard(fast, mid, verify=slow)")(x).trust == "AGREE"

    for bad in ("shard(fast)", "shard(fast, mid, weights=magic)", "shard(fast, mid, axis=true)"):
        with pytest.raises(oc.IRError):
            parse_via(bad)


# ---------------------------------------------------------------- planted faults & differential fuzzing


def test_planted_fault_on_one_shard_is_caught_including_random_points(trio):
    rt, _, b, _ = trio
    f = oc.omnijit(lambda x: (x * x + x).sum(0), rt=rt)

    # Fault 1: off-by-one on the second shard only.
    b.bend = lambda outs: [(outs[0] + 1) % 101]
    x = oc.array(np.arange(12).reshape(6, 2), F101)
    v = f.on("shard(fast, mid)")(x).verify()
    assert v.trust == "DISAGREE"
    v_ref = v.verify(on_disagree="reference")
    np.testing.assert_array_equal(v_ref.value, f.on("oracle")(x).value)

    again = f.on("shard(fast, mid)")(x)
    assert again.trust == "UNVERIFIED" and "mid" not in {r.target for r in again.provenance}  # and only the culprit is barred
    assert "fast" in {r.target for r in again.provenance}
    rt.jit.wrong.clear()  # mended

    # Fault 2: right at x = 0, wrong elsewhere on shard 2 -> caught by random GF(p) points!
    b.bend = lambda outs: [np.where(outs[0] == 0, outs[0], (outs[0] + 1) % 101)]
    zeros = oc.array(np.zeros((6, 2), dtype=int), F101)
    w0 = f.on("shard(fast, mid)")(zeros)
    v0 = w0.verify(rounds=3)
    assert v0.evidence[-1].detail["max_abs_err"] == 0
    assert v0.trust == "DISAGREE" and "wrong_at_point" in v0.evidence[-1].detail


@pytest.mark.parametrize("carrier", [f16, *CARRIERS], ids=str)
def test_fuzz_random_programs_sharded_against_oracle(trio, carrier):
    rt, *_ = trio
    for seed in range(4):
        g, xs = random_graph(seed * 17 + hash(carrier.name) % 97, carrier)
        spec = analyze_shards(g)
        if spec is not None:
            for w in {1, min(2, spec.extent), spec.extent}:
                sg = spec.graph_for(w)
                assert Graph.from_json(sg.to_json(), sg.hash).hash == sg.hash
        got, _ = rt.run_encoded(g, xs, "shard(fast, mid, slow)")
        want, _ = rt.run_encoded(g, xs, "(oracle, strict=true)")
        agree(got, want, d_tol=3e-2 if carrier == f16 else 2e-4)

        if carrier.kind == "float":
            h_rng = np.random.default_rng(seed + 500)
            h_xs = [hostile(h_rng, d, s) for d, s in g.inputs]
            w_hostile = rt.run(g, h_xs, "shard(fast, mid, slow)", single=False).verify()
            assert w_hostile.trust != "DISAGREE"
