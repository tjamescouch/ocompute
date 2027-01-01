"""The CUDA back end around its kernels: failing over, waiting, and giving memory back. No card needed."""
import ctypes
import gc
import glob
import os
import shutil
import site

import fake_cupy
import numpy as np
import pytest
from fuzz import CARRIERS, agree, hostile, random_graph, sample

import ocompute as oc
from ocompute import codegen, hostmem, ir, memory, swar, thermal
from ocompute.backends import cuda
from ocompute.backends.base import BackendError
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.interp import evaluate
from ocompute.memory import MemoryShort
from ocompute.runtime import Runtime

pytestmark = pytest.mark.skipif(not shutil.which("clang"), reason="clang is not installed")
GB = 1 << 30


@pytest.fixture
def card():
    b = fake_cupy.backend()
    rt = Runtime([b, CpuBackend()])
    yield b, rt
    rt.close()
    fake_cupy._pool.kept = 0


def turns(n):
    return oc.trace(lambda a: oc.iterate(lambda t, s: s + oc.cast(t, oc.i32) * 3, a, n), [(oc.i32, (64,))])[0]


X = np.arange(64, dtype=np.int32)


def test_no_card_says_so():
    t = cuda.CudaBackend().probe()
    if t.available:
        pytest.skip("there is a card here")
    assert "missing" in t.reason


def test_a_card_that_fails_hands_over(card, monkeypatch):
    b, rt = card
    g = turns(3)
    art = b.compile(g)

    def fall_off(*a):
        raise RuntimeError("CUDA_ERROR_ILLEGAL_ADDRESS")

    for k in art.payload[1]:
        art.payload[1][k] = fall_off
    monkeypatch.setattr(b, "compile", lambda g: art)
    w = rt.run(g, [X], "cuda")
    assert w.provenance[0].target == "cpu" and "cuda: CUDA_ERROR_ILLEGAL_ADDRESS" in " ".join(w.provenance[0].notes)
    np.testing.assert_array_equal(w.value, evaluate(g, [X])[0])
    with pytest.raises(BackendError, match="ILLEGAL_ADDRESS"):
        rt.run(g, [X], "(cuda, strict=true)")


def test_a_full_card_hands_over_to_the_cpu(card, monkeypatch):
    b, rt = card
    g = turns(3)

    def full(*a):
        raise fake_cupy.OutOfMemoryError("Out of memory allocating 256 bytes")

    monkeypatch.setattr(fake_cupy, "empty", full)
    fake_cupy._pool.kept = 1 * GB
    w = rt.run(g, [X], "cuda")
    assert w.provenance[0].target == "cpu" and "the card ran out of memory" in " ".join(w.provenance[0].notes)
    assert fake_cupy._pool.kept == 0  # what the pool had kept may have been the trouble
    with pytest.raises(MemoryShort, match="card ran out"):
        rt.run(g, [X], "(cuda, strict=true)")


def test_what_will_not_fit_on_the_card_is_refused_before_it_starts(card, monkeypatch):
    b, _ = card
    n = 64 << 20
    g = oc.trace(lambda a: oc.iterate(lambda t, s: s + 1, a, 2), [(oc.i32, (n,))])[0]
    art = b.compile(g)
    monkeypatch.setattr(fake_cupy.cuda.runtime, "memGetInfo", lambda: (cuda.SPARE + 300 * (1 << 20), 80 * GB))
    monkeypatch.setattr(fake_cupy, "empty", lambda *a: pytest.fail("it allocated"))
    with pytest.raises(MemoryShort, match="the card has 300 MiB free") as e:
        b.execute(art, [np.zeros(n, np.int32)])
    assert e.value.card


def test_the_machine_running_short_still_stops_every_target_on_it(card, monkeypatch):
    b, rt = card
    monkeypatch.setattr(b, "execute", lambda *a: (_ for _ in ()).throw(MemoryShort("the machine is full")))
    with pytest.raises(MemoryShort) as e:
        rt.run(turns(3), [X], "cuda")
    assert "cpu" not in str(e.value)


def test_a_long_loop_lets_the_card_catch_up(card, monkeypatch):
    b, _ = card
    waits, looks = [], []
    stream = type("S", (), {"ptr": 0, "synchronize": lambda self: waits.append(1)})
    monkeypatch.setattr(fake_cupy.cuda, "get_current_stream", stream)
    monkeypatch.setattr(cuda.thermal, "checkpoint", lambda: looks.append(len(waits)))
    r = b.execute(b.compile(turns(600)), [X])
    kernels = r.counters["kernels"]
    assert kernels >= 600 and len(waits) == kernels // cuda.FLUSH
    assert set(range(1, len(waits) + 1)) <= set(looks)  # it looks at the heat right after each wait
    waits.clear()
    p = b.compile(turns(600))
    p.payload[0].long = True  # as if each kernel took a while: the first look comes early
    b.execute(p, [X])
    assert len(waits) > kernels // cuda.FLUSH


def test_the_loop_counter_is_right_past_one_table(card, monkeypatch):
    b, _ = card
    monkeypatch.setattr(cuda, "TURNS", 8)
    g = turns(27)
    np.testing.assert_array_equal(b.execute(b.compile(g), [X]).outputs[0], evaluate(g, [X])[0])


def test_the_pool_keeps_only_so_much(card):
    b, _ = card
    g = turns(2)
    for kept, left in ((1 * GB, 1 * GB), (3 * GB, 0)):
        fake_cupy._pool.kept = kept
        b.execute(b.compile(g), [X])
        assert fake_cupy._pool.kept == left


@pytest.mark.parametrize("shape,axes", [((700,), (0,)), ((700, 1), (0,)), ((3, 700), (1,)), ((700, 3), (0,)), ((2, 300, 64), (1,)), ((2, 64, 300), (2,)), ((5, 7, 11, 3), (0, 2)), ((5, 7, 11, 3), (1, 3))])
def test_sums_cut_up_many_times_over(card, monkeypatch, shape, axes):
    b, _ = card
    monkeypatch.setattr(codegen, "CHUNK", 2)
    monkeypatch.setattr(codegen.DIALECTS["cuda"], "fan", 4)
    x = np.random.default_rng(6).integers(-(2**31), 2**31, shape).astype(np.int32)
    g, _ = oc.trace(lambda a: (a.sum(axes), a.max(axes), oc.cast(a, oc.gf(65521)).sum(axes)), [(oc.i32, shape)])
    for got, want in zip(b.execute(b.compile(g), [x]).outputs, evaluate(g, [x])):
        np.testing.assert_array_equal(got, want)


def test_only_float_sums_may_fuse(card, monkeypatch):
    b, _ = card
    seen = []
    real = fake_cupy.RawModule
    monkeypatch.setattr(fake_cupy, "RawModule", lambda code, options=(): seen.append((options, code)) or real(code, options))
    g, _ = oc.trace(lambda a: ((a @ a).sum(0), oc.iterate(lambda t, s: s * s + a, a, 2)), [(oc.f32, (8, 8))])
    b.compile(g)
    (strict, s), (loose, l) = seen
    assert "--fmad=false" in strict and "--fmad=true" in loose
    assert "for (" in l and "for (" not in s.split("struct half", 1)[1].split("extern", 1)[1]
    seen.clear()
    b.compile(turns(2))
    assert len(seen) == 1  # exact carriers have nothing to fuse


def test_sums_that_share_terms_are_added_up_together(card):
    b, _ = card
    n, rng = 300, np.random.default_rng(8)

    def forces(p, w):
        d = [oc.reshape(p[i], (1, n)) - oc.reshape(p[i], (n, 1)) for i in range(3)]
        k = w * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        return oc.stack([(e * k).sum(1) for e in d], 0), d[0].max(1), (d[0] * d[0]).sum(0), w.sum()

    g, _ = oc.trace(forces, [(oc.i32, (3, n)), (oc.i32, (n,))])
    xs = [rng.integers(-(2**31), 2**31, s).astype(np.int32) for s in ((3, n), (n,))]
    art = b.compile(g)
    assert sorted(len(k.more) for k in art.payload[0].kernels())[-1] == 2  # x, y and z
    for got, want in zip(b.execute(art, xs).outputs, evaluate(g, xs)):
        np.testing.assert_array_equal(got, want)


def test_a_sum_does_not_wait_for_one_that_needs_it(card):
    b, _ = card

    def fn(a):
        s = a.sum(1)
        return s, (a * oc.reshape(s, (40, 1))).sum(1), (a * 3).sum(1)

    g, _ = oc.trace(fn, [(oc.i32, (40, 50))])
    x = np.arange(2000, dtype=np.int32).reshape(40, 50)
    for got, want in zip(b.execute(b.compile(g), [x]).outputs, evaluate(g, [x])):
        np.testing.assert_array_equal(got, want)


def test_sums_side_by_side_do_not_work_out_a_long_program_twice(card):
    """A sum over the last step of many must not take in all the steps before it."""
    def size(steps, shared):
        def fn(x):
            first, u = (x * shared * 0.5).sum(), x
            for _ in range(steps):
                u = u + (oc.roll(u, 1, 0) + oc.roll(u, -1, 1) - u * 2.0) * 0.1
            return first, (u * 0.5 + x * shared).sum()

        return sum(len(k.source) for k in codegen.lower(oc.trace(fn, [(oc.f32, (64, 64))])[0], "cuda").kernels())

    for shared in (1.0, 3.0):
        assert size(24, shared) < 3 * size(12, shared)


@pytest.fixture
def small_blocks(monkeypatch):
    """Blocks of 4 by 4 threads: on a CPU, 256 that wait for each other take long."""
    monkeypatch.setattr(codegen, "SIDE", 4)
    monkeypatch.setattr(cuda, "BLOCK", 16)
    return lambda *tile: monkeypatch.setattr(codegen.DIALECTS["cuda"], "tile", lambda *a: tile)


@pytest.mark.parametrize("d", [*CARRIERS, oc.f16, oc.gf(2147483647), oc.gf(3)], ids=str)
def test_matrix_products_in_tiles(card, small_blocks, d):
    b, _ = card
    rng, ran = np.random.default_rng(9), 0
    for semiring, ops in ir.SEMIRINGS.items():
        try:
            for op in ops:
                ir._check_op(op, d)
        except oc.IRError:
            continue
        # The last threads, rows, columns and terms do not fill a tile.
        for tile, (i, k, j) in (((2, 1, 32), (41, 64, 37)), ((8, 8, 8), (66, 37, 65))):
            small_blocks(*tile)
            g, _ = oc.trace(lambda x, y: ir.contract(x, y, semiring), [(d, (i, k)), (d, (k, j))])
            art = b.compile(g)
            assert art.payload[0].kernels()[0].threads
            for make in (sample, hostile) if d.kind == "float" and ops[0] != "add" else (sample,):
                xs = [make(rng, d, (i, k)), make(rng, d, (k, j))]
                agree(b.execute(art, xs).outputs, evaluate(g, xs), 5e-2 if d == oc.f16 else 2e-4)
            ran += 1
    assert ran


def test_a_matrix_product_in_blocks_of_the_real_size(card):
    b, _ = card
    a = np.random.default_rng(10).uniform(-1, 1, (130, 33)).astype(np.float32)
    g, _ = oc.trace(lambda x: x @ x.T, [(oc.f32, a.shape)])
    art = b.compile(g)
    assert art.payload[0].kernels()[0].threads % cuda.BLOCK == 0 < art.payload[0].kernels()[0].threads
    np.testing.assert_allclose(b.execute(art, [a]).outputs[0], a @ a.T, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- memory on the host's side


@pytest.fixture
def blocks():
    """`hostmem`, with nothing kept from other tests, and a list of the blocks it asks for."""
    gc.collect()
    hostmem.drop()
    made, old = [], (hostmem._kind, hostmem._make, hostmem._address)

    def make(size):
        made.append(size)
        return fake_cupy.PinnedMemory(size)

    hostmem.use("test", make, lambda m: m.ptr)
    hostmem._seen.clear()
    yield made
    hostmem.use(*old)


MB = 1 << 20


def test_host_memory_is_used_again_only_once_nothing_refers_to_it(blocks):
    hostmem.new((1024, 512), np.float32)
    assert not blocks  # a size that is asked for once is not worth a block
    a = hostmem.new((1024, 512), np.float32)
    a[:] = 7
    row = a[3, 5:9]
    del a
    other = hostmem.new((1024, 512), np.float32)
    other[:] = 8
    assert len(blocks) == 2 and (row == 7).all()
    at = other.ctypes.data
    del other
    again = hostmem.new((2 * MB - 100,), np.uint8)  # nearly as large: it fits in the same block
    assert len(blocks) == 2 and again.ctypes.data == at
    hostmem.new((10,), np.uint8)
    assert len(blocks) == 2  # too small to matter


def test_host_memory_has_a_limit(blocks, monkeypatch):
    monkeypatch.setattr(hostmem, "KEEP", 8 * MB)
    monkeypatch.setattr(hostmem, "MOST", 16 * MB)
    hostmem.new((4 * MB,), np.uint8)
    held = [hostmem.new((4 * MB,), np.uint8) for _ in range(6)]
    assert blocks == [4 * MB] * 4  # the other two are plain arrays
    for i, a in enumerate(held):
        a[:] = i
    assert [int(a.max()) for a in held] == list(range(6))
    del a
    held.clear()
    assert hostmem._unused == hostmem._total == 8 * MB
    memory.let_go(MemoryShort("full"))
    assert hostmem._unused == hostmem._total == 0


def test_host_memory_that_cannot_be_locked_is_plain(blocks):
    def refuse(size):
        raise RuntimeError("out of page-locked memory")

    hostmem.use("none", refuse, None)
    for _ in range(3):
        a = hostmem.new((2 * MB,), np.uint8)
        a[:] = 1
        assert a.sum() == 2 * MB


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_child_process_leaves_its_parents_blocks_alone(blocks):
    hostmem.new((2 * MB,), np.uint8)
    held, kept = hostmem.new((2 * MB,), np.uint8), hostmem.new((2 * MB,), np.uint8)
    del kept
    with hostmem._lock:  # as if another thread had it
        pid = os.fork()
        if not pid:
            try:
                fresh = [hostmem.new((2 * MB,), np.uint8) for _ in range(3)]
                del held
                os._exit(hostmem._kind != "heap" or len(blocks) != 2 or len(hostmem._lost) != 2 or len(fresh) != 3)
            finally:
                os._exit(9)
    assert os.waitpid(pid, 0)[1] == 0


def test_answers_and_arguments_stay_the_callers(card, blocks):
    """Neither may change when memory is used again, or when the other is written to."""
    b, rt = card
    f = oc.omnijit(lambda a: (a, a + 1), via="cuda", rt=rt)
    x, held = np.zeros(MB, np.float32), []
    for i in range(6):
        x[:] = i
        w = f(x)
        if i % 2:
            held.append((i, w))
    x[:] = -1
    assert 2 <= len(blocks) <= 11
    for i, w in held:
        assert (w.value[0] == i).all() and (w.value[1] == i + 1).all()
        assert w.verify("cpu").trust == "AGREE"  # it kept its own copy of the argument


def test_a_call_leaves_nothing_for_the_garbage_collector(card, blocks):
    """A cycle would hold a call's memory until Python next looks for those, and so every call would take new blocks."""
    _, rt = card
    f = oc.omnijit(lambda a, b: (oc.iterate(lambda t, s: s * 0.5 + b + oc.cast(t, oc.f32), a, 3), a.sum()), via="cuda", rt=rt)
    x = np.zeros(MB, np.float32)
    for _ in range(4):
        f(x, x)
    gc.collect()
    gc.disable()
    try:
        n = len(blocks)
        for _ in range(5):
            f(x, x)
        assert len(blocks) == n
    finally:
        gc.enable()


@pytest.mark.parametrize("via", ["cuda", "cpu", "oracle"])
def test_writing_to_an_answer_leaves_the_argument_as_it_was(card, via):
    _, rt = card
    rt.router.backends.setdefault("oracle", OracleBackend())
    for x in (oc.array(np.zeros(4, bool), oc.u1), oc.array(np.zeros(4, np.float32), oc.f32)):
        oc.omnijit(lambda a: a, via=via, rt=rt)(x).value[0] = 1
        assert not x.data.any()


def test_a_large_argument_is_copied_on_its_way_to_the_card(card, monkeypatch):
    b, rt = card
    monkeypatch.setattr(cuda, "PIECE", 300 << 10)
    sent, real = [], fake_cupy.cuda.runtime.memcpyAsync

    def send(to, at, n, kind, stream):
        real(to, at, n, kind, stream)
        sent.append((at, n))

    monkeypatch.setattr(fake_cupy.cuda.runtime, "memcpyAsync", send)
    x = np.random.default_rng(3).uniform(-1, 1, (1100, 300)).astype(np.float32)
    f = oc.omnijit(lambda a, c, e: (a + c).sum(0) + e, via="cuda", rt=rt)
    w = f(x, x[:, ::-1], x[0])  # one in pieces, one copied first since it is not in order, and a small one
    assert sum(n for _, n in sent) == 2 * x.nbytes and len(sent) == -(-x.nbytes // (300 << 10)) + 1
    assert all(not x.ctypes.data <= at < x.ctypes.data + x.nbytes for at, _ in sent)  # never from the caller's own
    np.testing.assert_allclose(w.value, (x + x[:, ::-1]).sum(0) + x[0], rtol=1e-3, atol=1e-3)
    kept = w.call[2]
    assert not kept.lent and not any(np.may_share_memory(a, x) for a in kept)


def test_copies_wait_their_turn_in_a_stream_of_the_callers_own(card, monkeypatch):
    b, _ = card
    log, rt = [], fake_cupy.cuda.runtime
    copy = rt.memcpyAsync
    monkeypatch.setattr(fake_cupy.cuda, "get_current_stream", type("S", (), {"ptr": 7, "synchronize": lambda self: log.append("wait")}))
    monkeypatch.setattr(rt, "memcpyAsync", lambda to, at, n, way, stream: (log.append((way, stream)), copy(to, at, n, way, stream)))
    monkeypatch.setattr(rt, "memcpy", lambda *a: pytest.fail("it copied in the default stream"))
    np.testing.assert_array_equal(b.execute(b.compile(turns(3)), [X]).outputs[0], evaluate(turns(3), [X])[0])
    up, down = (rt.memcpyHostToDevice, 7), (rt.memcpyDeviceToHost, 7)
    assert log[:2] == [up, "wait"] and log[-2:] == [down, "wait"]


def test_the_card_is_not_asked_for_its_free_memory_at_every_call(card, monkeypatch):
    _, rt = card
    asked, real = [], fake_cupy.cuda.runtime.memGetInfo
    monkeypatch.setattr(fake_cupy.cuda.runtime, "memGetInfo", lambda: asked.append(1) or real())
    f = oc.omnijit(lambda a: a + 1, via="cuda", rt=rt)
    f(X)
    for life, more in ((1e9, 0), (-1.0, 20)):
        monkeypatch.setattr(cuda, "ASK_S", life)
        n = len(asked)
        for _ in range(20):
            f(X)
        assert len(asked) == n + more


def test_a_card_that_fails_while_an_argument_travels(card, monkeypatch):
    b, rt = card
    waits = []
    monkeypatch.setattr(fake_cupy.cuda, "get_current_stream", type("S", (), {"ptr": 0, "synchronize": lambda self: waits.append(1)}))
    monkeypatch.setattr(fake_cupy.cuda.runtime, "memcpyAsync", lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA_ERROR_ECC_UNCORRECTABLE")))
    x = np.arange(MB, dtype=np.int32)
    w = oc.omnijit(lambda a: a + 1, via="cuda", rt=rt)(x)
    assert w.provenance[0].target == "cpu" and waits
    np.testing.assert_array_equal(w.value, x + 1)
    assert not np.may_share_memory(w.call[2][0], x)


# ---------------------------------------------------------------- NVIDIA's compiler needs no card either

NVRTC = [p for d in site.getsitepackages() for p in glob.glob(f"{d}/nvidia/**/libnvrtc.so.*", recursive=True)]


def nvrtc(source, *options):
    """The compiler's log if it refuses, else None."""
    lib, prog, n = ctypes.CDLL(NVRTC[0]), ctypes.c_void_p(), ctypes.c_size_t()
    assert not lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"k.cu", 0, None, None)
    bad = lib.nvrtcCompileProgram(prog, len(options), (ctypes.c_char_p * len(options))(*(o.encode() for o in options)))
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, log)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return log.value.decode() if bad else None


@pytest.mark.skipif(not NVRTC, reason="pip install nvidia-cuda-nvrtc")
@pytest.mark.parametrize("d", [*CARRIERS, oc.f16], ids=str)
def test_nvidias_own_compiler_takes_the_kernels(d):
    product = oc.trace(lambda a: a @ a, [(d, (512, 512))])[0]
    assert codegen.lower(product, "cuda").kernels()[0].threads
    for g in (*(random_graph(s, d)[0] for s in range(12)), product):
        p = codegen.lower(swar.rewrite(g) if swar.packable(g) else g, "cuda")
        log = nvrtc(p.header + "\n".join(k.source for k in p.kernels()), "--gpu-architecture=compute_80", "-std=c++17", "-w", "--fmad=false")
        assert log is None, log
