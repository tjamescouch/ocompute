"""The CUDA back end around its kernels: failing over, waiting, and giving memory back. No card needed."""
import ctypes
import glob
import shutil
import site

import fake_cupy
import numpy as np
import pytest
from fuzz import CARRIERS, random_graph

import ocompute as oc
from ocompute import codegen, memory, swar, thermal
from ocompute.backends import cuda
from ocompute.backends.base import BackendError
from ocompute.backends.cpu import CpuBackend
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
    stream = type("S", (), {"synchronize": lambda self: waits.append(1)})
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
    for s in range(12):
        g, _ = random_graph(s, d)
        p = codegen.lower(swar.rewrite(g) if swar.packable(g) else g, "cuda")
        log = nvrtc(p.header + "\n".join(k.source for k in p.kernels()), "--gpu-architecture=compute_80", "-std=c++17", "-w", "--fmad=false")
        assert log is None, log
