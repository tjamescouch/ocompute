"""The memory guard, tried with small limits. Nothing here fills the machine."""
import contextlib
import gc
import os
import subprocess
import sys
import threading
import time
import types
import weakref

import numpy as np
import pytest
from test_runtime import Toy

import ocompute as oc
from ocompute import guard, memory
from ocompute.backends.base import RawResult, host_telemetry
from ocompute.backends.cpu import CpuBackend, run_program
from ocompute.backends.metal import MetalBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.codegen import lower
from ocompute.memory import MemoryShort, Trend
from ocompute.runtime import Runtime

MB, GB = 1 << 20, 1 << 30


def big(n, steps):
    """A loop over `n` f32 whose second value depends on every turn before it."""
    x = np.ones(n, np.float32)
    return oc.trace(lambda a: oc.iterate(lambda t, p, q: (p * 0.5 + q, p + 1.0), (a, a), steps), [(oc.f32, (n,))])[0], x


# ---------------------------------------------------------------- readings


def test_readings_are_of_this_machine(monkeypatch):
    monkeypatch.delenv("OCOMPUTE_MEMORY_FREE")
    assert 64 * MB < memory.available() <= memory.total() < memory.UNKNOWN
    before = memory.footprint()
    a = np.ones(200 * MB, np.uint8)
    assert before > 5 * MB and 190 * MB < memory.footprint() - before < 260 * MB
    del a
    assert memory.footprint(2**22 + 5) == 0  # no such process


def test_the_quick_reading_agrees_with_the_full_one(monkeypatch):
    held = []
    for n in (0, 1, 1, 100, 1):
        held.append(np.ones(n * MB, np.uint8))
        assert abs(memory._at_rest() - memory.footprint()) < 4 * MB
    held.clear()  # much is given back at once
    assert abs(memory._at_rest() - memory.footprint()) < 4 * MB
    monkeypatch.setattr(memory._system(), "last", (os.getpid() + 1, time.monotonic(), 0, 1 << 40), raising=False)  # as after a fork
    assert abs(memory._at_rest() - memory.footprint()) < 4 * MB


def test_telemetry_has_the_same_reading(monkeypatch):
    from ocompute.backends import base

    monkeypatch.setattr(base, "_cache", None)
    monkeypatch.setenv("OCOMPUTE_MEMORY_FREE", "5G")
    assert host_telemetry()["mem_free"] == 5 * GB


@pytest.mark.parametrize("text,want", [("16G", 16 * GB), ("1.5 GiB", 3 * GB // 2), ("512mb", 512 * MB), ("25%", 24 * GB), ("4096", 4096)])
def test_sizes(text, want):
    assert memory.size(text, 96 * GB) == want


@pytest.mark.parametrize("text", ["", "lots", "0", "-3G", "G"])
def test_bad_sizes_are_errors(text):
    with pytest.raises(ValueError):
        memory.size(text, 96 * GB)


# ---------------------------------------------------------------- the decision


def play(trend, used, left, dt=0.1):
    """The time at which it says stop."""
    for i, (u, f) in enumerate(zip(used, left)):
        if why := trend.verdict(int(u), int(f), i * dt):
            return i * dt, why
    return None, ""


def test_the_runaway_of_issue_8_is_stopped_early():
    """77 GB in ten seconds on a machine of 96, as measured."""
    t = [i / 10 for i in range(100)]
    at, why = play(Trend(48 * GB, 8 * GB), [7.7 * GB * x for x in t], [70 * GB - 7.7 * GB * x for x in t])
    assert at < 6.3 and "limit is 48.0 GiB" in why
    # With no cap to speak of, what is left on the machine stops it.
    at, why = play(Trend(500 * GB, 8 * GB), [7.7 * GB * x for x in t], [70 * GB - 7.7 * GB * x for x in t])
    assert at < 8.1 and "kept for everything else" in why


def test_steady_or_small_work_goes_on():
    assert play(Trend(48 * GB, 8 * GB), [40 * GB] * 50, [20 * GB] * 50)[0] is None
    # The machine is short, but not because of this, and stopping it would not help.
    assert play(Trend(48 * GB, 8 * GB), [10 * MB] * 50, [1 * GB] * 50)[0] is None


# ---------------------------------------------------------------- before


@pytest.mark.parametrize("make", [CpuBackend, OracleBackend])
def test_what_will_not_fit_is_never_started(monkeypatch, make):
    monkeypatch.setenv("OCOMPUTE_MEMORY", "300M")
    b = make()
    rt = Runtime([b])
    g, x = big(40 * MB, 2)  # 160 MB an array
    before = memory.footprint()
    with pytest.raises(MemoryShort, match="limit is 300 MiB"):
        rt.run(g, [x], f"({b.name}, strict=true)", False)
    assert memory.footprint() - before < 200 * MB
    rt.close()


def test_a_full_machine_refuses_big_work_and_runs_small(monkeypatch):
    monkeypatch.setenv("OCOMPUTE_MEMORY_FREE", "100M")
    with pytest.raises(MemoryShort, match="can spare 0 MiB"), memory.admit(300 * MB):
        pass
    with memory.admit(1 * MB):
        pass


def test_programs_side_by_side_share_the_limit(monkeypatch):
    monkeypatch.setenv("OCOMPUTE_MEMORY", "1G")
    order = []

    def second():
        with memory.admit(700 * MB):
            order.append("second")

    with memory.admit(700 * MB):
        t = threading.Thread(target=second)
        t.start()
        time.sleep(0.2)
        order.append("first")
    t.join(5)
    assert order == ["first", "second"] and not memory._booked


# ---------------------------------------------------------------- during


class Leaky(Toy):
    """Takes 40 MB a kernel and gives none back."""

    turns, made = 0, ()

    def execute(self, art, inputs):
        held, self.made = [], []
        for self.turns in range(1, 200):
            memory.checkpoint()
            held.append(np.ones(40 * MB, np.uint8))
            self.made.append(weakref.ref(held[-1]))
            time.sleep(0.02)
        return RawResult(super().execute(art, inputs).outputs, 0.0, "leaky", "native")


def test_a_runaway_is_stopped_and_its_memory_comes_back(monkeypatch):
    monkeypatch.setenv("OCOMPUTE_MEMORY", "600M")
    leaky, other = Leaky("leaky"), Toy("other")
    rt = Runtime([leaky, other])
    f = oc.trace(lambda a: a + 1.0, [(oc.f64, (4,))])[0]
    with pytest.raises(MemoryShort, match="stopped to keep this machine") as e:
        rt.run(f, [np.ones(4)], "leaky", True)
    assert leaky.turns < 40  # 1.6 GB, where all of it would be 8
    assert "other" not in str(e.value)  # a second try here would take the same memory again
    assert leaky.made and not any(r() is not None for r in leaky.made)  # though the error is still in hand
    assert not memory._runs
    rt.close()


def test_a_far_machine_may_still_take_it(monkeypatch):
    monkeypatch.setenv("OCOMPUTE_MEMORY", "600M")
    leaky, far = Leaky("leaky"), Toy("far")
    far.local = False
    rt = Runtime([leaky, far])
    w = rt.run(oc.trace(lambda a: a + 1.0, [(oc.f64, (4,))])[0], [np.ones(4)], "leaky", True)
    assert w.provenance[0].target == "far" and "leaky failed: stopped" in " ".join(w.provenance[0].notes)
    rt.close()


def test_compiled_cpu_code_is_stopped_from_outside(monkeypatch):
    b = CpuBackend()
    if not b.cc:
        pytest.skip("no C compiler")
    x = np.ones(1 << 16, np.int32)
    g = oc.trace(lambda a: oc.iterate(lambda t, p, q: (p + q, p + 1), (a, a), 3_000_000), [(oc.i32, x.shape)])[0]  # never settles
    monkeypatch.setattr(memory.Trend, "verdict", lambda self, used, left, now: "drill")
    rt = Runtime([b])
    t = time.monotonic()
    with pytest.raises(MemoryShort, match="drill"):
        rt.run(g, [x], "(cpu, strict=true)", False)
    assert time.monotonic() - t < 20
    rt.close()


def test_a_run_that_finished_keeps_its_answer(monkeypatch):
    monkeypatch.setattr(memory, "CHECK_S", 0.01)
    monkeypatch.setattr(memory.Trend, "verdict", lambda *a: "late")
    with memory.watch():
        time.sleep(0.1)


@pytest.mark.parametrize("fails", [False, True])
def test_a_graphics_program_lets_its_buffers_go_at_once(fails):
    """Metal and CUDA are walked by `run_program`. Python may not look for cycles for a long time."""
    p, made = lower(big(64, 3)[0], "cuda"), []

    def alloc(b, data):
        x = np.zeros(b.size, b.dtype.storage)
        made.append(weakref.ref(x))
        return x

    def call(k, reads, *outs):
        if fails and len(made) > 5:
            raise RuntimeError("the card fell off")
        return outs[0]

    gc.disable()
    try:
        with contextlib.suppress(RuntimeError):
            outs = run_program(p, [np.zeros(64, np.float32)], alloc, call)
            assert not fails
            del outs
        assert len(made) > 5 and not any(x() is not None for x in made)
    finally:
        gc.enable()


# ---------------------------------------------------------------- Metal's queue


class Lazy:
    """An MLX array as far as memory goes: it keeps what it is made from until it is computed."""

    live = peak = 0

    def __init__(self, nbytes, sources=()):
        self.nbytes, self.sources, self.done = nbytes, sources, False
        Lazy.live += nbytes
        Lazy.peak = max(Lazy.peak, Lazy.live)

    def __del__(self):
        Lazy.live -= self.nbytes

    def __array__(self, dtype=None, copy=None):
        return np.zeros(self.nbytes // 4, np.float32)


def fake_mlx():
    def compute(*xs):
        todo = list(xs)
        while todo:
            x = todo.pop()
            if not x.done:
                todo += x.sources
                x.done, x.sources = True, ()

    def metal_kernel(**kw):
        return lambda inputs, output_shapes, **k: [Lazy(4 * output_shapes[0][0], tuple(inputs))]

    said = {"cache": 90 * GB, "memory": 100 * GB}

    def setter(k):
        def put(n):
            old, said[k] = said[k], n
            return old
        return put

    mx = types.SimpleNamespace(
        fast=types.SimpleNamespace(metal_kernel=metal_kernel), eval=compute, stream=lambda s: contextlib.nullcontext(), gpu=0,
        zeros=lambda shape, dtype: Lazy(4 * shape[0]), array=lambda a: Lazy(a.nbytes), set_cache_limit=setter("cache"), set_memory_limit=setter("memory"),
        get_active_memory=lambda: 0, get_cache_memory=lambda: 0, clear_cache=lambda: None, float32=0, int32=0)
    return mx, said


def test_metal_queues_by_bytes_and_puts_mlx_limits_back(monkeypatch):
    monkeypatch.setenv("OCOMPUTE_MEMORY", "8G")  # so at most 1 GB waits
    b = MetalBackend()
    b._mx, said = fake_mlx()
    b.device = "fake"
    n = 16 * MB  # 64 MB an array, two a turn
    g, x = big(n, 200)
    art = b.compile(g)
    Lazy.peak = Lazy.live
    b.execute(art, [x])
    assert Lazy.peak < 2 * GB  # 25 GB if all 400 waited, 16 GB at 256
    assert said == {"cache": 90 * GB, "memory": 100 * GB}


# ---------------------------------------------------------------- any command

EATER = "import time\nheld = []\nwhile True:\n    held.append(bytearray(b'x') * (30 << 20)); time.sleep(0.02)\n"


def guarded(*args, **env):
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    return subprocess.run([sys.executable, "-m", "ocompute.guard", *args], capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONPATH": src, **env})


def test_guard_stops_a_script_that_never_heard_of_ocompute(tmp_path):
    # The eater is a grandchild, and its parent would start another.
    (tmp_path / "eat.py").write_text(EATER)
    (tmp_path / "sweep.py").write_text(f"import subprocess, sys\nwhile True:\n    p = subprocess.Popen([sys.executable, {str(tmp_path / 'eat.py')!r}]); print(p.pid, flush=True); p.wait()\n")
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        r = guarded("--limit", "600M", "--", sys.executable, str(tmp_path / "sweep.py"))
        assert r.returncode == 137 and "stopped the command" in r.stderr and "limit is 600 MiB" in r.stderr
        time.sleep(0.2)
        for pid in map(int, r.stdout.split()):
            assert memory.footprint(pid) == 0
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_guard_passes_everything_else_through():
    r = guarded("--limit", "2G", "--", sys.executable, "-c", "import os, sys; print(os.environ['OCOMPUTE_MEMORY']); sys.exit(7)")
    assert r.returncode == 7 and r.stdout.strip() == str(2 * GB)


def test_guard_does_not_start_on_a_full_machine():
    r = guarded("--reserve", "2G", "--", sys.executable, "-c", "print('ran')", OCOMPUTE_MEMORY_FREE="1G")
    assert r.returncode == 137 and "not started" in r.stderr and not r.stdout


def test_a_reused_process_number_is_not_family():
    assert guard.family({os.getpid(): "some other time"}) == {}
    assert os.getpid() in guard.family({os.getpid(): ""})
