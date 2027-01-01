import os
import pathlib
import sys
import threading
import time
import types

import numpy as np
import pytest
from test_remote import WORKER
from test_runtime import Toy

import ocompute as oc
from ocompute import thermal, wire
from ocompute.backends import base, metal
from ocompute.backends.base import BackendError, host_telemetry
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.router import TooHotError
from ocompute.runtime import Runtime

X = np.arange(6.0)


@pytest.fixture
def real(monkeypatch):
    """Take away the calm that conftest gives, and put fakes in place of the machine."""
    monkeypatch.delenv("OCOMPUTE_HEAT")
    said = {}
    monkeypatch.setattr(thermal, "_run", lambda *cmd: next((v for k, v in said.items() if k in " ".join(cmd)), None))
    monkeypatch.setattr(thermal.shutil, "which", lambda n: "/x" if any("temperature" in k or "clocks" in k for k in said) else None)
    monkeypatch.setattr(thermal, "TTL_S", 0.0)
    monkeypatch.setattr(thermal, "SYS", pathlib.Path("/nonexistent"))
    return said


def put(root, files):
    for k, v in files.items():
        p = root / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{v}\n")


# ---------------------------------------------------------------- readings


CALM_PMSET = "Note: No thermal warning level has been recorded\nNote: No performance warning level has been recorded\n"  # as printed by an M3 Ultra


@pytest.mark.parametrize("said,want", [
    ({"notifyutil": "com.apple.system.thermalpressurelevel 0\n", "pmset": CALM_PMSET}, 0),
    ({"notifyutil": "com.apple.system.thermalpressurelevel 1\n"}, 1),
    ({"notifyutil": "com.apple.system.thermalpressurelevel 2\n", "pmset": CALM_PMSET}, 2),
    ({"pmset": "CPU_Speed_Limit \t= 70\n"}, 2),
    ({"pmset": "CPU_Speed_Limit \t= 100\n"}, 0),
    ({"pmset": CALM_PMSET}, None),  # silence is not calm
    ({}, None)])
def test_macos(real, monkeypatch, said, want):
    monkeypatch.setattr(thermal.sys, "platform", "darwin")
    real.update(said)
    n, source = thermal.level()
    assert n == want and ("not managed" in source) == (want is None)


@pytest.mark.parametrize("files,want", [
    ({"temp1_input": 60000, "temp1_max": 80000, "temp1_crit": 100000}, 0),
    ({"temp1_input": 85000, "temp1_max": 80000, "temp1_crit": 100000}, 1),
    ({"temp1_input": 98000, "temp1_max": 80000, "temp1_crit": 100000}, 2),
    ({"temp1_input": 99000}, None)])  # no declared limit, so no opinion
def test_linux_sensors_use_their_own_limits(real, monkeypatch, tmp_path, files, want):
    monkeypatch.setattr(thermal.sys, "platform", "linux")
    monkeypatch.setattr(thermal, "SYS", tmp_path)
    put(tmp_path, {"class/hwmon/hwmon0/name": "coretemp", **{f"class/hwmon/hwmon0/{k}": v for k, v in files.items()},
                   "class/hwmon/hwmon1/name": "nvme", "class/hwmon/hwmon1/temp1_input": 99000, "class/hwmon/hwmon1/temp1_crit": 80000})
    assert thermal.level()[0] == want


@pytest.mark.parametrize("temp,want", [(70000, 0), (86000, 1), (91000, 2)])
def test_linux_zones(real, monkeypatch, tmp_path, temp, want):
    monkeypatch.setattr(thermal.sys, "platform", "linux")
    monkeypatch.setattr(thermal, "SYS", tmp_path)
    z = "class/thermal/thermal_zone0/"
    put(tmp_path, {z + "type": "cpu-thermal", z + "temp": temp, z + "trip_point_0_type": "passive", z + "trip_point_0_temp": 90000,
                   z + "trip_point_1_type": "critical", z + "trip_point_1_temp": 110000})
    assert thermal.level()[0] == want


def test_a_rising_throttle_counter_is_hot(real, monkeypatch, tmp_path):
    monkeypatch.setattr(thermal.sys, "platform", "linux")
    monkeypatch.setattr(thermal, "SYS", tmp_path)
    monkeypatch.setattr(thermal, "HELD_S", 0.2)
    f = "devices/system/cpu/cpu0/thermal_throttle/core_throttle_count"
    put(tmp_path, {f: 41})
    assert thermal.level() == (0, "CPU throttle counter")  # old events are history
    put(tmp_path, {f: 42})
    assert thermal.level()[0] == 2
    time.sleep(0.25)
    assert thermal.level()[0] == 0


@pytest.mark.parametrize("said,want", [
    ({"temperature.gpu.tlimit": "30, Not Active, Not Active\n"}, 0),
    ({"temperature.gpu.tlimit": "30, Not Active, Not Active\n4, Not Active, Not Active\n"}, 1),  # the hottest card counts
    ({"temperature.gpu.tlimit": "0, Not Active, Not Active\n"}, 2),
    ({"temperature.gpu.tlimit": "[N/A], Not Active, Active\n"}, 2),
    ({"query-gpu=clocks_event_reasons": "Active, Not Active\n"}, 2),
    ({"query-gpu=clocks_throttle_reasons": "Not Active, Not Active\n"}, 0),
    ({"temperature.gpu.tlimit": "[N/A], [N/A], [N/A]\n"}, None)])
def test_nvidia(real, monkeypatch, said, want):
    monkeypatch.setattr(thermal.sys, "platform", "linux")
    real.update(said)
    assert thermal.level()[0] == want


def test_a_hot_gpu_makes_a_calm_mac_or_pc_hot_and_a_broken_sensor_is_ignored(real, monkeypatch):
    monkeypatch.setattr(thermal, "_nvidia", lambda: (2, "NVIDIA GPU"))
    monkeypatch.setattr(thermal, "_linux", lambda: (0, "x"))
    monkeypatch.setattr(thermal.sys, "platform", "linux")
    assert thermal.level() == (2, "NVIDIA GPU")
    monkeypatch.setattr(thermal, "_nvidia", lambda: 1 / 0)
    assert thermal.level() == (0, "x")


def test_this_machine_answers_without_raising(real, monkeypatch):
    monkeypatch.undo()
    monkeypatch.delenv("OCOMPUTE_HEAT", raising=False)
    n, source = thermal.level()
    assert (n is None or n >= 0) and source


def test_telemetry_carries_the_heat(monkeypatch):
    assert (host_telemetry()["heat"], host_telemetry()["throttled"]) == (0, False)
    monkeypatch.setattr(thermal, "level", lambda: (2, "test"))
    t = CpuBackend().probe()
    assert t.heat == 2 and t.throttled and t.heat_source == "test"


# ---------------------------------------------------------------- the governor


def test_the_governor_rests_when_warm_and_stops_until_calm_when_hot():
    now = [0]
    g = thermal.governor("box", lambda: (now[0], "test"))
    assert g is thermal.governor("box") and g.ready(5.0)
    now[0] = 1
    assert g.ready() and not g.ready(0.2) and not g.hot
    time.sleep(0.25)
    assert g.ready()
    now[0] = 2
    assert not g.ready() and g.hot
    now[0] = 1
    assert not g.ready() and g.hot  # merely warm
    now[0] = 0
    assert g.ready() and len(g.log) == 2


def test_a_lost_sensor_does_not_free_a_hot_machine_at_once(monkeypatch):
    now = [2]
    g = thermal.governor("box", lambda: (now[0], "test"))
    assert not g.ready()
    now[0] = None
    assert not g.ready()
    monkeypatch.setattr(thermal, "LOST_S", 0.0)
    assert g.ready() and "no longer managed" in g.log[-1]


# ---------------------------------------------------------------- the router


def test_a_hot_target_waits_and_is_never_run_anyway():
    a = Toy("only")
    rt = Runtime([a])
    f = oc.omnijit(lambda x: x * x, rt=rt)
    a.health = {"throttled": True, "heat": 2}
    with pytest.raises(oc.RoutingError, match="too hot"):
        f.on("(only, queue=0, heat_wait=0.3)")(X)
    assert a.runs == 0
    threading.Timer(0.3, lambda: a.health.update(throttled=False, heat=1)).start()  # warm is not enough
    threading.Timer(0.9, lambda: a.health.update(heat=0)).start()
    t = time.monotonic()
    w = f.on("(only, queue=0)")(X)
    assert time.monotonic() - t > 0.8 and "waited" in w.notes[0]
    rt.close()


def test_a_hot_target_is_not_even_a_fallback():
    a, b = Toy("a", speed=1e12), Toy("b")
    rt = Runtime([a, b])
    b.health, a.fail = {"throttled": True, "heat": 3}, "run"
    with pytest.raises(BackendError):
        oc.omnijit(lambda x: x * x, rt=rt)(X)
    assert b.runs == 0
    rt.close()


def test_a_busy_target_beats_a_hot_one():
    a, b = Toy("a", speed=1e12), Toy("b")
    rt = Runtime([a, b])
    a.health, b.health = {"throttled": True, "heat": 2}, {"load": 9.0}
    assert oc.omnijit(lambda x: x * x, rt=rt).on("(a, queue=0)")(X).provenance[0].target == "b"
    rt.close()


# ---------------------------------------------------------------- in the middle of a program


def loop(steps=2000):
    return lambda x: oc.iterate(lambda t, s: oc.roll(s, 1, 0) * 0.5 + x, x, steps)


@pytest.fixture
def quick(monkeypatch, tmp_path):
    f = tmp_path / "heat"
    f.write_text("0")
    monkeypatch.setenv("OCOMPUTE_HEAT", str(f))
    monkeypatch.setattr(thermal, "TTL_S", 0.01)
    monkeypatch.setattr(thermal, "CHECK_S", 0.0)
    thermal.reset()
    return f


def test_a_long_loop_pauses_and_goes_on_to_the_same_answer(quick):
    b, x = CpuBackend(), np.random.default_rng(0).normal(size=4096)
    g, _ = oc.trace(loop(), [(oc.f64, (4096,))])
    art = b.compile(g)
    calm = b.execute(art, [x])
    quick.write_text("2")
    thermal.reset()  # or the calm reading may still stand
    thermal.level()
    threading.Timer(0.8, quick.write_text, ["0"]).start()
    t = time.monotonic()
    r = b.execute(art, [x])
    assert time.monotonic() - t > 0.5
    np.testing.assert_array_equal(r.outputs[0], calm.outputs[0])
    b.close()


def heats_up_part_way(quick, body, cool_after=None):
    """Runs `body(steps)` calm, then again with the heat rising once it is under way."""
    b, x = CpuBackend(), np.random.default_rng(0).normal(size=4096)
    steps, took = 50_000, 0.0
    while took < 0.3:  # long enough on this machine to be interrupted
        steps *= 2
        art = b.compile(oc.trace(body(steps), [(oc.f64, x.shape)])[0])
        t = time.monotonic()
        calm = b.execute(art, [x]).outputs[0]
        took = time.monotonic() - t
    timers = [threading.Timer(0.05, quick.write_text, ["2"])]
    if cool_after:
        timers.append(threading.Timer(0.05 + cool_after, quick.write_text, ["0"]))
    for s in timers:
        s.start()
    t = time.monotonic()
    try:
        return calm, b.execute(art, [x]).outputs[0], time.monotonic() - t
    finally:
        for s in timers:
            s.join()
        b.close()


LONG = {"every thread meets each turn": loop,
        "blocks take all their turns alone": lambda steps: lambda x: oc.iterate(lambda t, s: s * 0.999999 + x, x, steps)}


@pytest.mark.parametrize("kind", LONG)
def test_compiled_code_pauses_when_it_gets_hot_part_way(quick, kind):
    calm, again, paused = heats_up_part_way(quick, LONG[kind], cool_after=2.0)
    assert paused > 1.9  # it did not finish while hot
    np.testing.assert_array_equal(again, calm)


class _FakeClock:
    """A clock the thermal wait loop can advance without sleeping for real."""

    def __init__(self, start=1_000.0):
        self.now = start

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(float(seconds), 0.0)


@pytest.mark.parametrize("kind", LONG)
def test_compiled_code_that_stays_hot_gives_the_work_back(quick, monkeypatch, kind):
    monkeypatch.setattr(thermal, "PAUSE_S", 0.3)
    clock = _FakeClock()
    monkeypatch.setattr(thermal.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(thermal.time, "sleep", clock.sleep)
    quick.write_text("2")
    thermal.reset()
    assert thermal.level()[0] == 2  # the injected reading, not the runner's sensors
    b, x = CpuBackend(), np.random.default_rng(0).normal(size=4096)
    try:
        art = b.compile(oc.trace(LONG[kind](2000), [(oc.f64, x.shape)])[0])
        with pytest.raises(BackendError, match="too hot") as e:
            b.execute(art, [x])
        assert e.value.retryable
    finally:
        b.close()


def test_a_machine_that_stays_hot_gives_the_work_back(quick, monkeypatch):
    monkeypatch.setattr(thermal, "PAUSE_S", 0.3)
    quick.write_text("2")
    thermal.reset()  # or the calm reading may still stand
    thermal.level()
    b = CpuBackend()
    g, _ = oc.trace(loop(), [(oc.f64, (64,))])
    with pytest.raises(BackendError, match="too hot") as e:
        b.execute(b.compile(g), [np.ones(64)])
    assert e.value.retryable
    b.close()


def test_metal_looks_up_about_once_a_second(monkeypatch):
    assert metal.flush_after(8, 0.001) == metal.FLUSH and metal.flush_after(8, 4.0) == 2 and metal.flush_after(1, 90.0) == 1

    evals = []

    class Fake:  # MLX without a GPU: arrays are numpy's, kernels give zeros
        gpu, float32 = None, np.float32
        mx_metal = types.SimpleNamespace(is_available=lambda: True)
        fast = types.SimpleNamespace(metal_kernel=lambda **k: lambda **a: [np.zeros(s, d) for s, d in zip(a["output_shapes"], a["output_dtypes"])])
        array, zeros = staticmethod(np.array), staticmethod(lambda s, dtype: np.zeros(s, dtype))
        eval = staticmethod(lambda *a: evals.append(len(a)))
        set_cache_limit = set_memory_limit = staticmethod(lambda n: 0)
        get_active_memory = get_cache_memory = clear_cache = staticmethod(lambda: 0)

        @staticmethod
        def stream(_):
            import contextlib

            return contextlib.nullcontext()

    b, looks = metal.MetalBackend(), []
    b._mx, b.device = Fake, "fake"
    monkeypatch.setattr(metal.thermal, "checkpoint", lambda: looks.append(1))
    g, _ = oc.trace(loop(600), [(oc.f32, (64,))])
    r = b.execute(b.compile(g), [np.ones(64, np.float32)])
    kernels = r.counters["kernels"]
    assert kernels >= 600 and len(evals) - 2 == kernels // metal.FLUSH  # a short program is cut no finer than before


# ---------------------------------------------------------------- the worker


def test_a_hot_worker_over_a_real_pipe(tmp_path, monkeypatch):
    f = tmp_path / "far"
    f.write_text("0")
    b = oc.RemoteBackend("far", ["env", f"OCOMPUTE_HEAT={f}", *WORKER])
    assert b.heat()[0] is None and b.host == "far" and b.pipe.proc is None  # asking never dials
    t = b.probe()
    assert t.heat == 0
    f.write_text("2")
    end = time.monotonic() + 10
    while b.heat()[0] != 2 and time.monotonic() < end:
        time.sleep(0.05)
    assert b.heat()[0] == 2 and "far" in b.heat()[1]
    rt = Runtime([b])
    b._seen = None
    with pytest.raises(oc.RoutingError, match="too hot"):
        oc.omnijit(lambda x: x * x, rt=rt).on("(far, strict=true, heat_wait=0.3)")(X)
    f.write_text("0")
    w = oc.omnijit(lambda x: x * x, rt=rt).on("(far, strict=true, heat_wait=20)")(X)
    np.testing.assert_array_equal(w.value, X * X)
    assert "remote_compile_s" in dict(w.provenance[0].counters)
    rt.close()


def test_heat_does_not_wait_for_a_busy_worker():
    b = oc.RemoteBackend("far", WORKER)
    b.probe()
    b._heard = float("-inf")
    with b.lock:
        t = time.monotonic()
        assert b.heat()[0] == 0 and time.monotonic() - t < 0.1
    b.close()


def test_another_protocol_is_refused_by_number(tmp_path):
    src = pathlib.Path(wire.__file__).parents[1]
    old = f"import sys; sys.path.insert(0, {str(src)!r})\nfrom ocompute import wire\nwhile wire.read(sys.stdin.buffer): wire.write(sys.stdout.buffer, {{'ok': True, 'protocol': 1, 'targets': []}})"
    b = oc.RemoteBackend("far", [sys.executable, "-c", old])
    t = b.probe()
    assert not t.available and "protocol 1" in t.reason and f"speaks {base.PROTOCOL}" in t.reason
    g, _ = oc.trace(lambda x: x * x, [(oc.f64, (6,))])
    with pytest.raises(BackendError, match="same version"):
        b.execute(b.compile(g), [X])
    b.close()
    assert os.environ["OCOMPUTE_HEAT"] == "0"


# ---------------------------------------------------------------- a cluster in the heat


class Box(OracleBackend):
    """The interpreter as a machine of its own, with a temperature."""

    auto = True

    def __init__(self, name, speed=1e9):
        super().__init__()
        self.name = self.label = self.host = name
        self.ops_per_s, self.temp, self.runs, self.hook = speed, 0, 0, lambda: None

    def heat(self):
        return self.temp, "test"

    def execute(self, art, inputs):
        self.runs += 1
        self.hook()
        return super().execute(art, inputs)


@pytest.fixture
def boxes():
    thermal.reset()
    a, b = Box("a"), Box("b")
    rt = Runtime([a, b, OracleBackend()])
    yield rt, a, b
    rt.close()


def spread(rt, via="cluster(tile=2)"):
    x = oc.array(np.arange(64 * 8).reshape(64, 8) % 101, oc.gf(101))
    return oc.omnijit(lambda x: x * x + x, via=via, rt=rt)(x)


def test_a_hot_machine_gets_no_tile(boxes):
    rt, a, b = boxes
    good = spread(rt).value
    a.runs, a.temp = 0, 2
    assert np.array_equal(spread(rt).value, good) and a.runs == 0


def test_a_machine_that_heats_up_mid_job_stops_and_the_other_finishes(boxes):
    rt, a, b = boxes
    a.hook = lambda: setattr(a, "temp", 2)
    b.hook = lambda: time.sleep(0.01)
    good = spread(rt, "cluster(b, tile=2)").value
    assert np.array_equal(spread(rt).value, good) and a.runs <= 1


def test_a_job_waits_for_a_hot_cluster_to_cool_or_says_it_did_not(boxes):
    rt, a, b = boxes
    a.temp = b.temp = 2
    with pytest.raises(TooHotError, match="too hot"):
        spread(rt, "cluster(tile=2, heat_wait=0.2)")
    assert a.runs == b.runs == 0
    threading.Timer(0.3, setattr, (b, "temp", 0)).start()
    t = time.monotonic()
    spread(rt)
    assert time.monotonic() - t > 0.25 and a.runs == 0


def test_stopping_to_cool_is_not_a_fault(boxes):
    rt, a, b = boxes
    left = [3]

    def overheat():
        if left[0]:
            left[0] -= 1
            a.temp = 2
            threading.Timer(0.05, setattr, (a, "temp", 0)).start()
            raise BackendError("stopped to cool", retryable=True)

    a.hook = overheat
    assert spread(rt, "cluster(a, tile=2)").value is not None and left == [0]


def test_a_target_rated_hopeless_is_a_last_resort(boxes):
    rt, a, b = boxes
    a.ops_per_s = 1.0
    spread(rt)
    assert a.runs == 0
    b.hook = lambda: (_ for _ in ()).throw(BackendError("gone"))
    spread(rt)
    assert a.runs


def test_a_dominant_target_takes_a_short_exact_job_whole_unless_hot(boxes):
    rt, a, b = boxes
    for box, speed in ((a, 1e12), (b, 1e11)):
        box.latency_s, box.ops_per_s, box.bytes_per_s = 0.0, speed, 1e15
    x = oc.array(np.arange(1 << 20).reshape(1024, 1024) % 101, oc.gf(101))
    f = oc.omnijit(lambda x: oc.iterate(lambda t, s: s * s + x, x, 40), via="cluster", rt=rt)
    missing = rt.register(Box("missing", 1e15))
    missing.probe = lambda: base.Telemetry(False, "not here")
    w = f(x)
    assert (a.runs, b.runs, len(w.provenance)) == (1, 0, 1) and "ran whole" in w.provenance[0].notes[0]
    a.temp = 2
    hot = f(x)
    assert a.runs == 1 and b.runs and np.array_equal(hot.value, w.value)
