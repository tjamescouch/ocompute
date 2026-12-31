"""How hot this machine is, and when to stop. Reads only what needs no admin rights.

Levels follow macOS's thermal pressure: 0 calm, 1 warm, 2 or more hot. None means
that nothing here reports heat: such a machine is not managed, which is not the
same as calm, and `source` says so.
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Callable, Optional

Reading = tuple[Optional[int], str]

TTL_S = 1.0  # how long a reading stands
CHECK_S = 0.5  # how often a running program looks
PAUSE_S = 600.0  # how long a running program waits to cool before it gives up
LOST_S = 60.0  # a hot machine whose sensor goes silent stays stopped this long
HELD_S = 5.0  # a throttling event counts as hot for this long
SYS = pathlib.Path("/sys")

UNKNOWN: Reading = (None, "no heat reading on this machine; heat is not managed")


def _run(*cmd) -> str | None:
    """Standard output, or None if the command is missing, slow or refuses."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return r.stdout if r.returncode == 0 else None


# ---------------------------------------------------------------- macOS


def _macos() -> Reading | None:
    key = "com.apple.system.thermalpressurelevel"
    if m := re.search(rf"{re.escape(key)}\s+(\d+)", _run("notifyutil", "-g", key) or ""):
        return int(m[1]), "macOS thermal pressure"
    # For Intel Macs. An M3 Ultra printed no such line.
    if m := re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", _run("pmset", "-g", "therm") or ""):
        return (2 if int(m[1]) < 100 else 0), "macOS CPU speed limit"
    return None


# ---------------------------------------------------------------- Linux

_counts: dict[str, int] = {}
_rose = float("-inf")


def _number(p: pathlib.Path) -> int | None:
    try:
        return int(p.read_text())
    except (OSError, ValueError):
        return None


def _throttle_counters() -> Reading | None:
    """Intel's own count of thermal throttling. A rise means it is happening now."""
    global _rose
    seen = False
    for p in SYS.glob("devices/system/cpu/cpu[0-9]*/thermal_throttle/*_throttle_count"):
        if (n := _number(p)) is None:
            continue
        seen = True
        if n > _counts.setdefault(str(p), n):
            _rose = time.monotonic()
        _counts[str(p)] = n
    return ((2 if time.monotonic() - _rose < HELD_S else 0), "CPU throttle counter") if seen else None


def _against(temp: int, stop: int, warm: int) -> int:
    return 2 if temp >= stop else 1 if temp >= warm else 0


def _temperatures() -> Reading | None:
    """Each sensor against the limits that the hardware itself declares, in
    thousandths of a degree. A sensor that declares none says nothing."""
    got: list[tuple[int, str]] = []
    for chip in SYS.glob("class/hwmon/hwmon*"):
        try:
            name = (chip / "name").read_text().strip()
        except OSError:
            continue
        if not re.search(r"core|k10|zenpower|cpu|soc|gpu", name):
            continue  # disks and radios have limits of their own, and we do not heat them
        for p in chip.glob("temp*_input"):
            t = _number(p)
            crit, top = (_number(p.with_name(p.name.replace("_input", e))) for e in ("_crit", "_max"))
            limit = crit if crit and crit > 0 else top
            if t is None or not limit or limit <= 0:
                continue
            warm = min(top, limit - 10_000) if top and top > 0 else limit - 10_000
            got.append((_against(t, limit - 3_000, warm), f"{name} temperature"))
    for zone in SYS.glob("class/thermal/thermal_zone*"):
        try:
            name = (zone / "type").read_text().strip()
        except OSError:
            continue
        t = _number(zone / "temp")
        if t is None or not re.search(r"cpu|soc|gpu|pkg|package|acpitz|core", name, re.I):
            continue
        for p in zone.glob("trip_point_*_type"):
            try:
                kind = p.read_text().strip()
            except OSError:
                continue
            at = _number(p.with_name(p.name.replace("_type", "_temp")))
            if not at or at <= 0:
                continue
            if kind in ("passive", "hot"):  # where the kernel starts to slow it
                got.append((_against(t, at, at - 5_000), f"{name} temperature"))
            elif kind == "critical":
                got.append((_against(t, at - 3_000, at - 10_000), f"{name} temperature"))
    return max(got, key=lambda r: r[0]) if got else None


def _linux() -> Reading | None:
    got = [r for r in (_throttle_counters(), _temperatures()) if r]
    return max(got, key=lambda r: r[0] or 0) if got else None


# ---------------------------------------------------------------- NVIDIA

_QUERIES = [["temperature.gpu.tlimit", "clocks_event_reasons.hw_thermal_slowdown", "clocks_event_reasons.sw_thermal_slowdown"],
            ["clocks_event_reasons.hw_thermal_slowdown", "clocks_event_reasons.sw_thermal_slowdown"],
            ["clocks_throttle_reasons.hw_thermal_slowdown", "clocks_throttle_reasons.sw_thermal_slowdown"]]
_nvidia_query = 0  # the first form that this driver understands
_nvidia_after = 0.0


def _nvidia() -> Reading | None:
    global _nvidia_query, _nvidia_after
    if time.monotonic() < _nvidia_after or not shutil.which("nvidia-smi"):
        return None
    for i in range(_nvidia_query, len(_QUERIES)):
        out = _run("nvidia-smi", f"--query-gpu={','.join(_QUERIES[i])}", "--format=csv,noheader,nounits")
        if not out or not out.strip():
            continue
        _nvidia_query = i
        levels = []
        for line in out.strip().splitlines():
            for field, v in zip(_QUERIES[i], (v.strip() for v in line.split(","))):
                if field.endswith("tlimit"):  # degrees left before it slows itself
                    if re.fullmatch(r"-?\d+", v):
                        levels.append(_against(-int(v), 0, -5))
                elif v in ("Active", "Not Active"):
                    levels.append(2 if v == "Active" else 0)
        return (max(levels), "NVIDIA GPU") if levels else None
    _nvidia_after = time.monotonic() + 60  # no driver, most likely: do not ask every second
    return None


# ---------------------------------------------------------------- this machine

_guard = threading.Lock()  # one reading at a time
_last: tuple[float, Reading] | None = None
_reading = False


def _forced(text: str) -> Reading:
    """OCOMPUTE_HEAT: a level, or a file that holds one. For tests and drills."""
    try:
        return int(text if text.strip().isdigit() else pathlib.Path(text).read_text()), "OCOMPUTE_HEAT"
    except (OSError, ValueError):
        return None, "OCOMPUTE_HEAT is not a level"


def _read() -> Reading:
    if text := os.environ.get("OCOMPUTE_HEAT"):
        return _forced(text)
    got = []
    for f in (_macos if sys.platform == "darwin" else _linux, _nvidia):
        try:
            if r := f():
                got.append(r)
        except Exception:  # a sensor must never stop a computation
            pass
    return max(got, key=lambda r: r[0] or 0) if got else UNKNOWN


def level() -> Reading:
    """The hottest thing this machine reports, and what reported it."""
    global _last
    if _last and time.monotonic() - _last[0] < TTL_S:
        return _last[1]
    with _guard:
        if not (_last and time.monotonic() - _last[0] < TTL_S):
            r = _read()
            _last = time.monotonic(), r
        return _last[1]


def peek() -> Reading:
    """`level()` without waiting: the last reading, renewed in the background."""
    global _reading
    last = _last
    if not (last and time.monotonic() - last[0] < TTL_S) and not _reading:
        _reading = True

        def renew():
            global _reading
            try:
                level()
            finally:
                _reading = False

        threading.Thread(target=renew, name="ocompute-heat", daemon=True).start()
    return last[1] if last else (None, "not read yet")


# ---------------------------------------------------------------- when to stop


class Governor:
    """One machine's right to take work, shared by everything that runs on it.

    Warm: it rests as long as it worked. Hot: it takes nothing until it is calm,
    not merely warm, so that it does not flap.
    """

    def __init__(self, host: str, read: Callable[[], Reading]):
        self.host, self.read = host, read
        self.hot, self.rest_until, self.log = False, 0.0, []
        self._heard = 0.0  # when the last real reading came
        self.lock = threading.Lock()

    def _look(self) -> int | None:
        n, source = self.read()
        now = time.monotonic()
        if n is not None:
            self._heard = now
        elif self.hot and now - self._heard < LOST_S:
            return None  # it was hot when last heard from
        was, self.hot = self.hot, n is not None and (n >= 2 or (self.hot and n > 0))
        if self.hot and not was:
            self._say(f"{self.host} is hot ({source}); stopped taking work")
        elif was and not self.hot:
            self._say(f"{self.host} is calm; back to work" if n is not None else f"{self.host} stopped reporting heat; no longer managed")
        return n

    def _say(self, text: str):
        self.log.append(text)
        del self.log[:-100]

    def ready(self, ran_s: float = 0.0) -> bool:
        """May it take work now? Pass how long the last piece ran, once, when it ends."""
        with self.lock:
            n = self._look()
            if n == 1 and ran_s > 0:
                self.rest_until = max(self.rest_until, time.monotonic() + ran_s)
            return not self.hot and time.monotonic() >= self.rest_until

    def too_hot(self) -> bool:
        with self.lock:
            self._look()
            return self.hot


_governors: dict[str, Governor] = {}


def governor(host: str = "local", read: Callable[[], Reading] | None = None) -> Governor:
    """The machine's one governor. A new `read` takes the place of the old."""
    with _guard_g:
        g = _governors.get(host)
        if g is None:
            g = _governors[host] = Governor(host, read or peek)
        elif read is not None:
            g.read = read
        return g


_guard_g = threading.Lock()
_next = 0.0


def checkpoint() -> None:
    """Called between kernels. Almost always one clock read; if this machine is
    hot, waits here until it is calm, and gives up after `PAUSE_S`."""
    global _next
    now = time.monotonic()
    if now < _next:
        return
    _next = now + CHECK_S
    g = governor("local")
    if not g.too_hot():
        return
    while g.too_hot():
        if time.monotonic() - now > PAUSE_S:
            raise _gave_up()
        time.sleep(min(0.1, PAUSE_S / 4))


def _gave_up() -> Exception:
    from .backends.base import BackendError

    return BackendError(f"this machine stayed too hot for {PAUSE_S:.3g} s; the work was stopped", retryable=True)


class _Run:
    def __init__(self, tell):
        self.tell, self.since, self.said = tell, None, 0


_runs: set[_Run] = set()
_guard_r = threading.Lock()
_watching = False


def _look_after_runs():
    global _watching
    while True:
        time.sleep(max(CHECK_S, 0.01))
        try:
            hot = governor("local").too_hot()
        except Exception:  # a sensor must never stop a computation
            hot = False
        now = time.monotonic()
        with _guard_r:
            if not _runs:
                _watching = False
                return
            for r in _runs:
                r.since = (r.since or now) if hot else None
                say = 2 if r.said == 2 or (hot and now - r.since > PAUSE_S) else int(hot)
                if say != r.said:
                    r.said = say
                    r.tell(say)


@contextmanager
def watch(tell: Callable[[int], None]):
    """For compiled code that cannot call `checkpoint`. While the block runs,
    `tell(1)` says to pause, `tell(0)` to go on, and `tell(2)` to give up, after
    which the block ends in the same error as `checkpoint`'s."""
    global _watching
    r = _Run(tell)
    with _guard_r:
        _runs.add(r)
        start, _watching = not _watching, True
    try:
        if start:  # one thread for all runs; it leaves when it finds none
            threading.Thread(target=_look_after_runs, name="ocompute-heat-watch", daemon=True).start()
        yield
    finally:
        with _guard_r:
            _runs.discard(r)
    if r.said == 2:
        raise _gave_up()


def reset() -> None:
    """Forget every reading and governor (tests)."""
    global _last, _next, _rose, _nvidia_query, _nvidia_after
    _last, _next, _rose, _nvidia_query, _nvidia_after = None, 0.0, float("-inf"), 0, 0.0
    _counts.clear()
    _governors.clear()
