"""How much memory this machine has left, and when ocompute must stop.

Three checks, all on ocompute's own work and never on another process:

  admit       before a program allocates: refuse what will not fit
  watch       while it runs: look ten times a second at what it has added and at
              what the machine has left, and where that is heading
  checkpoint  between kernels: stop with a clear error once `watch` says so

Sizes are footprints, not resident sizes: on a Mac, GPU buffers count toward the
first and not the second. Needs no admin rights.

OCOMPUTE_MEMORY caps what running programs may add to this process: bytes, or
such as 16G or 25%. It is half of the machine's memory unless told otherwise.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from typing import Callable

from .backends.base import BackendError

CHECK_S = 0.1  # how often a running program's memory is looked at
AHEAD_S = 0.5  # stop now if it would be over the limit this soon
RATE_S = 1.0  # growth is measured over this long
WAIT_S = 60.0  # how long to wait for other programs here to finish and make room
SMALL = 256 << 20  # refusing or stopping less than this would not help the machine
UNKNOWN = 1 << 62


class MemoryShort(BackendError):
    """ocompute refused or stopped its own work to keep the machine from running out of memory."""


def size(text: str, whole: int) -> int:
    """'16G', '512M', '25%' or plain bytes."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)(?:i?b)?\s*|\s*(\d+(?:\.\d+)?)\s*%\s*", text, re.I)
    n = 0 if not m else int(float(m[3]) / 100 * whole) if m[3] else int(float(m[1]) * 1024 ** " kmgt".index(m[2].lower() or " "))
    if n <= 0:
        raise ValueError(f"{text!r} is not an amount of memory; write it like 16G, 512M or 25%")
    return n


def show(n: float) -> str:
    return f"{n / (1 << 30):.1f} GiB" if n >= 1 << 30 else f"{n / (1 << 20):.0f} MiB"


# ---------------------------------------------------------------- readings


def total() -> int:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return UNKNOWN


def limit() -> int:
    """The most that running programs may add to this process."""
    text = os.environ.get("OCOMPUTE_MEMORY")
    return size(text, total()) if text else total() // 2


def reserve() -> int:
    """What is always left to the rest of the machine."""
    return max(1 << 30, total() // 12) if total() < UNKNOWN else 1 << 30


class _VM(ctypes.Structure):  # vm_statistics64, from <mach/vm_statistics.h>
    _fields_ = [*((k, ctypes.c_uint32) for k in ("free", "active", "inactive", "wire")), ("a", ctypes.c_uint64 * 9),
                ("purgeable", ctypes.c_uint32), ("speculative", ctypes.c_uint32), ("b", ctypes.c_uint64 * 4),
                *((k, ctypes.c_uint32) for k in ("compressor", "throttled", "external", "internal")), ("c", ctypes.c_uint64)]


class _Mac:
    def __init__(self):
        self.lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        self.lib.mach_host_self.restype = ctypes.c_uint32
        self.host, self.page = self.lib.mach_host_self(), os.sysconf("SC_PAGE_SIZE")

    def available(self) -> int:
        """Free memory and file cache: what Activity Monitor does not call used."""
        v, n = _VM(), ctypes.c_uint32(ctypes.sizeof(_VM) // 4)
        if self.lib.host_statistics64(ctypes.c_uint32(self.host), 4, ctypes.byref(v), ctypes.byref(n)):
            return UNKNOWN
        return (max(0, v.free - v.speculative) + v.external + v.purgeable) * self.page

    def footprint(self, pid: int) -> int:
        buf = (ctypes.c_uint64 * 12)()  # rusage_info_v0: a uuid, then ten counters, of which this is the eighth
        return 0 if self.lib.proc_pid_rusage(pid, 0, ctypes.byref(buf)) else buf[9]

    def relieve(self) -> None:
        """macOS keeps large freed blocks for reuse, and counts them. Ask for them back."""
        self.lib.malloc_zone_pressure_relief(None, ctypes.c_size_t(0))


class _Linux:
    @staticmethod
    def _kib(path: str, *names: str) -> int | None:
        try:
            with open(path) as f:
                got = [int(line.split()[1]) for line in f if line.split(":")[0] in names]
        except (OSError, ValueError, IndexError):
            return None
        return sum(got) * 1024 if got else None

    def available(self) -> int:
        n = self._kib("/proc/meminfo", "MemAvailable")
        return UNKNOWN if n is None else n

    def footprint(self, pid: int) -> int:
        return self._kib(f"/proc/{pid}/status", "VmRSS", "VmSwap") or 0

    def relieve(self) -> None:
        pass


_os: _Mac | _Linux | None = None


def _system() -> _Mac | _Linux:
    global _os
    if _os is None:
        _os = _Mac() if sys.platform == "darwin" else _Linux()
    return _os


def available() -> int:
    """What the machine could still hand out. OCOMPUTE_MEMORY_FREE stands in for it in tests and drills."""
    if text := os.environ.get("OCOMPUTE_MEMORY_FREE"):
        return size(text, total())
    try:
        return _system().available()
    except Exception:  # a reading must never stop a computation
        return UNKNOWN


def footprint(pid: int | None = None) -> int:
    """What a process holds, GPU buffers and swapped pages included. 0 if it is gone."""
    try:
        return _system().footprint(pid or os.getpid())
    except Exception:
        return 0


# ---------------------------------------------------------------- when to stop


class Trend:
    """What some work has added, and whether it must stop."""

    def __init__(self, most: int, keep: int):
        self.most, self.keep = most, keep
        self.seen: list[tuple[float, int]] = []

    def verdict(self, used: int, left: int, now: float) -> str | None:
        self.seen = [s for s in self.seen if now - s[0] <= RATE_S] + [(now, used)]
        t0, u0 = self.seen[0]
        soon = max(0.0, (used - u0) / (now - t0)) * AHEAD_S if now - t0 >= RATE_S / 2 else 0.0
        if used < SMALL:
            return None
        growing = f" and grows by {show(soon / AHEAD_S)} a second" if soon else ""
        if used + soon > self.most:
            return f"it holds {show(used)}{growing}; its limit is {show(self.most)}"
        if left - soon < self.keep:
            return f"it holds {show(used)}{growing}, and this machine has {show(left)} left, of which {show(self.keep)} is kept for everything else"
        return None


class _Run:
    def __init__(self, tell):
        self.tell, self.why = tell, None


_guard = threading.Condition()
_runs: set[_Run] = set()
_booked: dict[object, int] = {}
_base = 0  # this process's footprint when it last had nothing running
_watching = False
_mine = threading.local()


def _look_after_runs():
    global _watching
    trend = None
    while True:
        time.sleep(CHECK_S)
        with _guard:
            if not _runs:
                _watching = False
                return
            trend = trend or Trend(limit(), reserve())
            why = trend.verdict(footprint() - _base, available(), time.monotonic())
            if why and not all(r.why for r in _runs):  # do not stop work for memory that it has already freed
                _system().relieve()
                why = trend.verdict(footprint() - _base, available(), time.monotonic())
            if why:
                for r in _runs:
                    r.why = r.why or why
            for r in _runs:
                if r.why and r.tell:
                    r.tell(2)  # again each time: heat management may have said "go on" since


@contextmanager
def watch(tell: Callable[[int], None] | None = None):
    """Look after the work in this block. `checkpoint` then ends it when it must.
    Compiled code cannot call that: it gets `tell(2)`, and the block raises."""
    global _watching, _base
    limit()  # a limit that cannot be read is an error here, not in the thread below
    r = _Run(tell)
    stack = _mine.__dict__.setdefault("stack", [])
    with _guard:
        if not _runs:
            _base = footprint()
        _runs.add(r)
        start, _watching = not _watching, True
    stack.append(r)
    try:
        if start:
            threading.Thread(target=_look_after_runs, name="ocompute-memory", daemon=True).start()
        yield
    except MemoryError as e:
        raise MemoryShort(f"out of memory: {e}") from None
    finally:
        stack.pop()
        with _guard:
            _runs.discard(r)
    if tell and r.why:
        raise _stopped(r.why)


def _stopped(why: str) -> MemoryShort:
    return MemoryShort(f"stopped to keep this machine from running out of memory: {why}. Set OCOMPUTE_MEMORY to change the limit")


def checkpoint() -> None:
    """Called between kernels, where nothing is lost by stopping."""
    for r in getattr(_mine, "stack", ()):
        if r.why:
            raise _stopped(r.why)


@contextmanager
def admit(need: int, free: Callable[[], int] | None = None):
    """Hold `need` bytes for the work in this block, or refuse before it allocates
    any. Waits only for other programs of this process to finish. `free` reads
    the memory it will use, when that is not the machine's own."""
    key, end = object(), time.monotonic() + WAIT_S
    with _guard:
        while True:
            others = 0 if free else sum(_booked.values())
            why = None
            if need > SMALL:
                if free:
                    if need > (left := free()):
                        why = f"it needs about {show(need)}, and the device has {show(left)} free"
                elif others + need > limit():
                    why = f"it needs about {show(need)}; the limit is {show(limit())}"
                else:
                    coming = max(0, others - max(0, footprint() - _base))  # promised, not yet taken
                    if need + coming > (room := available() - reserve()):
                        why = f"it needs about {show(need)}, and this machine can spare {show(max(0, room - coming))}"
            if not why:
                break
            if not others or not _guard.wait(max(0.0, end - time.monotonic())):
                raise MemoryShort(f"not started, because it would not fit in memory: {why}")
        if not free:
            _booked[key] = need
    try:
        yield
    finally:
        with _guard:
            _booked.pop(key, None)
            _guard.notify_all()


def let_go(e: BaseException) -> None:
    """Drop the arrays that a kept error would keep alive through its frames."""
    traceback.clear_frames(e.__traceback__)
