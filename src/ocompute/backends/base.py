"""The contract every execution target meets: probe, compile, execute."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .. import thermal
from ..ir import Graph

PROTOCOL = 2  # what a worker and its caller must agree on


class BackendError(RuntimeError):
    """A stage failed on this target. `retryable` says another try may work."""

    def __init__(self, msg: str, retryable: bool = False):
        super().__init__(msg)
        self.retryable = retryable


@dataclass
class Telemetry:
    available: bool
    reason: str = ""
    device: str = ""
    load: float = 0.0  # run queue / cores
    mem_free: int = 1 << 62
    disk_free: int = 1 << 62
    throttled: bool = False
    heat: int | None = None  # 0 calm, 1 warm, 2 or more hot, None: nothing reports it
    heat_source: str = ""


@dataclass
class Artifact:
    target: str
    ir_hash: str
    tier: int
    label: str  # the backend tier written into provenance, e.g. "metal-jit"
    payload: object
    source: str = ""
    compile_s: float = 0.0


@dataclass
class RawResult:
    outputs: list[np.ndarray]
    kernel_s: float
    device: str
    precision: str
    counters: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    label: str = ""  # overrides the artifact's label when only the run knows it


class Backend:
    name = "?"
    label = "?"
    capabilities: frozenset = frozenset()
    off_lan = False  # data leaves the local network
    local = True  # shares this host's thermals and memory
    auto = True  # `via auto` may choose it
    host = "local"  # the machine whose heat this target shares
    # Rough figures for automatic placement, in seconds, scalar ops/s, bytes/s.
    latency_s, ops_per_s, bytes_per_s = 0.0, 1e9, 1e10

    def __init__(self):
        self.lock = threading.RLock()

    def probe(self) -> Telemetry:
        raise NotImplementedError

    def refuses(self, g: Graph) -> str | None:
        """Why this target cannot run `g` at full precision, or None."""
        return None

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        raise NotImplementedError

    def execute(self, art: Artifact, inputs: list[np.ndarray]) -> RawResult:
        raise NotImplementedError

    def execute_with(self, art: Artifact, inputs: list[np.ndarray], policy) -> RawResult:
        """`execute`, for targets that read options or a budget from `via`."""
        return self.execute(art, inputs)

    def heat(self) -> tuple[int | None, str]:
        """The last known heat of `host`, without waiting for a new reading."""
        return thermal.peek()

    def estimate(self, g: Graph) -> float:
        c = g.cost()
        return self.latency_s + c["ops"] / self.ops_per_s + c["transfer_bytes"] / self.bytes_per_s

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- this host


def math_library() -> str:
    """Names the library behind `exp` and the like, or "" if unknown. On macOS it comes with the system."""
    if sys.platform == "darwin":
        v = platform.mac_ver()[0]
        return v and f"macOS {v}"
    return " ".join(platform.libc_ver()).strip()

_cache: tuple[float, dict] | None = None


def _run(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def host_telemetry(ttl: float = 2.0) -> dict:
    """Load, free memory, free disk and heat of this machine."""
    global _cache
    if not (_cache and time.monotonic() - _cache[0] < ttl):
        _cache = (time.monotonic(), _measure())
    heat, source = thermal.level()  # has a shorter life of its own
    return {**_cache[1], "throttled": (heat or 0) >= 2, "heat": heat, "heat_source": source}


def _measure() -> dict:
    mem = 1 << 62
    if sys.platform == "darwin":
        out = _run("vm_stat")
        page = int(m[1]) if (m := re.search(r"page size of (\d+)", out)) else 16384
        pages = sum(int(x) for x in re.findall(r"Pages (?:free|inactive|speculative|purgeable):\s+(\d+)", out))
        mem = pages * page or mem
    elif os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            if m := re.search(r"MemAvailable:\s+(\d+)", f.read()):
                mem = int(m[1]) * 1024
    load = os.getloadavg()[0] / (os.cpu_count() or 1) if hasattr(os, "getloadavg") else 0.0
    return {"load": load, "mem_free": mem, "disk_free": shutil.disk_usage(os.getcwd()).free}
