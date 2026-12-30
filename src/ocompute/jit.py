"""Artifact cache and tier-up.

An artifact is keyed by (ir hash, target, shapes, precision). Tier 2 is built
in the background, compared with Tier 1 bit for bit on test vectors, and only
then takes its place.
"""
from __future__ import annotations

import concurrent.futures as cf
import threading
from dataclasses import dataclass, field

import numpy as np

from .backends.base import Artifact, Backend, BackendError
from .ir import Graph, IRError

Key = tuple[str, str, str, str]


def key_of(g: Graph, b: Backend) -> Key:
    return g.hash, b.name, g.shape_signature, g.precision


def vectors(g: Graph, seed: int = 0) -> list[np.ndarray]:
    """Random inputs over the whole range of each exact carrier; [-2, 2] for reals."""
    rng = np.random.default_rng(seed)
    out = []
    for d, s in g.inputs:
        if d.kind == "float":
            out.append(rng.uniform(-2, 2, s).astype(d.storage))
        elif d.kind == "bool":
            out.append(rng.integers(0, 2, s).astype(np.uint8))
        elif d.kind == "gf":
            out.append(rng.integers(0, d.param, s).astype(np.uint32))
        elif d.kind == "fixed":
            out.append(rng.integers(-(1 << (d.bits - 1)), 1 << (d.bits - 1), s).astype(np.int32))
        else:
            info = np.iinfo(d.storage)
            out.append(np.asarray(rng.integers(info.min, info.max, s, dtype=d.storage, endpoint=True)))
    return out


@dataclass
class _Entry:
    art: Artifact | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    calls: int = 0
    tier1: Artifact | None = None
    asked: bool = False
    barred: bool = False  # quarantined: no more promotion


class Jit:
    def __init__(self, hot_after: int = 8):
        self.hot_after = hot_after
        self.entries: dict[Key, _Entry] = {}
        self.guard = threading.Lock()
        self.pool = cf.ThreadPoolExecutor(1, thread_name_prefix="ocompute-tier2")
        self.pending: list[cf.Future] = []
        self.log: list[str] = []
        self.hits = self.misses = 0

    def _entry(self, key: Key) -> _Entry:
        with self.guard:
            return self.entries.setdefault(key, _Entry())

    def compile(self, g: Graph, b: Backend) -> tuple[Artifact, bool]:
        """The artifact, and whether it came from the cache."""
        e = self._entry(key_of(g, b))
        with e.lock:  # one compile per key, however many callers
            if hit := e.art is not None:
                self.hits += 1
            else:
                self.misses += 1
                e.art = b.compile(g)
            e.calls += 1
            if e.calls >= self.hot_after and not e.asked and not e.barred and "fpga" in b.capabilities:
                e.asked = True
                self.pending.append(self.pool.submit(self._promote, g, b, e))
            return e.art, hit

    def _promote(self, g: Graph, b: Backend, e: _Entry, rounds: int = 4) -> bool:
        try:
            t2 = b.compile(g, tier=2)
            for seed in range(rounds):
                x = vectors(g, seed)
                for p, q in zip(b.execute(e.art, x).outputs, b.execute(t2, x).outputs):
                    if not np.array_equal(p, q):
                        self.log.append(f"tier 2 of {g.hash[:12]} differs from tier 1 on vector set {seed}; not promoted")
                        return False
        except (BackendError, IRError, OSError) as err:
            self.log.append(f"tier 2 of {g.hash[:12]} was not built: {err}")
            return False
        with e.lock:
            if e.barred:
                return False
            e.tier1, e.art = e.art, t2
        self.log.append(f"tier 2 of {g.hash[:12]} matched tier 1 on {rounds} vector sets; promoted")
        return True

    def quarantine(self, g: Graph, b: Backend) -> str | None:
        """Drop an artifact that gave a wrong answer: back to Tier 1, or recompile."""
        e = self._entry(key_of(g, b))
        with e.lock:
            if e.art is None:
                return None
            was, e.art, e.tier1, e.barred = e.art.tier, e.tier1, None, True
        self.log.append(msg := f"tier {was} of {g.hash[:12]} on {b.name} quarantined")
        return msg

    def wait(self) -> None:
        """Block until background work is done (tests and shutdown)."""
        while self.pending:
            self.pending.pop().result()
