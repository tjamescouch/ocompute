"""Artifact cache and tier-up.

An artifact is keyed by (ir hash, target, shapes, precision). Tier 2 is built
in the background, compared with Tier 1 bit for bit on test vectors, and only
then takes its place.
"""
from __future__ import annotations

import collections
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
    def __init__(self, hot_after: int = 8, max_entries: int = 256):
        self.hot_after, self.max_entries = hot_after, max_entries
        self.entries: collections.OrderedDict[Key, _Entry] = collections.OrderedDict()  # least recently used first
        # What was learned about a program on a target outlives its artifact.
        self.wrong: dict[tuple[str, str], str] = {}
        self.suspects: dict[tuple[str, str], str] = {}
        self.no_tier2: set[tuple[str, str]] = set()
        self.guard = threading.Lock()
        self.pool = cf.ThreadPoolExecutor(1, thread_name_prefix="ocompute-tier2")
        self.pending: list[cf.Future] = []
        self.log: list[str] = []
        self.hits = self.misses = 0

    def _entry(self, key: Key) -> _Entry:
        with self.guard:
            e = self.entries.setdefault(key, _Entry(barred=key[:2] in self.no_tier2))
            self.entries.move_to_end(key)
            while len(self.entries) > max(1, self.max_entries):
                self.entries.popitem(last=False)  # a caller still using it holds its own reference
            return e

    def compile(self, g: Graph, b: Backend) -> tuple[Artifact, bool]:
        """The artifact, and whether it came from the cache."""
        if why := self.wrong.get((g.hash, b.name)):
            raise BackendError(why)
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
                self.pending = [f for f in self.pending if not f.done()]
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

    def quarantine(self, stage: str, target: str, by: str, blame: bool, program: str = "") -> str:
        """Act on a wrong answer. Tier 2 goes back to Tier 1. Otherwise, if
        `blame`, the target may not run this stage again, nor any other part of
        `program`; if it is unclear who was wrong, every later answer says so."""
        key, short = (stage, target), stage[:12]
        with self.guard:
            found = [e for k, e in self.entries.items() if k[:2] == key]
        for e in found:
            with e.lock:
                if blame and e.art is not None and e.art.tier == 2:
                    e.art, e.tier1, e.barred = e.tier1, None, True
                    self.no_tier2.add(key)
                    self.log.append(msg := f"tier 2 of {short} on {target} quarantined")
                    return msg
        if blame:
            msg = self.wrong[key] = f"{target} disagreed with {by} on program {short}, so it is quarantined there"
            if program:
                self.wrong[program, target] = msg
            with self.guard:
                for k in [k for k in self.entries if k[:2] == key]:
                    del self.entries[k]
        else:
            msg = self.suspects[key] = f"an earlier check of program {short} on {target} disagreed with {by}; which was wrong is not known"
        self.log.append(msg)
        return msg

    def wait(self) -> None:
        """Block until background work is done (tests and shutdown)."""
        while self.pending:
            self.pending.pop().result()
