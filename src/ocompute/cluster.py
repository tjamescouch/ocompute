"""One program over many machines that come, go and differ in speed.

The shard axis is cut into tiles. The program alone decides where the cuts
fall, never the cluster, so a float sum adds the same partial sums in the same
order however the work was shared out. Machines pull leases, which are runs of
neighbouring tiles, sized to the speed each has shown. Where it cannot change
the answer, 8 or 64 tiles run as one block, to fill a wide device; so a machine
compiles at most four kernel shapes, those three and the shorter last tile. A lease lost
with its machine is queued again; one that is late is also given to an idle
machine, and the first answer wins.
"""
from __future__ import annotations

import collections
import hashlib
import math
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

import numpy as np

from .backends.base import Backend, BackendError
from .interp import _ufunc2
from .ir import Graph, IRError, ShardSpec
from .router import TooHotError
from .thermal import Governor, governor

MAX_TILES = 256
MAX_SUMS = 64  # tiles of a float reduction, which cannot run as blocks
BLOCKS = (1, 8, 64)
MIN_TILE_OPS = 1 << 24  # less work than this is not worth a kernel call of its own
LEASE_S = 0.05  # how long a lease should take, unless the link is slow
MAX_LEASE_BYTES = 256 << 20
LATE_S = 0.1  # no lease is late before this
TRY_S = 0.4  # the longest a first try of a bigger block may be expected to take
HOPELESS = 10  # a target rated this many times slower at one tile than another at everything is only a last resort
STRIKES = 2  # failures in a row before a machine is let go


def tile_width(spec: ShardSpec) -> int:
    """Elements per tile: a function of the program only."""
    one = spec.graph_for(1).ops
    per = max(1, spec.graph_for(2).ops - one)
    return min(spec.extent, max(math.ceil(spec.extent / (MAX_TILES if joinable(spec) else MAX_SUMS)), math.ceil(MIN_TILE_OPS / per)))


def joinable(spec: ShardSpec) -> bool:
    """May neighbouring tiles run as one without changing a bit? Not if floats are added up along the axis."""
    return all(o.dtype.exact for o in spec.outputs if o.kind == "reduce")


def blocks(tiles: int, join: bool) -> list[int]:
    """A run of whole tiles as the fewest blocks."""
    out = []
    for n in reversed(BLOCKS if join else (1,)):
        out += [n] * (tiles // n)
        tiles %= n
    return out


def digest(a: np.ndarray) -> str:
    h = hashlib.sha256(f"{a.dtype.name}{list(a.shape)}".encode())
    h.update(np.ascontiguousarray(a).reshape(-1).view(np.uint8))
    return h.hexdigest()


# ---------------------------------------------------------------- running tiles


@dataclass
class Tally:
    """What ran one kernel shape during a lease or a job, added up."""

    labels: list = field(default_factory=list)
    devices: list = field(default_factory=list)
    precisions: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    kernel_s: float = 0.0
    compile_s: float = 0.0
    tiles: int = 0

    def add(self, o: "Tally") -> None:
        for k in ("labels", "devices", "precisions", "notes"):
            mine = getattr(self, k)
            mine += [x for x in getattr(o, k) if x not in mine]
        self.kernel_s += o.kernel_s
        self.compile_s += o.compile_s
        self.tiles += o.tiles

    @staticmethod
    def of(rec, tiles: int) -> "Tally":
        return Tally([rec.label], [rec.device], [rec.precision], list(rec.notes), rec.kernel_s, rec.compile_s, tiles)


Parts = list  # per output slot of the tile graph: [(offset, array), ...]


def cut(a: np.ndarray, axis: int | None, start: int, stop: int) -> np.ndarray:
    return a if axis is None else np.ascontiguousarray(a[(slice(None),) * axis + (slice(start, stop),)])


def run_tiles(graph_for: Callable[[int], Graph], axes: Sequence[int | None], arrays: Sequence[np.ndarray], widths: Sequence[int],
              folds: dict[int, str], step: Callable, tile: int) -> tuple[Parts, dict[str, Tally]]:
    """Run neighbouring blocks of `arrays`, each some tiles wide. `folds` names the slots whose partial
    results may be combined here; only exact carriers, where order cannot show."""
    parts: Parts = []
    tallies: dict[str, Tally] = {}
    at = 0
    for w in widths:
        g = graph_for(w)
        outs, rec = step(g, [cut(a, ax, at, at + w) for a, ax in zip(arrays, axes)])
        tallies.setdefault(g.hash, Tally()).add(Tally.of(rec, math.ceil(w / tile)))
        parts = parts or [[] for _ in outs]
        for slot, o in enumerate(outs):
            if slot in folds and parts[slot]:
                d = g.outputs[slot].dtype
                parts[slot][0] = (0, np.asarray(_ufunc2(folds[slot], d, parts[slot][0][1], o)).astype(d.storage, copy=False))
            else:
                parts[slot].append((at, o))
        at += w
    return parts, tallies


# ---------------------------------------------------------------- who does what


@dataclass
class Lease:
    first: int  # tiles, not elements
    last: int
    lane: "Lane"
    copy: bool = False
    since: float = field(default_factory=time.monotonic)


@dataclass(eq=False)
class Lane:
    """One target's share of one job."""

    target: Backend
    rates: dict[int, float] = field(default_factory=dict)  # tiles a second, by block size
    state: str = "joining"  # joining | ready | reserve | gone
    why: str = ""
    strikes: int = 0
    leases: int = 0
    copies: int = 0
    busy_s: float = 0.0
    tallies: dict = field(default_factory=dict)
    heat: Governor | None = None

    @property
    def hot(self) -> bool:
        return self.heat is not None and self.heat.hot

    @property
    def rate(self) -> float | None:
        return max(self.rates.values(), default=None)


class Board:
    """The job's shared state. Every method takes the lock."""

    def __init__(self, tiles: int, lanes: list[Lane], max_lease: int, strict: bool, blocky: bool = True, heat_wait: float = 600.0):
        self.cond = threading.Condition()
        self.ready: collections.deque[tuple[int, int]] = collections.deque([(0, tiles)])
        self.out: list[Lease] = []
        self.tiles = tiles
        self.left, self.lanes, self.max_lease, self.strict, self.blocky = tiles, lanes, max_lease, strict, blocky
        self.results: list[tuple[int, Parts]] = []
        self.error: str | None = None
        self.stopped = False
        self.heat_wait, self.hot_since, self.too_hot = heat_wait, None, False

    @property
    def over(self) -> bool:
        return self.stopped or self.error is not None or self.left == 0

    def join(self, lane: Lane, state: str, why: str = "") -> None:
        with self.cond:
            lane.state, lane.why = state, why
            self._check(lane)
            self.cond.notify_all()

    def _check(self, lane: Lane) -> None:
        if lane.state != "gone" or self.over:
            return
        if self.strict:
            self.error = f"{lane.target.name}: {lane.why}"
        elif all(x.state == "gone" for x in self.lanes):
            self.error = "every target was lost:\n  " + "\n  ".join(f"{x.target.name}: {x.why}" for x in self.lanes)

    def _size(self, lane: Lane) -> int:
        if lane.rate is None:
            return 1  # the first tile compiles the kernel and measures the target
        waiting = sum(b - a for a, b in self.ready)
        # Those still joining count: the first to start must not take their share.
        others = sum(x.rate or lane.rate for x in self.lanes if x.state in ("joining", "ready") and not x.hot and x is not lane)
        # Half of its fair share of what is left, so that leases shrink towards the end.
        most = min(math.ceil(waiting / 2 * lane.rate / (lane.rate + others)), self.max_lease)
        if self.blocky:
            up = 8 * max(lane.rates, key=lane.rates.get)
            if up in BLOCKS and up not in lane.rates and up <= most and up / lane.rate < TRY_S:
                return up
        n = max(1, min(int(lane.rate * max(LEASE_S, 10 * lane.target.latency_s)), most))
        block = next(k for k in reversed(BLOCKS if self.blocky else (1,)) if k <= n)
        return n // block * block

    def _late(self, lane: Lane, now: float) -> Lease | None:
        """The most overdue lease that this idle target could still beat."""
        if lane.rate is None:
            return None
        found = None
        for x in self.out:
            n, age = x.last - x.first, now - x.since
            if x.lane is lane or sum(y.first == x.first for y in self.out) > 1:
                continue
            limit = max(LATE_S, 2 * n / lane.rate, 2 * n / x.lane.rate if x.lane.rate else 0.0)
            if age > limit and (found is None or age > now - found.since):
                found = x
        return found

    def take(self, lane: Lane) -> Lease | None:
        with self.cond:
            while not self.over and lane.state != "gone":
                fit = lane.heat is None or lane.heat.ready()
                may = fit and (lane.state == "ready" or not any(x.state in ("joining", "ready") and not x.hot for x in self.lanes))
                if may and self.ready:
                    n = self._size(lane)  # looks at the queue, so before taking from it
                    a, b = self.ready.popleft()
                    m = min(b, a + n)
                    if m < b:
                        self.ready.appendleft((m, b))
                    self.out.append(got := Lease(a, m, lane))
                    return got
                if may and (x := self._late(lane, time.monotonic())):
                    self.out.append(got := Lease(x.first, x.last, lane, copy=True))
                    return got
                self.cond.wait(0.02 if self.out else 0.25)
            return None

    def finish(self, lease: Lease, parts: Parts, tallies: dict[str, Tally], took: float) -> None:
        with self.cond:
            lane, n = lease.lane, lease.last - lease.first
            lane.strikes = 0
            if lane.heat:
                lane.heat.ready(took)  # a warm machine now rests for as long
            seen = n / max(took - sum(t.compile_s for t in tallies.values()), 1e-6)
            block = blocks(n, self.blocky)[0]
            lane.rates[block] = 0.5 * (lane.rates.get(block, seen) + seen)
            if lease in self.out:  # otherwise another copy answered first
                self.out = [x for x in self.out if x.first != lease.first]
                self.left -= n
                self.results.append((lease.first, parts))
                lane.leases += 1
                lane.copies += lease.copy
                lane.busy_s += took
                for k, t in tallies.items():
                    lane.tallies.setdefault(k, Tally()).add(t)
            self.cond.notify_all()

    def fail(self, lease: Lease, why: str, retryable: bool) -> None:
        with self.cond:
            lane = lease.lane
            if lease in self.out:
                self.out.remove(lease)
                if not any(x.first == lease.first for x in self.out):
                    self.ready.appendleft((lease.first, lease.last))
            lane.strikes += not (retryable and lane.heat and lane.heat.too_hot())  # stopping to cool is no fault
            lane.why = why
            if self.strict or not retryable or lane.strikes >= STRIKES:
                lane.state = "gone"
            self._check(lane)
            self.cond.notify_all()

    def wait(self, threads: Sequence[threading.Thread] = ()) -> None:
        with self.cond:
            while not self.over:
                self.cond.wait(min(0.5, max(0.01, self.heat_wait)))
                self._watch_heat()
                if threads and not self.over and not any(t.is_alive() for t in threads):
                    self.error = "every lane stopped without saying why"  # a fault here, not in a target

    def _watch_heat(self) -> None:
        """Give up once every target left has been too hot for `heat_wait` seconds."""
        here = [x for x in self.lanes if x.state != "gone"]
        if self.over or self.out or not here or not all(x.hot for x in here):
            self.hot_since = None
            return
        now = time.monotonic()
        self.hot_since = self.hot_since or now
        if now - self.hot_since >= self.heat_wait:
            self.too_hot = True
            self.error = f"every target left stayed too hot for {self.heat_wait:g} s: {', '.join(x.target.name for x in here)}"

    def stop(self) -> None:
        with self.cond:
            self.stopped = True
            self.cond.notify_all()


class Cluster:
    """Runs jobs, and remembers how fast each target was at each program."""

    def __init__(self, runtime):
        self.rt = runtime
        self.rates: collections.OrderedDict[tuple[str, str], dict[int, float]] = collections.OrderedDict()
        self.live_board: Board | None = None
        self.last_live: dict | None = None

    def snapshot(self) -> dict | None:
        """What the running cluster job is doing, or the last finished one. No values."""
        board = self.live_board
        if board is None:
            return self.last_live
        with board.cond:
            return _board_snapshot(board, live=True)

    @staticmethod
    def width(spec: ShardSpec, policy) -> int:
        return min(spec.extent, policy.opt("tile") or tile_width(spec))

    def _lane(self, board: Board, lane: Lane, spec: ShardSpec, policy, width: int, run: Callable) -> None:
        b, router = lane.target, self.rt.router
        g = spec.graph_for(width)
        try:
            if why := router.forbids(b, g, policy):
                return board.join(lane, "gone", why)
            t = b.probe()
            if not t.available:
                return board.join(lane, "gone", t.reason)
            busy = router.unhealthy(b, replace(t, throttled=False), g)  # heat has a stricter rule, in `take`
            if not busy and not policy.targets and not lane.rates and self._hopeless(board, lane, spec, g):
                busy = "rated too slow to help"
            board.join(lane, "reserve" if busy else "ready", busy or "")
        except Exception as e:  # a lane must always report, or the job would wait for it
            return board.join(lane, "gone", f"{type(e).__name__}: {e}"[:500])
        while lease := board.take(lane):
            t0 = time.perf_counter()
            try:
                parts, tallies = run(b, lease.first, lease.last)
            except Exception as e:
                board.fail(lease, f"{type(e).__name__}: {e}"[:500], bool(getattr(e, "retryable", False)))
            else:
                board.finish(lease, parts, tallies, time.perf_counter() - t0)

    @staticmethod
    def _hopeless(board: Board, lane: Lane, spec: ShardSpec, tile: Graph) -> bool:
        """Even a first try can cost much: compiling a tile for an FPGA may take longer than the whole job elsewhere."""
        others = [x.target.estimate(spec.graph) for x in board.lanes if x is not lane and x.state != "gone"]
        return bool(others) and lane.target.estimate(tile) > HOPELESS * min(others)

    def run(self, spec: ShardSpec, inputs: list[np.ndarray], policy, targets: list[Backend], width: int) -> tuple[Parts, list[Lane]]:
        """Per-slot partial results in axis order, and what each target did."""
        N = spec.extent
        tiles = math.ceil(N / width)
        graph, tail = spec.graph_for(width), N - (tiles - 1) * width
        join = joinable(spec)
        axes = [bd.axis for bd in spec.bindings]
        arrays = [inputs[bd.index] if bd.kind == "input" else bd.data for bd in spec.bindings]
        folds = {o.shard_slot: o.reducer for o in spec.outputs if o.kind == "reduce" and o.dtype.exact}
        moved = sum(a.nbytes for a, ax in zip(arrays, axes) if ax is not None) + sum(o.size * o.dtype.storage.itemsize for o in graph.outputs) * tiles
        lanes = [Lane(b, dict(self.rates.get((b.name, graph.hash), {})), heat=governor(b.host, None if b.host == "local" else b.heat)) for b in targets]
        board = Board(tiles, lanes, max(1, int(MAX_LEASE_BYTES / max(1, moved / tiles))), policy.strict, join, float(policy.opt("heat_wait", 600.0)))
        self.live_board = board
        memo: dict[int, str] = {}
        guard = threading.Lock()

        def name(i: int) -> str:
            with guard:  # hashed once a job, and only if a remote target needs it
                if i not in memo:
                    memo[i] = digest(arrays[i])
                return memo[i]

        def run(b: Backend, first: int, last: int):
            start, stop = first * width, min(N, last * width)
            short = last == tiles and tail < width
            widths = [n * width for n in blocks(last - first - short, join)] + [tail] * short
            if hasattr(b, "run_lease"):
                notes = []
                for w in dict.fromkeys(widths):
                    h = spec.graph_for(w).hash
                    if why := self.rt.jit.wrong.get((h, b.name)):
                        raise BackendError(why)
                    if doubt := self.rt.jit.suspects.get((h, b.name)):
                        notes.append(doubt)
                parts, tallies = b.run_lease({w: spec.graph_for(w) for w in widths}, axes, arrays, start, stop, widths, folds, name, width, lambda: board.over)
                for t in tallies.values():
                    t.add(Tally(notes=notes))
            else:
                step = self.rt.stepper(policy, b)
                here = [cut(a, ax, start, stop) for a, ax in zip(arrays, axes)] if len(widths) == 1 else [
                    a if ax is None else a[(slice(None),) * ax + (slice(start, stop),)] for a, ax in zip(arrays, axes)]
                parts, tallies = run_tiles(spec.graph_for, axes, here, widths, folds, step, width)
            return [[(start + at, x) for at, x in slot] for slot in parts], tallies

        assert 1 <= tail <= width
        # Daemons: a machine that was beaten to its last lease must not hold the answer up.
        threads = [threading.Thread(target=self._lane, args=(board, x, spec, policy, width, run), daemon=True, name=f"ocompute-{x.target.name}") for x in lanes]
        for t in threads:
            t.start()
        try:
            board.wait(threads)
        finally:
            board.stop()
            with board.cond:
                self.last_live = _board_snapshot(board, live=False)
            self.live_board = None
        if board.too_hot:
            raise TooHotError(board.error)
        if board.error:
            raise BackendError(board.error)
        with board.cond:
            for lane in lanes:
                if lane.rates:
                    self.rates[lane.target.name, graph.hash] = dict(lane.rates)
            while len(self.rates) > 1024:
                self.rates.popitem(last=False)
            results = sorted(board.results, key=lambda r: r[0])
        return [[p for _, parts in results for p in parts[slot]] for slot in range(len(graph.outputs))], lanes


def _board_snapshot(board: Board, live: bool) -> dict:
    holding: dict[int, list] = {}
    for lease in board.out:
        holding.setdefault(id(lease.lane), []).append({"first": lease.first, "last": lease.last, "copy": lease.copy})
    lanes = []
    for lane in board.lanes:
        held = holding.get(id(lane), [])
        lanes.append({
            "name": lane.target.name,
            "state": lane.state,
            "why": lane.why,
            "leases": lane.leases,
            "copies": lane.copies,
            "busy_s": round(lane.busy_s, 4),
            "hot": lane.hot,
            "working": bool(held) and live,
            "holding": held,
            "tiles": sum(t.tiles for t in lane.tallies.values()),
        })
    done = board.tiles - board.left
    return {
        "live": live,
        "tiles": board.tiles,
        "left": board.left,
        "done": done,
        "progress": (done / board.tiles) if board.tiles else 0.0,
        "error": board.error or "",
        "lanes": lanes,
    }


__all__ = ["Cluster", "tile_width", "MAX_TILES"]
