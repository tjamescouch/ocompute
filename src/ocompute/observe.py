"""A thin observer of cluster leases. Scheduling stays in `cluster`; this only watches.

`Cluster.observe`, if set, is called with the job's Board before any lane starts.
The watcher wraps `join`, `take`, `finish` and `fail`, then puts events on a Feed.
Aggregation of those events is pure: `apply` and `snapshot` take a state and
return a new one.

A UI reads snapshots, not this module. `ocompute.observe_http.ObserveServer`
serves them at `GET /state` and `GET /events`. `SCHEMA` names every field.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from .cluster import cut
from .interp import evaluate
from .verify import _Rounding, compare

WINDOW_S = 4.0
KEEP = 400
PALETTE = ("#5eead4", "#60a5fa", "#f472b6", "#fbbf24", "#a78bfa", "#34d399", "#fb7185", "#38bdf8",
           "#c084fc", "#f97316", "#4ade80", "#e879f9")

# Public snapshot: what GET /state returns. A UI may ignore fields it does not draw.
SCHEMA = {
    "job": "int, current job number, 0 before the first job",
    "job_state": "idle | running | done | failed",
    "tiles": "int, tiles in the current job",
    "done": "int, tiles painted on the grid",
    "grid": "list of node names or null, one per tile",
    "nodes": "list of node cards, in join order",
    "order": "list of node names",
    "progress": "done / tiles, or 0",
    "recent": "latest events, at most 120",
    "compiles": "latest compile_start and compile_end events, at most 16",
    "now": "monotonic seconds of this snapshot",
    "colors": "node name to CSS color",
    "node.name": "str",
    "node.backend": "Metal, CPU, PS5, CUDA, remote, browser, …",
    "node.status": "idle | ready | working | lost | gone | reserve",
    "node.why": "str, last reason, empty when none",
    "node.tiles": "int, tiles this node finished",
    "node.leases": "int",
    "node.busy": "int, leases still out",
    "node.jobs_per_s": "tiles finished per second over the last window",
    "node.witness_pass": "int",
    "node.witness_fail": "int",
    "node.witness_rate": "pass / (pass + fail), or null",
    "node.spark": "recent cumulative tile counts",
    "node.color": "CSS color",
    "node.compiling": "bool, a kernel compile is in flight on this node",
    "trust": "job Witness: AGREE, DISAGREE, UNVERIFIED, … or empty",
    "event.kind": "job_submitted, tile_dispatched, compile_start, compile_end, tile_done, witness_verdict, join, lost, fail, job",
}


def backend_kind(target) -> str:
    """A short backend name for a card: Metal, CPU, PS5, CUDA, remote, …"""
    name = getattr(target, "name", str(target)).lower()
    caps = getattr(target, "capabilities", frozenset())
    if "ps5" in name or name.startswith("ps5"):
        return "PS5"
    if "metal" in caps or name == "metal":
        return "Metal"
    if "cuda" in caps or name == "cuda":
        return "CUDA"
    if "fpga" in caps or name.startswith("fpga"):
        return "FPGA"
    if name == "cpu" or name.startswith("local-"):
        return "CPU"
    if "remote" in caps:
        return "remote"
    if "webgpu" in caps or "browser" in name:
        return "browser"
    return getattr(target, "label", None) or name


def color_of(name: str, names: list[str]) -> str:
    try:
        i = names.index(name)
    except ValueError:
        i = abs(hash(name))
    return PALETTE[i % len(PALETTE)]


def event(kind: str, t: float | None = None, **fields) -> dict:
    return {"kind": kind, "t": time.monotonic() if t is None else t, **fields}


# ---------------------------------------------------------------- witness of one lease


def lease_span(width: int, first: int, last: int, extent: int) -> tuple[int, int]:
    return first * width, min(extent, last * width)


def lease_inputs(spec, inputs, start: int, stop: int) -> list[np.ndarray]:
    arrays = [inputs[bd.index] if bd.kind == "input" else bd.data for bd in spec.bindings]
    return [cut(a, bd.axis, start, stop) for a, bd in zip(arrays, spec.bindings)]


def assemble_slots(parts, spec, start: int) -> list[np.ndarray]:
    """Shard-graph outputs of one lease, from the `(offset, array)` pieces Board.finish sees."""
    axis = spec.primary_axis
    out = []
    for slot in parts:
        pieces = sorted(slot, key=lambda p: p[0])
        arrays = [np.asarray(x) for _, x in pieces]
        if len(arrays) == 1:
            out.append(arrays[0])
            continue
        # Neighbouring tiles of a map sit along the shard axis; a folded reduce is one piece.
        try:
            out.append(np.concatenate(arrays, axis=axis if arrays[0].ndim > axis else 0))
        except ValueError:
            acc = arrays[0]
            for a in arrays[1:]:
                acc = acc + a
            out.append(acc)
    return out


def witness_lease(spec, inputs, width: int, first: int, last: int, parts) -> str:
    """`pass` if the numpy oracle agrees with this lease, else `fail`."""
    start, stop = lease_span(width, first, last, spec.extent)
    n = stop - start
    if n < 1:
        return "fail"
    try:
        g = spec.graph_for(n)
        xs = lease_inputs(spec, inputs, start, stop)
        want = evaluate(g, xs)
        got = assemble_slots(parts, spec, start)
        if len(got) != len(want):
            return "fail"
        rounding = _Rounding(g, xs)
        for j, (a, b, o) in enumerate(zip(got, want, g.outputs)):
            if a.shape != b.shape or a.dtype != b.dtype:
                return "fail"
            if compare(a, b, j, o, None, rounding)["wrong"]:
                return "fail"
        return "pass"
    except Exception:
        return "fail"


# ---------------------------------------------------------------- wrap the board


def watch_board(board, spec, inputs, width: int, feed: "Feed", job: int = 0) -> None:
    """Observe one Board. Original methods still run; events are emitted after."""
    orig_join, orig_take, orig_finish, orig_fail = board.join, board.take, board.finish, board.fail
    tiles = board.left

    feed.emit(event("job_submitted", job=job, tiles=tiles, state="running"))

    def join(lane, state, why=""):
        orig_join(lane, state, why)
        kind = "lost" if state == "gone" else "join"
        feed.emit(event(kind, node=lane.target.name, backend=backend_kind(lane.target), status=state, why=why, job=job))

    def take(lane):
        lease = orig_take(lane)
        if lease is not None:
            feed.emit(event("tile_dispatched", node=lane.target.name, backend=backend_kind(lane.target),
                            first=lease.first, last=lease.last, tiles=lease.last - lease.first,
                            copy=lease.copy, job=job))
        return lease

    def finish(lease, parts, tallies, took):
        before = lease.lane.leases
        orig_finish(lease, parts, tallies, took)
        if lease.lane.leases == before:
            return  # another copy answered first
        verdict = witness_lease(spec, inputs, width, lease.first, lease.last, parts)
        n = lease.last - lease.first
        feed.emit(event("tile_done", node=lease.lane.target.name, backend=backend_kind(lease.lane.target),
                        first=lease.first, last=lease.last, tiles=n, took_s=took, witness=verdict, job=job))
        feed.emit(event("witness_verdict", node=lease.lane.target.name, backend=backend_kind(lease.lane.target),
                        first=lease.first, last=lease.last, witness=verdict, job=job))

    def fail(lease, why, retryable):
        was = lease.lane.state
        orig_fail(lease, why, retryable)
        feed.emit(event("fail", node=lease.lane.target.name, backend=backend_kind(lease.lane.target),
                        first=lease.first, last=lease.last, why=why, job=job))
        if lease.lane.state == "gone" and was != "gone":
            feed.emit(event("lost", node=lease.lane.target.name, backend=backend_kind(lease.lane.target),
                            status="gone", why=why, job=job))

    board.join, board.take, board.finish, board.fail = join, take, finish, fail


def watch_jit(jit, feed: "Feed") -> None:
    """Emit compile_start / compile_end around a cache miss. Hits stay silent."""
    from .jit import key_of

    orig = jit.compile

    def compile(g, b):
        if b.name == "oracle":
            return orig(g, b)
        kind = backend_kind(b)
        entry = jit.entries.get(key_of(g, b))
        miss = entry is None or entry.art is None
        if miss:
            feed.emit(event("compile_start", node=b.name, backend=kind, hash=g.hash[:12]))
        try:
            art, hit = orig(g, b)
        except Exception as e:
            if miss:
                feed.emit(event("compile_end", node=b.name, backend=kind, hash=g.hash[:12], ok=False, why=str(e)[:200]))
            raise
        if miss:
            feed.emit(event("compile_end", node=b.name, backend=kind, hash=g.hash[:12], ok=True,
                            cached=hit, compile_s=0.0 if hit else getattr(art, "compile_s", 0.0)))
        return art, hit

    jit.compile = compile


def watch_remote(backend, feed: "Feed") -> None:
    """A remote worker compiles on its own machine. The first lease of a graph is that compile."""
    orig = backend.run_lease
    seen: set[str] = set()

    def run_lease(graphs, *args, **kwargs):
        fresh = [g.hash for g in graphs.values() if g.hash not in seen]
        kind = backend_kind(backend)
        if fresh:
            feed.emit(event("compile_start", node=backend.name, backend=kind, hash=fresh[0][:12], remote=True))
        try:
            out = orig(graphs, *args, **kwargs)
        except Exception as e:
            if fresh:
                feed.emit(event("compile_end", node=backend.name, backend=kind, hash=fresh[0][:12],
                                ok=False, remote=True, why=str(e)[:200]))
            raise
        if fresh:
            seen.update(fresh)
            feed.emit(event("compile_end", node=backend.name, backend=kind, hash=fresh[0][:12], ok=True, remote=True))
        return out

    backend.run_lease = run_lease


def attach(cluster, feed: "Feed") -> Callable:
    """Point `cluster.observe` at this feed. Returns the hook, for tests."""
    job = {"n": 0}
    watch_jit(cluster.rt.jit, feed)
    for b in cluster.rt.router.backends.values():
        if hasattr(b, "run_lease"):
            watch_remote(b, feed)

    def hook(board, spec, inputs, width):
        job["n"] += 1
        watch_board(board, spec, inputs, width, feed, job["n"])

    cluster.observe = hook
    return hook


# ---------------------------------------------------------------- pure aggregation


def empty() -> dict:
    return {"job": 0, "job_state": "idle", "tiles": 0, "done": 0, "grid": [], "nodes": {},
            "order": [], "recent": [], "compiles": [], "t0": None, "trust": ""}


def _node(state: dict, name: str, backend: str = "") -> dict:
    nodes = state["nodes"]
    if name not in nodes:
        nodes[name] = {"name": name, "backend": backend or "?", "status": "idle", "tiles": 0, "leases": 0,
                       "witness_pass": 0, "witness_fail": 0, "busy": 0, "history": [], "why": "", "compiling": False}
        state["order"].append(name)
    elif backend:
        nodes[name]["backend"] = backend
    return nodes[name]


def apply(state: dict, ev: dict) -> dict:
    """One event, a new state. `state` is not mutated."""
    s = {"job": state["job"], "job_state": state["job_state"], "tiles": state["tiles"], "done": state["done"],
         "grid": list(state["grid"]), "nodes": {k: {**v, "history": list(v["history"])} for k, v in state["nodes"].items()},
         "order": list(state["order"]), "recent": list(state["recent"]), "compiles": list(state.get("compiles", [])),
         "t0": state["t0"], "trust": state.get("trust", "")}
    kind, t = ev["kind"], ev["t"]
    if s["t0"] is None:
        s["t0"] = t
    if kind in ("job", "job_submitted"):
        s["job"] = ev.get("job", s["job"] + 1)
        s["job_state"] = "running" if kind == "job_submitted" else ev.get("state", "running")
        if kind == "job" and ev.get("trust"):
            s["trust"] = ev["trust"]
        if s["job_state"] == "running":
            s["tiles"], s["done"] = int(ev.get("tiles") or 0), 0
            s["grid"] = [None] * s["tiles"]
            s["trust"] = ""
            for n in s["nodes"].values():
                n["busy"] = 0
                n["compiling"] = False
                if n["status"] not in ("gone", "lost"):
                    n["status"] = "ready"
        else:
            for n in s["nodes"].values():
                n["busy"] = 0
                n["compiling"] = False
                if n["status"] == "working":
                    n["status"] = "ready"
    elif kind in ("join", "seen"):
        n = _node(s, ev["node"], ev.get("backend", ""))
        n["status"] = ev.get("status") or "ready"
        n["why"] = ev.get("why") or ""
    elif kind == "lost":
        n = _node(s, ev["node"], ev.get("backend", ""))
        n["status"], n["busy"], n["why"] = "lost", 0, ev.get("why") or ""
    elif kind in ("lease", "tile_dispatched"):
        n = _node(s, ev["node"], ev.get("backend", ""))
        n["leases"] += 1
        n["busy"] += 1
        n["status"] = "working"
    elif kind == "compile_start":
        n = _node(s, ev["node"], ev.get("backend", ""))
        n["compiling"] = True
        n["status"] = "working"
    elif kind == "compile_end":
        n = _node(s, ev["node"], ev.get("backend", ""))
        n["compiling"] = False
        if ev.get("ok") is False:
            n["why"] = ev.get("why") or ""
        if n["busy"] == 0 and n["status"] == "working":
            n["status"] = "ready"
    elif kind == "witness_verdict":
        n = _node(s, ev["node"], ev.get("backend", ""))
        if ev.get("witness") == "pass":
            n["witness_pass"] += 1
        elif ev.get("witness") == "fail":
            n["witness_fail"] += 1
    elif kind == "fail":
        n = _node(s, ev["node"], ev.get("backend", ""))
        n["busy"] = max(0, n["busy"] - 1)
        n["why"] = ev.get("why") or ""
        if n["busy"] == 0 and n["status"] == "working":
            n["status"] = "ready"
    elif kind in ("tile", "tile_done"):
        n = _node(s, ev["node"], ev.get("backend", ""))
        tiles = int(ev.get("tiles") or (ev["last"] - ev["first"]))
        n["tiles"] += tiles
        n["busy"] = max(0, n["busy"] - 1)
        n["history"].append((t, n["tiles"]))
        n["history"] = n["history"][-64:]
        if kind == "tile":
            if ev.get("witness") == "pass":
                n["witness_pass"] += 1
            elif ev.get("witness") == "fail":
                n["witness_fail"] += 1
        if n["busy"] == 0 and n["status"] == "working":
            n["status"] = "ready"
        first, last = int(ev["first"]), int(ev["last"])
        if s["grid"] and ev.get("job") == s["job"]:
            for i in range(max(0, first), min(len(s["grid"]), last)):
                if s["grid"][i] is None:
                    s["grid"][i] = ev["node"]
                    s["done"] += 1
    s["recent"] = (s["recent"] + [ev])[-KEEP:]
    if kind in ("compile_start", "compile_end"):
        s["compiles"] = (s["compiles"] + [ev])[-16:]
    return s


def rate(history: list, now: float, window: float = WINDOW_S) -> float:
    """Tiles a second over the last `window` seconds, from `(t, cumulative)` samples."""
    recent = [(t, c) for t, c in history if now - t <= window]
    if len(recent) < 2:
        return 0.0
    dt = recent[-1][0] - recent[0][0]
    return (recent[-1][1] - recent[0][1]) / dt if dt > 0 else 0.0


def pass_rate(ok: int, bad: int) -> float | None:
    n = ok + bad
    return None if n == 0 else ok / n


def snapshot(state: dict, now: float) -> dict:
    """Observation payload: cards, grid, rates. Pure. Fields are `SCHEMA`."""
    names = list(state["order"])
    nodes = []
    for name in names:
        n = state["nodes"][name]
        hist = n["history"]
        spark = [c for _, c in hist[-32:]]
        nodes.append({
            "name": name, "backend": n["backend"], "status": n["status"], "why": n["why"],
            "tiles": n["tiles"], "leases": n["leases"], "busy": n["busy"],
            "jobs_per_s": round(rate(hist, now), 3),
            "witness_pass": n["witness_pass"], "witness_fail": n["witness_fail"],
            "witness_rate": pass_rate(n["witness_pass"], n["witness_fail"]),
            "spark": spark, "color": color_of(name, names), "compiling": bool(n.get("compiling")),
        })
    return {
        "job": state["job"], "job_state": state["job_state"], "tiles": state["tiles"], "done": state["done"],
        "grid": list(state["grid"]), "nodes": nodes, "order": names,
        "progress": 0.0 if not state["tiles"] else state["done"] / state["tiles"],
        "recent": state["recent"][-120:], "compiles": list(state.get("compiles", [])),
        "now": now, "trust": state.get("trust", ""),
        "colors": {name: color_of(name, names) for name in names},
    }


# ---------------------------------------------------------------- feed (side effects)


class Feed:
    """Events in, snapshots out. The HTTP observer and the cluster talk to this; aggregation does not."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = empty()
        self.seq = 0
        self.cv = threading.Condition(self.lock)

    def emit(self, ev: dict) -> dict:
        with self.cv:
            self.state = apply(self.state, ev)
            self.seq += 1
            self.cv.notify_all()
            return self.state

    def snap(self) -> dict:
        with self.lock:
            return snapshot(self.state, time.monotonic())

    def wait(self, seq: int, timeout: float = 1.0) -> int:
        with self.cv:
            if self.seq == seq:
                self.cv.wait(timeout)
            return self.seq
