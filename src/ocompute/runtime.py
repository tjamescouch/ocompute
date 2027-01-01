"""Trace, route, compile, execute, witness: the path of one call."""
from __future__ import annotations

import collections
import concurrent.futures as cf
import functools
import itertools
import threading
import time
from dataclasses import replace
from typing import Callable, Sequence

import numpy as np

from . import memory
from .backends.base import Backend, BackendError
from .interp import _ufunc2
from .cluster import Cluster
from .ir import DType, Graph, IRError, ShardSpec, analyze_shards, dtype_of, infer_dtype, trace, wire_name
from .jit import Jit
from .router import OffLanError, Placement, Policy, Router, RoutingError, parse_via, whole
from .thermal import governor
from .witness import Evidence, Record, Witness, _union, scrub, tips


class Array:
    """A value with its carrier, for carriers numpy cannot name."""

    def __init__(self, value, dtype: DType):
        self.dtype = dtype
        self.data = np.ascontiguousarray(dtype.encode(value)).reshape(np.shape(value))

    def __repr__(self):
        return f"array({self.dtype}, shape {self.data.shape})"


def array(value, dtype: "DType | str") -> Array:
    return Array(value, dtype_of(dtype) if isinstance(dtype, str) else dtype)


def _fold_partials(op: str, dtype: DType, partials: list[np.ndarray]) -> np.ndarray:
    if len(partials) == 1:
        return partials[0]
    if dtype.kind == "float" and op in ("add", "mul"):
        with np.errstate(all="ignore"):
            stacked = np.stack(partials, axis=0)
            out = stacked.sum(axis=0, dtype=np.float64) if op == "add" else stacked.prod(axis=0, dtype=np.float64)
            return np.asarray(out).astype(dtype.storage)
    acc = partials[0]
    for p in partials[1:]:
        acc = _ufunc2(op, dtype, acc, p)
    return np.asarray(acc).astype(dtype.storage, copy=False)


def _fold_arg(arg_op: str, val_dtype: DType, parts: list[tuple[int, np.ndarray, np.ndarray]]) -> np.ndarray:
    s0, idx0, val0 = parts[0]
    best_idx = idx0.astype(np.int32) + np.int32(s0)
    best_val = val0
    for sk, idx_k, val_k in parts[1:]:
        cand_idx = idx_k.astype(np.int32) + np.int32(sk)
        with np.errstate(all="ignore"):
            better = (val_k < best_val) if arg_op == "argmin" else (best_val < val_k)
            if val_dtype.kind == "float":
                better = better | (np.isnan(val_k) & ~np.isnan(best_val))
        best_val = np.where(better, val_k, best_val)
        best_idx = np.where(better, cand_idx, best_idx)
    return np.asarray(best_idx, dtype=np.int32)


class Runtime:
    def __init__(self, backends: Sequence[Backend] | None = None, hot_after: int = 8):
        self.router = Router({})
        self.jit = Jit(hot_after)
        self._log: collections.deque[dict] = collections.deque(maxlen=50)  # the latest runs, for the dashboard
        self._runs = itertools.count(1)
        self.cluster = Cluster(self)
        self._specs: collections.OrderedDict[tuple, ShardSpec | None] = collections.OrderedDict()
        self.stages: collections.OrderedDict[str, object] = collections.OrderedDict()  # of recent pipelines, by hash
        for b in default_backends() if backends is None else backends:
            self.register(b)

    def register(self, b: Backend) -> Backend:
        self.router.backends[b.name] = b
        return b

    def close(self):
        self.jit.pool.shutdown(wait=True, cancel_futures=True)
        for b in self.router.backends.values():
            b.close()

    # -- one stage, with fallback

    def _stage(self, pl, inputs, p: Policy, parents, extra_counters: dict | None = None) -> tuple[list[np.ndarray], Record]:
        notes, g = list(pl.notes), pl.stage.graph
        tries = [pl.target, *([] if p.strict else pl.fallbacks)]
        short, last = False, None
        for b in tries:
            t0 = time.perf_counter()
            try:
                if short and b.local:
                    continue  # it would take the same memory
                with memory.watch():
                    art, hit = self.jit.compile(g, b)
                    raw = b.execute_with(art, inputs, p)
            except (BackendError, IRError) as e:
                notes.append(f"{b.name} failed: {str(e)[:500]}")
                last = e
                if isinstance(e, memory.MemoryShort):
                    short = True
                    memory.let_go(e)
                continue
            if doubt := self.jit.suspects.get((g.hash, b.name)):
                notes.append(doubt)
            for x, o in zip(raw.outputs, g.outputs):
                if x.shape != o.shape or x.dtype != o.dtype.storage:
                    raise BackendError(f"{b.name} returned {x.dtype}{x.shape} for {o.dtype}{o.shape}")
            prec = g.precision if raw.precision in ("native", "exact") else raw.precision
            counters = {**raw.counters, **(extra_counters or {})}
            return raw.outputs, Record.new(
                parents=parents, stage=g.hash, target=b.name, label=raw.label or art.label, device=raw.device,
                precision=prec, wall_s=time.perf_counter() - t0, kernel_s=raw.kernel_s, compile_s=0.0 if hit else art.compile_s,
                cached=hit, counters=counters, notes=tuple(notes + raw.notes))
        kind = memory.MemoryShort if short else BackendError
        raise kind(scrub("; ".join(notes)), retryable=getattr(last, "retryable", False)) from last

    def _run_sharded(self, g: Graph, plan, inputs: list[np.ndarray], p: Policy, parents) -> tuple[list[np.ndarray], tuple[Record, ...]]:
        spec = plan.shard_spec
        assert spec is not None
        K = len(plan.shards)
        tasks: list[Callable[[], tuple[list[np.ndarray], Record]]] = []
        for i, sh in enumerate(plan.shards):
            s_ins = [bd.slice_array(inputs, sh.start, sh.stop) for bd in spec.bindings]
            tag = {"shard": f"{i + 1}/{K}[{sh.start}:{sh.stop}]"}
            tasks.append(lambda _pl=sh.placement, _in=s_ins, _t=tag: self._stage(_pl, _in, p, parents, _t))
        if plan.invariant_placement is not None:
            inv_ins = [inputs[idx] for idx in spec.invariant_inputs]
            tasks.append(lambda _pl=plan.invariant_placement, _in=inv_ins: self._stage(_pl, _in, p, parents))

        with cf.ThreadPoolExecutor(len(tasks), thread_name_prefix="ocompute-shard") as pool:
            futs = [pool.submit(fn) for fn in tasks]
            results = [f.result() for f in futs]

        shard_outs = [r[0] for r in results[:K]]
        inv_outs = results[K][0] if plan.invariant_placement is not None else []
        records = tuple(r[1] for r in results)

        slots = [[(sh.start, so[j]) for sh, so in zip(plan.shards, shard_outs)] for j in range(len(shard_outs[0]))]
        return self._assemble(g, spec, slots, inv_outs), records

    @staticmethod
    def _assemble(g: Graph, spec: ShardSpec, slots, inv_outs) -> list[np.ndarray]:
        """The full outputs, from each slot's (offset, partial) pairs in axis order."""
        final: list[np.ndarray] = []
        for op, o in zip(spec.outputs, g.outputs):
            if op.kind == "const":
                val = np.array(op.data)
            elif op.kind == "invariant":
                val = inv_outs[op.inv_slot]
            elif op.kind == "slice":
                val = np.ascontiguousarray(np.concatenate([x for _, x in slots[op.shard_slot]], axis=op.axis))
            elif op.kind == "reduce":
                val = _fold_partials(op.reducer, op.dtype, [x for _, x in slots[op.shard_slot]])
            elif op.kind == "arg":
                assert op.val_dtype is not None
                val = _fold_arg(op.reducer, op.val_dtype,
                                [(at, i, v) for (at, i), (_, v) in zip(slots[op.shard_slot], slots[op.shard_slot + 1])])
            else:
                raise AssertionError(f"unknown shard output mode {op.kind!r}")
            if val.shape != o.shape or val.dtype != o.dtype.storage:
                raise BackendError(f"reassembled shard output has {val.dtype}{val.shape} for {o.dtype}{o.shape}")
            final.append(val)
        return final

    def stepper(self, p: Policy, b: Backend | None = None) -> Callable:
        """Runs one tile after another: on `b` alone, or placed once by the router."""
        placed: dict[str, Placement] = {}

        def step(g: Graph, xs):
            if (pl := placed.get(g.hash)) is None:
                pl = placed[g.hash] = Placement(whole(g), b, []) if b else self.router.place(whole(g), p)
            return self._stage(pl, xs, p, ())
        return step

    def _spec(self, g: Graph, axis: int | None) -> ShardSpec | None:
        key = g.hash, axis
        if key not in self._specs:
            self._specs[key] = analyze_shards(g, axis=axis)
            while len(self._specs) > 64:
                self._specs.popitem(last=False)
        return self._specs[key]

    def _dominant(self, g: Graph, p: Policy, targets: list[Backend]) -> Backend | None:
        """The one target that would do a short job sooner without help. Exact carriers only:
        reals are always tiled, so that their bits do not hang on who is here."""
        if p.targets or p.strict or p.opt("tile") or len(targets) < 2 or not all(d.exact for d in g.dtypes):
            return None
        targets = [b for b in targets if not b.local or b.probe().available]  # a missing GPU is rated fast too
        if not targets:
            return None
        speed = {b.name: 1 / max(b.estimate(g), 1e-12) for b in targets}
        b = max(targets, key=lambda b: speed[b.name])
        # A job of over a second stays in tiles, so that heat can stop it between them.
        if speed[b.name] < 0.8 * sum(speed.values()) or speed[b.name] < 1.0 or self.router.forbids(b, g, p):
            return None
        t = b.probe()
        return b if t.available and not self.router.unhealthy(b, t, g) and governor(b.host, None if b.host == "local" else b.heat).ready() else None

    def _run_cluster(self, g: Graph, inputs: list[np.ndarray], p: Policy, parents) -> tuple[list[np.ndarray], tuple[Record, ...]]:
        targets = self.router.cluster_targets(p)
        spec = self._spec(g, p.opt("axis"))
        width = self.cluster.width(spec, p) if spec else 0
        barred = {b.name: why for b in targets if (why := self.jit.wrong.get((g.hash, b.name)))}
        if barred:
            targets = [b for b in targets if b.name not in barred]
            if p.strict or not targets:
                raise BackendError("; ".join(barred.values()))
            p = replace(p, targets=tuple(b.name for b in targets) if p.targets else (), exclude=(*p.exclude, *barred))
        if spec is None or width == spec.extent:
            if spec is None and p.strict:
                raise IRError("cannot spread this graph over a cluster: no independent axis of length at least 2")
            pl = self.router.place(whole(g), replace(p, cluster=False))
            pl.notes += barred.values()
            pl.notes.insert(0, "no independent axis to spread; ran whole" if spec is None else "too little work to spread; ran whole")
            outs, rec = self._stage(pl, inputs, p, parents)
            return outs, (rec,)
        if (b := self._dominant(g, p, targets)) is not None:
            pl = Placement(whole(g), b, [], [f"{b.name} is rated far faster than the rest together; ran whole"])
            try:
                outs, rec = self._stage(pl, inputs, p, parents)
                return outs, (rec,)
            except BackendError:
                pass  # the others can still do it
        with cf.ThreadPoolExecutor(1) as side:
            inv = None
            if spec.invariant_graph is not None:
                pl = self.router.place(whole(spec.invariant_graph), replace(p, cluster=False))
                inv = side.submit(self._stage, pl, [inputs[i] for i in spec.invariant_inputs], p, parents)
            slots, lanes = self.cluster.run(spec, inputs, p, targets, width)
            inv_outs, inv_recs = ([], ()) if inv is None else ((r := inv.result())[0], (r[1],))
        fate = lambda x: "did no work" if not x.leases else "was lost" if x.state == "gone" else "failed and came back"  # noqa: E731
        missed = list(barred.values()) + [f"{x.target.name} {fate(x)}: {x.why}" for x in lanes if x.why and (x.leases or p.targets or x.strikes)]
        records = []
        for x in lanes:
            for h, t in x.tallies.items():
                counters = {"tiles": t.tiles, "leases": x.leases, **({"rescued": x.copies} if x.copies else {})}
                records.append(Record.new(
                    parents=parents, stage=h, target=x.target.name, label="+".join(t.labels), device="+".join(t.devices), precision="+".join(t.precisions),
                    wall_s=x.busy_s, kernel_s=t.kernel_s, compile_s=t.compile_s, cached=not t.compile_s, counters=counters,
                    notes=(*t.notes, *([] if records else missed))))
        return self._assemble(g, spec, slots, inv_outs), (*records, *inv_recs)

    def run_encoded(self, g: Graph, inputs: list[np.ndarray], policy, parents=()) -> tuple[list[np.ndarray], tuple[Record, ...]]:
        """Arrays in storage form in and out."""
        p = parse_via(policy)
        if p.cluster:
            return self._run_cluster(g, inputs, p, parents)
        plan = self.router.route(g, p)
        self._bar(g, plan)
        if plan.shard_spec is not None:
            return self._run_sharded(g, plan, inputs, p, parents)
        if len(plan.placements) == 1 and not p.pipeline:
            outs, rec = self._stage(plan.placements[0], inputs, p, parents)
            return outs, (rec,)
        env = {f"in{i}": x for i, x in enumerate(inputs)}
        records: list[Record] = []
        for pl in plan.placements:
            self.stages[pl.stage.graph.hash] = pl.stage
            while len(self.stages) > 256:
                self.stages.popitem(last=False)
            outs, rec = self._stage(pl, [env[w] for w in pl.stage.takes], p, (records[-1].id,) if records else parents)
            env.update(zip(pl.stage.gives, outs))
            records.append(rec)
        final = [np.array(o.data) if (w := wire_name(o)) is None else env[w] for o in g.outputs]
        return final, tuple(records)

    def _bar(self, g: Graph, plan) -> None:
        """Take out of `plan` the targets that were proved wrong on this program."""
        for pl in plan.placements:
            tries = [pl.target, *pl.fallbacks]
            left = [b for b in tries if (g.hash, b.name) not in self.jit.wrong]
            if not left:
                raise BackendError("; ".join(self.jit.wrong[g.hash, b.name] for b in tries))
            pl.notes += [self.jit.wrong[g.hash, b.name] for b in tries[:tries.index(left[0])]]
            pl.target, pl.fallbacks = left[0], left[1:]

    def _check_referee(self, p: Policy):
        """Refuse a `verify=` that could never work before anything runs."""
        if not p.verify:
            return
        for name in parse_via(p.verify).targets:
            if name in p.targets:
                raise ValueError(f"{name} cannot verify itself; name another target")
            if (b := self.router.backends.get(name)) is None:
                raise RoutingError(f"verify={name}: no such target; have {', '.join(sorted(self.router.backends))}")
            if b.off_lan:
                raise OffLanError(f"verify={name} sends data off the local network; call .verify('{name}(budget=...)') on the Witness instead")

    def recent(self) -> list[dict]:
        """The latest runs, newest first: timings and where they ran, never values."""
        now, out = time.monotonic(), []
        for e in reversed(list(self._log)):
            e = dict(e)
            t0, recs = e.pop("t0"), e.pop("records")
            stages = []
            for r in recs:
                c = dict(r.counters)
                stages.append({"target": r.target, "device": r.device, "ms": r.wall_s * 1e3, "cached": r.cached, "shard": c.get("shard"), "notes": [n[:300] for n in r.notes],
                               "hops": [c[f"hop{i}"] for i in range(c.get("stages", 0)) if f"hop{i}" in c]})
            out.append({**e, "ago_s": now - t0, "ms": (now - t0) * 1e3 if e["ms"] is None else e["ms"], "stages": stages})
        return out

    def checked(self, w: Witness):
        """Note in the log what a check made after a run found."""
        ids = {r.id for r in w.provenance}
        for e in list(self._log):
            if e["records"] and ids.issuperset(r.id for r in e["records"]):
                e["trust"] = Witness(None, e["records"], w.evidence).trust

    def run(self, g: Graph, inputs: list[np.ndarray], policy="auto", single: bool = True, parents=(), before=((), ())) -> Witness:
        job = {"id": next(self._runs), "state": "running", "t0": time.monotonic(), "ms": None, "trust": None, "error": "", "records": ()}
        self._log.append(job)
        try:
            w = self._run(g, inputs, policy, single, parents, before)
        except BaseException as e:
            job.update(state="failed", ms=(time.monotonic() - job["t0"]) * 1e3, error=scrub(f"{type(e).__name__}: {e}")[:600])
            raise
        mine = {r.id for r in before[0]}
        job.update(state="done", ms=(time.monotonic() - job["t0"]) * 1e3, trust=w.trust, records=tuple(r for r in w.provenance if r.id not in mine))
        return w

    def _run(self, g: Graph, inputs: list[np.ndarray], policy, single: bool, parents, before) -> Witness:
        p = parse_via(policy)
        self._check_referee(p)
        outs, records = self.run_encoded(g, inputs, p, parents)
        vals = [o.dtype.decode(x) for x, o in zip(outs, g.outputs)]
        value = vals[0] if single else tuple(vals)
        own = tuple(Evidence("precision", "NOTE", {"note": n}, (r.id,)) for r in records for n in r.notes if n.startswith("f64 was"))
        w = Witness(value, records, own, (self, g, inputs, outs, records, single, p))
        if p.verify:
            try:
                w = w.verify(p.verify)
            except (ValueError, RoutingError, BackendError) as e:  # the answer still stands, unchecked
                why = Evidence("cross-check", "SKIPPED", {"note": scrub(f"not checked by {p.verify}: {e}")[:600]}, tuple(r.id for r in records))
                w = Witness(w.value, w.provenance, (*w.evidence, why), w.call)
        return Witness(w.value, _union(before[0], w.provenance), _union(before[1], w.evidence), w.call)


def default_backends() -> list[Backend]:
    from .backends.browser import BrowserRing
    from .backends.cpu import CpuBackend
    from .backends.cuda import CudaBackend
    from .backends.fpga import FpgaBackend
    from .backends.metal import MetalBackend
    from .backends.oracle import OracleBackend
    from .sel import SelBackend

    return [CpuBackend(), OracleBackend(), MetalBackend(), CudaBackend(), FpgaBackend("sim"), FpgaBackend("serial"), BrowserRing(),
            SelBackend("cpu"), SelBackend("metal-df64"), SelBackend("cuda-f64"), SelBackend("cuda-df64")]


_default: Runtime | None = None
_guard = threading.Lock()


def runtime() -> Runtime:
    """The process-wide runtime, made on first use."""
    global _default
    with _guard:
        if _default is None:
            _default = Runtime()
        return _default


def omnijit(fn: Callable | None = None, *, via: "str | Policy" = "auto", rt: Runtime | None = None):
    """Trace `fn`, compile it if it is new, and return a Witness from each call.

    Arguments are numpy arrays, numbers, `oc.array(...)`, or Witnesses, whose
    provenance is carried along. `f.on("metal")` is the same function placed
    elsewhere; the function itself never says where it runs.
    """
    if fn is None:
        return functools.partial(omnijit, via=via, rt=rt)
    policy = parse_via(via)

    def prepare(args):
        prov, evid, after, xs = (), (), (), []
        for a in args:
            if isinstance(a, Witness):
                prov, evid = _union(prov, a.provenance), _union(evid, a.evidence)
                after += tips(a.provenance)
                a = a.value
            if not isinstance(a, Array):
                a = np.asarray(a)
                a = Array(a, infer_dtype(a))
            xs.append(a)
        sig = tuple((x.dtype, x.data.shape) for x in xs)
        # Traced on every call, in well under a millisecond: `fn` may read a
        # variable that has changed. Kernels are cached by the graph's hash,
        # which covers every constant, so an old one cannot answer for a new one.
        return trace(fn, sig), [x.data for x in xs], tuple(dict.fromkeys(after)), (prov, evid)

    @functools.wraps(fn)
    def call(*args) -> Witness:
        (g, single), xs, after, before = prepare(args)
        return (rt or runtime()).run(g, xs, policy, single, after, before)

    call.on = lambda v: omnijit(fn, via=v, rt=rt)
    call.graph = lambda *args: prepare(args)[0][0]
    call.policy = policy
    return call


__all__ = ["Array", "array", "Runtime", "runtime", "omnijit", "default_backends", "replace"]
