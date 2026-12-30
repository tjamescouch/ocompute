"""Trace, route, compile, execute, witness: the path of one call."""
from __future__ import annotations

import functools
import threading
import time
from dataclasses import replace
from typing import Callable, Sequence

import numpy as np

from .backends.base import Backend, BackendError
from .ir import DType, Graph, IRError, dtype_of, infer_dtype, trace, wire_name
from .jit import Jit
from .router import OffLanError, Policy, Router, RoutingError, parse_via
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


class Runtime:
    def __init__(self, backends: Sequence[Backend] | None = None, hot_after: int = 8):
        self.router = Router({})
        self.jit = Jit(hot_after)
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

    def _stage(self, pl, inputs, p: Policy, parents) -> tuple[list[np.ndarray], Record]:
        notes, g = list(pl.notes), pl.stage.graph
        tries = [pl.target, *([] if p.strict else pl.fallbacks)]
        for i, b in enumerate(tries):
            t0 = time.perf_counter()
            try:
                art, hit = self.jit.compile(g, b)
                raw = b.execute_with(art, inputs, p)
            except (BackendError, IRError) as e:
                notes.append(f"{b.name} failed: {str(e)[:500]}")
                if i + 1 == len(tries):
                    raise BackendError(scrub("; ".join(notes))) from e
                continue
            if doubt := self.jit.suspects.get((g.hash, b.name)):
                notes.append(doubt)
            for x, o in zip(raw.outputs, g.outputs):
                if x.shape != o.shape or x.dtype != o.dtype.storage:
                    raise BackendError(f"{b.name} returned {x.dtype}{x.shape} for {o.dtype}{o.shape}")
            prec = g.precision if raw.precision in ("native", "exact") else raw.precision
            return raw.outputs, Record.new(
                parents=parents, stage=g.hash, target=b.name, label=raw.label or art.label, device=raw.device,
                precision=prec, wall_s=time.perf_counter() - t0, kernel_s=raw.kernel_s, compile_s=0.0 if hit else art.compile_s,
                cached=hit, counters=raw.counters, notes=tuple(notes + raw.notes))
        raise AssertionError("unreachable")

    def run_encoded(self, g: Graph, inputs: list[np.ndarray], policy, parents=()) -> tuple[list[np.ndarray], tuple[Record, ...]]:
        """Arrays in storage form in and out."""
        p = parse_via(policy)
        plan = self.router.route(g, p)
        if len(plan.placements) == 1 and not p.pipeline:
            outs, rec = self._stage(plan.placements[0], inputs, p, parents)
            return outs, (rec,)
        env = {f"in{i}": x for i, x in enumerate(inputs)}
        records: list[Record] = []
        for pl in plan.placements:
            outs, rec = self._stage(pl, [env[w] for w in pl.stage.takes], p, (records[-1].id,) if records else parents)
            env.update(zip(pl.stage.gives, outs))
            records.append(rec)
        final = [np.array(o.data) if (w := wire_name(o)) is None else env[w] for o in g.outputs]
        return final, tuple(records)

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

    def run(self, g: Graph, inputs: list[np.ndarray], policy="auto", single: bool = True, parents=(), before=((), ())) -> Witness:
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
