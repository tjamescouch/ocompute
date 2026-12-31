"""NVIDIA GPU: CUDA C kernels, compiled at call time by NVRTC through CuPy."""
from __future__ import annotations

import time
from contextlib import contextmanager, suppress

import numpy as np

from .. import memory, swar, thermal
from ..codegen import DIALECTS, Program, lower
from ..ir import Graph
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry
from .cpu import run_program
from .metal import FLUSH, KEEP_BYTES, flush_after

SPARE = 256 << 20  # of the card's memory, left to its driver
BLOCK = 256  # threads that are placed on the card together
TURNS = 1 << 16  # loop counters sent to the card at a time


def _bytes(buffers) -> int:
    return sum(b.size * b.dtype.storage.itemsize for b in buffers)


class CudaBackend(Backend):
    name = "cuda"
    label = "cuda-jit"
    capabilities = frozenset({"cuda", "gpu", "fp64", "exact"})
    latency_s, ops_per_s, bytes_per_s = 4e-4, 2e12, 1e10

    def __init__(self):
        super().__init__()
        self._cp = None

    def _load(self):
        if self._cp is None:
            import cupy

            self.device = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()  # raises if there is no card
            self._cp = cupy
        return self._cp

    def probe(self) -> Telemetry:
        try:
            free = self._room(self._load())
        except Exception as e:  # CuPy raises its own types when the driver is absent
            return Telemetry(False, f"CuPy or an NVIDIA GPU is missing: {type(e).__name__}")
        host = host_telemetry()
        host["mem_free"] = min(host["mem_free"], free)
        return Telemetry(True, "", self.device, **host)

    def refuses(self, g: Graph):
        bad = [d.name for d in g.dtypes if not DIALECTS["cuda"].supports(d)]
        return f"the CUDA emitter has no {', '.join(bad)}" if bad else None

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        t0 = time.perf_counter()
        cp = self._load()
        packed = swar.packable(g)
        p = lower(swar.rewrite(g) if packed else g, "cuda")
        p.long = g.ops > 0.2 * self.ops_per_s  # might run for longer than a glance
        fns = {}
        # As on the CPU: one rounding per operation, except inside a float sum.
        for relaxed in (False, True):
            if ks := [k for k in p.kernels() if k.relaxed == relaxed]:
                try:
                    mod = cp.RawModule(code=p.header + "\n".join(k.source for k in ks), options=("-w", f"--fmad={str(relaxed).lower()}"))
                    fns.update((k.name, mod.get_function(k.name)) for k in ks)
                except Exception as e:
                    raise BackendError(f"cuda: NVRTC refused the kernel: {str(e)[:2000]}") from None
        src = p.header + "\n".join(k.source for k in p.kernels())
        return Artifact(self.name, g.hash, tier, "cuda-swar64-jit" if packed else self.label, (p, fns, packed), src, time.perf_counter() - t0)

    @staticmethod
    def _room(cp) -> int:
        """What the card has free, with what CuPy's pool has kept for reuse."""
        return max(0, cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes() - SPARE)

    @contextmanager
    def _on_card(self, cp):
        """CuPy's errors as this backend's own, so that another target can take over.
        Freed buffers are kept for the next program only up to KEEP_BYTES."""
        pool = cp.get_default_memory_pool()
        try:
            yield
            if pool.free_bytes() > KEEP_BYTES:
                pool.free_all_blocks()
        except (RuntimeError, MemoryError) as e:
            memory.let_go(e)
            with suppress(RuntimeError):  # a card that has failed cannot free either
                pool.free_all_blocks()
            if isinstance(e, cp.cuda.memory.OutOfMemoryError):
                raise memory.MemoryShort(f"cuda: the card ran out of memory: {e}", card=True) from None
            if isinstance(e, (BackendError, MemoryError)):
                raise
            raise BackendError(f"cuda: {str(e)[:2000]}") from None

    def _run(self, cp, p: Program, fns, inputs) -> tuple[list[np.ndarray], int]:
        stream = cp.cuda.get_current_stream()
        ran = queued = first = 0
        turns = None
        flush, mark = (8 if p.long else FLUSH), time.perf_counter()

        def alloc(b, data):
            nonlocal turns, first
            if data is None:
                return cp.empty(b.size, b.dtype.storage)
            if b.input is None and b.init is None:  # a loop's counter: a view, since a copy each turn would wait for the card
                t = int(data[0])
                if turns is None or not 0 <= t - first < TURNS:
                    first = t - t % TURNS
                    turns = cp.array(np.arange(first, first + TURNS, dtype=np.int32), blocking=True)
                return turns[t - first:t - first + 1]
            return cp.array(np.ascontiguousarray(data, b.dtype.storage).reshape(-1), blocking=True)

        def call(k, reads, *outs):
            fns[k.name]((-(-k.size // BLOCK),), (BLOCK,), (*reads, *outs))
            return outs[0]

        def after(k, env):
            nonlocal ran, queued, flush, mark
            ran += 1
            queued += 1
            if queued >= flush:
                stream.synchronize()
                flush, queued = flush_after(queued, time.perf_counter() - mark), 0
                thermal.checkpoint()  # the card is idle here, so a pause is a real one
                mark = time.perf_counter()

        outs = run_program(p, inputs, alloc, call, after)
        return [cp.asnumpy(o).reshape(s) for o, (_, s) in zip(outs, p.outputs)], ran

    def execute(self, art: Artifact, inputs) -> RawResult:
        cp = self._load()
        p, fns, packed = art.payload
        if packed:
            inputs = [swar.pack(a) for a in inputs]
        answers = _bytes(p.buffers[b] for b, _ in p.outputs)
        # Every buffer is taken before the first kernel runs, so nothing grows on the card after that.
        with self.lock, memory.admit(answers), self._on_card(cp), memory.admit(p.bytes, lambda: self._room(cp)):
            t0 = time.perf_counter()
            outs, ran = self._run(cp, p, fns, inputs)
            dt = time.perf_counter() - t0
        return RawResult([swar.unpack(o) for o in outs] if packed else outs, dt, self.device, "native", {"kernels": ran})
