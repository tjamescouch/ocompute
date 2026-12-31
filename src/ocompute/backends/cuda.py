"""NVIDIA GPU: CUDA C kernels, compiled at call time by NVRTC through CuPy."""
from __future__ import annotations

import time

import numpy as np

from .. import memory, swar
from ..codegen import DIALECTS, lower
from ..ir import Graph
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry
from .cpu import run_program


class CudaBackend(Backend):
    name = "cuda"
    label = "cuda-jit"
    capabilities = frozenset({"cuda", "gpu", "fp64", "exact"})
    latency_s, ops_per_s, bytes_per_s = 4e-4, 2e12, 1e10

    def _cp(self):
        import cupy

        return cupy

    def probe(self) -> Telemetry:
        try:
            cp = self._cp()
            name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
            free, _ = cp.cuda.runtime.memGetInfo()
        except Exception as e:  # CuPy raises its own types when the driver is absent
            return Telemetry(False, f"CuPy or an NVIDIA GPU is missing: {type(e).__name__}")
        self.device = name
        host = host_telemetry()
        host["mem_free"] = min(host["mem_free"], free)
        return Telemetry(True, "", name, **host)

    def refuses(self, g: Graph):
        bad = [d.name for d in g.dtypes if not DIALECTS["cuda"].supports(d)]
        return f"the CUDA emitter has no {', '.join(bad)}" if bad else None

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        t0 = time.perf_counter()
        packed = swar.packable(g)
        p = lower(swar.rewrite(g) if packed else g, "cuda")
        src = p.header + "\n".join(k.source for k in p.kernels())
        try:
            mod = self._cp().RawModule(code=src)
            fns = {k.name: mod.get_function(k.name) for k in p.kernels()}
        except Exception as e:
            raise BackendError(f"cuda: NVRTC refused the kernel: {str(e)[:2000]}") from None
        return Artifact(self.name, g.hash, tier, "cuda-swar64-jit" if packed else self.label, (p, fns, packed), src, time.perf_counter() - t0)

    @staticmethod
    def _room(cp) -> int:
        """What the device has free, with what CuPy's pool has kept for reuse."""
        return cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()

    def execute(self, art: Artifact, inputs) -> RawResult:
        cp = self._cp()
        p, fns, packed = art.payload
        if packed:
            inputs = [swar.pack(a) for a in inputs]
        t0 = time.perf_counter()

        def alloc(b, data):
            if data is None:
                return cp.empty(b.size, b.dtype.storage)
            return cp.asarray(np.ascontiguousarray(data, b.dtype.storage).reshape(-1))

        def call(k, reads, out):
            fns[k.name]((-(-k.size // 256),), (256,), (*reads, out))
            return out

        free = getattr(getattr(cp, "cuda", None), "runtime", None)
        with self.lock, memory.admit(p.bytes, (lambda: self._room(cp)) if free else None):
            outs = [cp.asnumpy(o).reshape(s) for o, (_, s) in zip(run_program(p, inputs, alloc, call), p.outputs)]
        dt = time.perf_counter() - t0
        return RawResult([swar.unpack(o) for o in outs] if packed else outs, dt, self.device, "native")
