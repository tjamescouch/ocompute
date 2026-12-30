"""Apple GPU: Metal Shading Language kernels, compiled at call time through MLX."""
from __future__ import annotations

import time

import numpy as np

from .. import swar
from ..codegen import DIALECTS, lower
from ..ir import Graph
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry
from .cpu import run_program

FLUSH = 256  # bound the lazy graph of a long loop without splitting ~200-step stencils
WARM_BYTES = 64 << 20


class MetalBackend(Backend):
    name = "metal"
    label = "metal-jit"
    capabilities = frozenset({"metal", "gpu", "exact"})
    latency_s, ops_per_s, bytes_per_s = 6e-4, 1e12, 2e10

    def __init__(self):
        super().__init__()
        self._mx = None

    def _load(self):
        if self._mx is None:
            import mlx.core as mx

            if not mx.metal.is_available():
                raise ImportError("Metal is not available")
            self._mx = mx
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            self.device = info.get("device_name", "Apple GPU")
        return self._mx

    def probe(self) -> Telemetry:
        try:
            self._load()
        except (ImportError, RuntimeError) as e:
            return Telemetry(False, f"MLX is not usable: {e}")
        return Telemetry(True, "", self.device, **host_telemetry())

    def refuses(self, g: Graph):
        bad = [d.name for d in g.dtypes if not DIALECTS["metal"].supports(d)]
        return f"Metal has no {', '.join(bad)}" if bad else None

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        t0 = time.perf_counter()
        mx = self._load()
        packed = swar.packable(g)
        p = lower(swar.rewrite(g) if packed else g, "metal")
        specs = {}
        with self.lock, mx.stream(mx.gpu):
            warm = []
            zeros: dict[tuple[int, object], object] = {}
            for k in p.kernels():
                fn = mx.fast.metal_kernel(
                    name=f"oc_{g.hash[:16]}_{k.name}",
                    input_names=[f"b{i}" for i in range(len(k.reads))],
                    output_names=["out"],
                    header=p.header,
                    source=k.source,
                )
                out_dt = getattr(mx, p.buffers[k.write].dtype.storage.name)
                specs[k.name] = (fn, (k.size, 1, 1), (min(k.size, 256), 1, 1), [(k.size,)], [out_dt])
                read_bytes = sum(p.buffers[r].size * p.buffers[r].dtype.storage.itemsize for r in k.reads)
                if read_bytes <= WARM_BYTES:
                    ins = []
                    for r in k.reads:
                        buf = p.buffers[r]
                        dt = getattr(mx, buf.dtype.storage.name)
                        key = (buf.size, dt)
                        if key not in zeros:
                            zeros[key] = mx.zeros((buf.size,), dtype=dt)
                        ins.append(zeros[key])
                    warm.append(fn(inputs=ins, grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[out_dt])[0])
            if warm:
                try:
                    mx.eval(*warm)
                except RuntimeError as e:
                    raise BackendError(f"metal: {e}") from None
        src = p.header + "\n".join(f"// {k.name}\n{k.source}" for k in p.kernels())
        return Artifact(self.name, g.hash, tier, "metal-swar64-jit" if packed else self.label, (p, specs, packed), src, time.perf_counter() - t0)

    def execute(self, art: Artifact, inputs) -> RawResult:
        mx = self._load()
        p, specs, packed = art.payload
        if packed:
            inputs = [swar.pack(a) for a in inputs]
        with self.lock, mx.stream(mx.gpu):
            t0 = time.perf_counter()
            pending = 0

            def alloc(b, data):
                return None if data is None else mx.array(np.ascontiguousarray(data, b.dtype.storage).reshape(-1))

            def call(k, reads, _):
                nonlocal pending
                fn, grid, tg, shapes, dtypes = specs[k.name]
                out = fn(inputs=reads, grid=grid, threadgroup=tg, output_shapes=shapes, output_dtypes=dtypes)[0]
                pending += 1
                if pending % FLUSH == 0:  # bound the lazy graph of a long loop
                    mx.eval(out)
                return out

            try:
                outs = run_program(p, inputs, alloc, call)
                mx.eval(*outs)
            except RuntimeError as e:
                raise BackendError(f"metal: {e}") from None
            res = [np.array(o).reshape(s) for o, (_, s) in zip(outs, p.outputs)]
            dt = time.perf_counter() - t0
        if packed:
            res = [swar.unpack(o) for o in res]
        return RawResult(res, dt, self.device, "native", {"kernels": pending})
