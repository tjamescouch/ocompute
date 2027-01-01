"""Apple GPU: Metal Shading Language kernels, compiled at call time through MLX."""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from .. import memory, swar, thermal
from ..codegen import DIALECTS, Kernel, lower
from ..ir import Graph
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry, remembers_absence
from .cpu import run_program

FLUSH = 256  # bound the lazy graph of a long loop without splitting ~200-step stencils
SLICE_S = 1.0  # aim to look at the clock, and the heat, about this often
WARM_BYTES = 64 << 20
QUEUE_BYTES = 4 << 30  # the most that waiting kernels may write before they are made to run
KEEP_BYTES = 2 << 30  # freed buffers kept for the next program


def flush_after(kernels: int, seconds: float) -> int:
    """How many kernels to queue next, given how long the last ones took."""
    return max(1, min(FLUSH, int(SLICE_S * kernels / max(seconds, 1e-9))))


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

    @contextmanager
    def _bounded(self, mx, need: int, queue: int):
        """MLX's own limits, which are far above what a machine can spare, brought
        down for one program. They belong to the process, so they are put back."""
        api = lambda name: getattr(mx, name, None) or getattr(mx.metal, name)  # noqa: E731 - older versions have them in mx.metal
        old = api("set_cache_limit")(queue), api("set_memory_limit")(api("get_active_memory")() + need)
        try:
            yield
        finally:
            api("set_cache_limit")(old[0])
            api("set_memory_limit")(old[1])
            if api("get_cache_memory")() > KEEP_BYTES or memory.available() < memory.reserve():
                api("clear_cache")()

    @remembers_absence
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
        p.long = g.ops > 0.2 * self.ops_per_s  # might run for longer than a glance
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
        # Beyond the buffers themselves: what waits to run, at least one kernel's worth.
        queue = min(QUEUE_BYTES, memory.limit() // 8)
        writes = sum(k.size * p.buffers[k.write].dtype.storage.itemsize for k in p.kernels())
        loops = any(not isinstance(s, Kernel) for s in p.steps)
        need = p.bytes + min(queue, writes * (FLUSH if loops else 1)) + sum(p.buffers[b].size * p.buffers[b].dtype.storage.itemsize for b, _ in p.outputs)
        with self.lock, memory.admit(need), self._bounded(mx, need, queue), mx.stream(mx.gpu):
            t0 = time.perf_counter()
            pending = queued = waiting = 0
            flush, mark = (8 if p.long else FLUSH), t0

            def alloc(b, data):
                return None if data is None else mx.array(np.ascontiguousarray(data, b.dtype.storage).reshape(-1))

            def call(k, reads, _):
                fn, grid, tg, shapes, dtypes = specs[k.name]
                return fn(inputs=reads, grid=grid, threadgroup=tg, output_shapes=shapes, output_dtypes=dtypes)[0]

            def after(k, env):
                nonlocal pending, queued, waiting, flush, mark
                pending += 1
                queued += 1
                waiting += env[k.write].nbytes
                # Bound the lazy graph of a long loop, in kernels and in bytes. Everything
                # still held is computed: one value left lazy would keep all it came from.
                if queued >= flush or waiting >= queue:
                    mx.eval(*(a for a in env if a is not None))
                    waiting = 0
                    now = time.perf_counter()
                    flush, queued = flush_after(queued, now - mark), 0
                    thermal.checkpoint()  # the GPU is idle here, so a pause is a real one
                    mark = time.perf_counter()

            try:
                outs = run_program(p, inputs, alloc, call, after)
                mx.eval(*outs)
            except BackendError:  # stopped for heat or memory, which already says so
                raise
            except RuntimeError as e:
                raise BackendError(f"metal: {e}") from None
            res = [np.array(o).reshape(s) for o, (_, s) in zip(outs, p.outputs)]
            dt = time.perf_counter() - t0
        if packed:
            res = [swar.unpack(o) for o in res]
        return RawResult(res, dt, self.device, "native", {"kernels": pending})
