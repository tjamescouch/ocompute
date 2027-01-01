"""Multi-core CPU: C kernels through the system compiler, or the numpy oracle."""
from __future__ import annotations

import _ctypes
import concurrent.futures as cf
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import time
import weakref

import numpy as np

from .. import memory, swar, thermal
from ..codegen import HELD, Kernel, Program, driver, lower
from ..interp import evaluate
from ..ir import Graph, f16
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry

CC_TIMEOUT = 60


def _reads_counter(steps, counter: int) -> bool:
    for s in steps:
        if isinstance(s, Kernel):
            if counter in s.reads:
                return True
        elif _reads_counter(s.body, counter):
            return True
    return False


def run_program(p: Program, inputs, alloc, call, after=None) -> list:
    """Walk a Program. `alloc(buffer, data)` makes a buffer; `call(kernel, reads, out, *more)` runs one;
    `after(kernel, env)` then sees every buffer that is still held."""
    env = [alloc(b, inputs[b.input] if b.input is not None else b.init) for b in p.buffers]

    def walk(steps):
        for s in steps:
            if isinstance(s, Kernel):
                thermal.checkpoint()
                memory.checkpoint()
                env[s.write] = call(s, [env[r] for r in s.reads], env[s.write], *(env[m] for m in s.more))
                if after:
                    after(s, env)
            else:
                need_t = _reads_counter(s.body, s.counter)
                for t in range(s.steps):
                    if need_t:
                        env[s.counter] = alloc(p.buffers[s.counter], np.array([t], np.int32))
                    walk(s.body)
                    for a, b in s.swaps:
                        env[a], env[b] = env[b], env[a]

    try:
        walk(p.steps)
        return [env[b] for b, _ in p.outputs]
    finally:
        env.clear()
        walk = None  # it holds itself, and with it all that it can see, until Python next looks for cycles


def _unfreed(g: Graph) -> int:
    """What the interpreter holds: it frees nothing before the end of a graph or of a turn of its loop."""
    return g.bytes + max((_unfreed(n.body) for n in g.nodes if n.body is not None), default=0)


def _constants(g: Graph) -> list[np.ndarray]:
    return [x for n in g.nodes for x in ([n.data] if n.data is not None else _constants(n.body) if n.body is not None else [])]


class _Library:
    def __init__(self, lib):
        weakref.finalize(self, _ctypes.dlclose, lib._handle).atexit = False


class CpuBackend(Backend):
    name = "cpu"
    capabilities = frozenset({"cpu", "fp64", "exact"})
    latency_s, ops_per_s, bytes_per_s = 2e-5, 2e10, 5e10

    def __init__(self, oracle: bool = False):
        super().__init__()
        self.cc = None if oracle else (shutil.which("clang") or shutil.which("cc"))
        self.label = "cpu-c-jit" if self.cc else "cpu-numpy"
        self.workers = max(1, int(os.environ.get("OCOMPUTE_THREADS") or os.cpu_count() or 1))
        self.pool = cf.ThreadPoolExecutor(self.workers, thread_name_prefix="ocompute-cpu")
        self.dir = tempfile.TemporaryDirectory(prefix="ocompute-")
        self.device = f"cpu ({platform.machine()}, {self.workers} cores)"

    def probe(self) -> Telemetry:
        return Telemetry(True, "", self.device, **host_telemetry())

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        t0 = time.perf_counter()
        if not self.cc or (f16 in g.dtypes and platform.machine() not in ("arm64", "aarch64")):
            return Artifact(self.name, g.hash, tier, "cpu-numpy", ("numpy", g))
        packed = swar.packable(g)
        p = lower(swar.rewrite(g) if packed else g, "c")
        run, wide = driver(p, self.workers)
        src = p.header + "\n" + "\n".join(k.source for k in p.kernels()) + run
        base = os.path.join(self.dir.name, g.hash[:32])
        with open(base + ".c", "w") as f:
            f.write(src)
        # -ffp-contract=off: one rounding per IR operation, as in the oracle. The next two give up
        # only errno and the floating-point exception flags, which nobody reads; no value changes.
        try:
            r = self._cc([self.cc, "-O3", "-mcpu=native" if platform.machine() == "arm64" else "-march=native",
                          "-fwrapv", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC", "-o", base + ".so", base + ".c", "-lm"])
        except subprocess.TimeoutExpired:
            raise BackendError(f"cpu: the C compiler did not finish in {CC_TIMEOUT} s") from None
        if r.returncode:
            raise BackendError(f"cpu: the C compiler refused the kernel: {r.stderr[:2000]}")
        lib = ctypes.CDLL(base + ".so")
        for end in (".c", ".so"):
            os.unlink(base + end)  # the mapping stays until the library is closed
        fn = lib.run
        fn.argtypes, fn.restype = [ctypes.c_void_p] * 3, None
        p.library = _Library(lib)  # unloaded when the artifact goes
        label = "cpu-swar64-jit" if packed else self.label
        return Artifact(self.name, g.hash, tier, label, ("c", p, fn, packed, wide), src, time.perf_counter() - t0)

    @staticmethod
    def _cc(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, timeout=CC_TIMEOUT)

    def _run(self, p: Program, fn, wide: bool, inputs) -> list[np.ndarray]:
        """The output buffers, flat. None shares memory with an input, a constant or another."""
        arrays, mine = [], set()
        for k, b in enumerate(p.buffers):
            data = inputs[b.input] if b.input is not None else b.init
            if data is None:
                mine.add(k)
                arrays.append(np.empty(b.size, b.dtype.storage))
            else:
                arrays.append(np.ascontiguousarray(data, b.dtype.storage).reshape(-1))
        ptrs = np.array([a.ctypes.data for a in arrays], np.uintp)
        ends, team = np.zeros_like(ptrs), np.zeros(32, np.uint64)
        args = ptrs.ctypes.data, team.ctypes.data
        thermal.checkpoint()
        hold = lambda n: team.__setitem__(HELD, n)  # noqa: E731
        with memory.watch(hold), thermal.watch(hold):
            self._team(fn, args, ends, wide)
        where, outs = {a: k for k, a in enumerate(ptrs.tolist())}, []
        for b, _ in p.outputs:
            k = where[int(ends[b])]
            outs.append(arrays[k] if k in mine else arrays[k].copy())
            mine.discard(k)
        return outs

    def _team(self, fn, args, ends, wide: bool):
        helpers = [self.pool.submit(fn, *args, None) for _ in range(self.workers - 1)] if wide else []
        try:
            fn(*args, ends.ctypes.data)
        finally:  # one that has not started is not needed; one that has still reads these arrays
            for h in helpers:
                if not h.cancel():
                    h.result()

    def execute(self, art: Artifact, inputs) -> RawResult:
        kind, *rest = art.payload
        t0 = time.perf_counter()
        if kind == "numpy":
            with memory.admit(_unfreed(rest[0])):
                outs, fixed = evaluate(rest[0], inputs), _constants(rest[0])
                # An answer is the caller's to write to, and the graph runs again.
                outs = [o.copy() if any(np.may_share_memory(o, c) for c in fixed) else o for o in outs]
            prec = rest[0].precision
        else:
            p, fn, packed, wide = rest
            if packed:
                inputs = [swar.pack(a) for a in inputs]
            with memory.admit(p.bytes):
                outs = [o.reshape(s) for o, (_, s) in zip(self._run(p, fn, wide, inputs), p.outputs)]
            if packed:
                outs = [swar.unpack(o) for o in outs]
            prec = "native"
        return RawResult(outs, time.perf_counter() - t0, self.device, prec)

    def close(self):
        self.pool.shutdown(wait=False)
