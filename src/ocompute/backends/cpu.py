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

from .. import swar, thermal
from ..codegen import Kernel, Program, lower
from ..interp import evaluate
from ..ir import Graph, f16
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry

CC_TIMEOUT = 60
GRAIN = 1 << 14  # fewer elements than this are not worth a second thread


def _reads_counter(steps, counter: int) -> bool:
    for s in steps:
        if isinstance(s, Kernel):
            if counter in s.reads:
                return True
        elif _reads_counter(s.body, counter):
            return True
    return False


def run_program(p: Program, inputs, alloc, call) -> list:
    """Walk a Program. `alloc(buffer, data)` makes a buffer; `call(kernel, bufs)` runs one."""
    env = [alloc(b, inputs[b.input] if b.input is not None else b.init) for b in p.buffers]

    def walk(steps):
        for s in steps:
            if isinstance(s, Kernel):
                thermal.checkpoint()
                env[s.write] = call(s, [env[r] for r in s.reads], env[s.write])
            else:
                need_t = _reads_counter(s.body, s.counter)
                for t in range(s.steps):
                    if need_t:
                        env[s.counter] = alloc(p.buffers[s.counter], np.array([t], np.int32))
                    walk(s.body)
                    for a, b in s.swaps:
                        env[a], env[b] = env[b], env[a]

    walk(p.steps)
    return [env[b] for b, _ in p.outputs]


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
        src = p.header + "\n" + "\n".join(k.source for k in p.kernels())
        base = os.path.join(self.dir.name, g.hash[:32])
        with open(base + ".c", "w") as f:
            f.write(src)
        # -ffp-contract=off: one rounding per IR operation, as in the oracle.
        try:
            r = self._cc([self.cc, "-O3", "-mcpu=native" if platform.machine() == "arm64" else "-march=native",
                          "-fwrapv", "-ffp-contract=off", "-shared", "-fPIC", "-o", base + ".so", base + ".c", "-lm"])
        except subprocess.TimeoutExpired:
            raise BackendError(f"cpu: the C compiler did not finish in {CC_TIMEOUT} s") from None
        if r.returncode:
            raise BackendError(f"cpu: the C compiler refused the kernel: {r.stderr[:2000]}")
        lib = ctypes.CDLL(base + ".so")
        for end in (".c", ".so"):
            os.unlink(base + end)  # the mapping stays until the library is closed
        fns = {}
        for k in p.kernels():
            fn = getattr(lib, k.name)
            fn.argtypes, fn.restype = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.c_uint32], None
            fns[k.name] = fn
        p.library = _Library(lib)  # unloaded when the artifact goes
        label = "cpu-swar64-jit" if packed else self.label
        return Artifact(self.name, g.hash, tier, label, ("c", p, fns, packed), src, time.perf_counter() - t0)

    @staticmethod
    def _cc(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, timeout=CC_TIMEOUT)

    def _call(self, fns):
        def call(k: Kernel, reads, out):
            args = (ctypes.c_void_p * (len(reads) + 1))(*[a.ctypes.data for a in reads], out.ctypes.data)
            fn = fns[k.name]
            # A kernel that reads far more than it writes is worth splitting too.
            work = max(k.size, sum(a.size for a in reads))
            n = min(self.workers, k.size, max(1, work // GRAIN))
            if n <= 1:
                fn(args, 0, k.size)
            else:
                cuts = [k.size * i // n for i in range(n + 1)]
                for f in [self.pool.submit(fn, args, a, b) for a, b in zip(cuts, cuts[1:])]:
                    f.result()
            return out
        return call

    def execute(self, art: Artifact, inputs) -> RawResult:
        kind, *rest = art.payload
        t0 = time.perf_counter()
        if kind == "numpy":
            outs = evaluate(rest[0], inputs)
            prec = rest[0].precision
        else:
            p, fns, packed = rest
            if packed:
                inputs = [swar.pack(a) for a in inputs]

            def alloc(b, data):
                if data is None:
                    return np.empty(b.size, b.dtype.storage)
                return np.ascontiguousarray(data, b.dtype.storage).reshape(-1)

            outs = run_program(p, inputs, alloc, self._call(fns))
            outs = [np.array(o).reshape(s) for o, (_, s) in zip(outs, p.outputs)]
            if packed:
                outs = [swar.unpack(o) for o in outs]
            prec = "native"
        return RawResult(outs, time.perf_counter() - t0, self.device, prec)

    def close(self):
        self.pool.shutdown(wait=False)
