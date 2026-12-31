"""Runs graphs sent by another ocompute, over stdin and stdout.

    python3 -m ocompute.worker

It opens no port and starts no server: whoever can start it (over SSH, say) is
who may use it. Graphs are data, checked against their hash; nothing sent here
is unpickled or evaluated as Python. Work stays on this machine's hardware.
"""
from __future__ import annotations

import os
import platform
import sys
import time

from . import thermal, wire
from .backends.base import PROTOCOL, BackendError, host_telemetry
from .ir import Graph, IRError
from .router import Policy, RoutingError
from .runtime import Runtime

HEAT_WAIT_S = 30.0  # a hot worker hands work back rather than hold its caller
PAUSE_S = 120.0  # and so does one that overheats part way: well inside the caller's deadline


def _local_runtime() -> Runtime:
    from .backends.cpu import CpuBackend
    from .backends.cuda import CudaBackend
    from .backends.fpga import FpgaBackend
    from .backends.metal import MetalBackend
    from .backends.oracle import OracleBackend

    return Runtime([CpuBackend(), OracleBackend(), MetalBackend(), CudaBackend(), FpgaBackend("serial")])


def _numeric(rt: Runtime) -> dict:
    """What decides how reals round here: two workers that agree on this for a
    target can be expected to agree on its last bits."""
    return {"arch": platform.machine(), "os": sys.platform, "libc": " ".join(platform.libc_ver()).strip(),
            "engines": {n: b.label for n, b in rt.router.backends.items() if n != "oracle"}}


def serve(fin, fout, rt: Runtime) -> None:
    def reply(head: dict, arrays=()):
        heat, source = thermal.level()
        wire.write(fout, {"protocol": PROTOCOL, "heat": heat, "heat_source": source, **head}, arrays)

    while (msg := wire.read(fin)) is not None:
        head, arrays = msg
        try:
            if head.get("op") == "probe":
                up = [n for n, b in rt.router.backends.items() if n != "oracle" and b.probe().available]
                reply({"ok": True, "targets": up, "numeric": _numeric(rt), **host_telemetry()})
                continue
            g = Graph.from_json(head["graph"], head["hash"])
            want = [(d.storage, s) for d, s in g.inputs]
            if [(a.dtype, a.shape) for a in arrays] != want:
                raise IRError("the inputs do not match the graph")
            if not all(d.holds(a) for a, (d, _) in zip(arrays, g.inputs)):
                raise IRError("an input holds a value that its carrier does not have")
            target = head.get("target")
            t0 = time.perf_counter()
            outs, (rec,) = rt.run_encoded(g, arrays, Policy((target,) if target else (), options=(("heat_wait", HEAT_WAIT_S),)))
            reply({"ok": True, "label": rec.label, "device": rec.device, "precision": rec.precision, "kernel_s": rec.kernel_s,
                   "compile_s": rec.compile_s, "wall_s": time.perf_counter() - t0, "counters": dict(rec.counters),
                   "notes": list(rec.notes)}, outs)
        except (BackendError, IRError, RoutingError, KeyError, ValueError, TypeError, MemoryError) as e:
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"[:2000], "retryable": bool(getattr(e, "retryable", False))})


def main() -> None:
    # Keep the stream clean: anything a library prints goes to stderr.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    thermal.PAUSE_S = min(thermal.PAUSE_S, PAUSE_S)
    rt = _local_runtime()
    try:
        serve(sys.stdin.buffer, out, rt)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        rt.close()


if __name__ == "__main__":
    main()
