"""Runs graphs sent by another ocompute, over stdin and stdout.

    python3 -m ocompute.worker

It opens no port and starts no server: whoever can start it (over SSH, say) is
who may use it. Graphs are data, checked against their hash; nothing sent here
is unpickled or evaluated as Python. Work stays on this machine's hardware.
"""
from __future__ import annotations

import os
import sys
import time

from . import wire
from .backends.base import BackendError, host_telemetry
from .ir import Graph, IRError
from .router import Policy, RoutingError
from .runtime import Runtime

PROTOCOL = 1


def _local_runtime() -> Runtime:
    from .backends.cpu import CpuBackend
    from .backends.cuda import CudaBackend
    from .backends.fpga import FpgaBackend
    from .backends.metal import MetalBackend
    from .backends.oracle import OracleBackend

    return Runtime([CpuBackend(), OracleBackend(), MetalBackend(), CudaBackend(), FpgaBackend("serial")])


def serve(fin, fout, rt: Runtime) -> None:
    while (msg := wire.read(fin)) is not None:
        head, arrays = msg
        try:
            if head.get("op") == "probe":
                up = [n for n, b in rt.router.backends.items() if n != "oracle" and b.probe().available]
                wire.write(fout, {"ok": True, "protocol": PROTOCOL, "targets": up, **host_telemetry()})
                continue
            g = Graph.from_json(head["graph"], head["hash"])
            want = [(d.storage, s) for d, s in g.inputs]
            if [(a.dtype, a.shape) for a in arrays] != want:
                raise IRError("the inputs do not match the graph")
            if not all(d.holds(a) for a, (d, _) in zip(arrays, g.inputs)):
                raise IRError("an input holds a value that its carrier does not have")
            target = head.get("target")
            t0 = time.perf_counter()
            outs, (rec,) = rt.run_encoded(g, arrays, Policy((target,) if target else ()))
            wire.write(fout, {"ok": True, "label": rec.label, "device": rec.device, "precision": rec.precision, "kernel_s": rec.kernel_s,
                              "compile_s": rec.compile_s, "wall_s": time.perf_counter() - t0, "counters": dict(rec.counters),
                              "notes": list(rec.notes)}, outs)
        except (BackendError, IRError, RoutingError, KeyError, ValueError, TypeError, MemoryError) as e:
            wire.write(fout, {"ok": False, "error": f"{type(e).__name__}: {e}"[:2000], "retryable": bool(getattr(e, "retryable", False))})


def main() -> None:
    # Keep the stream clean: anything a library prints goes to stderr.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    rt = _local_runtime()
    try:
        serve(sys.stdin.buffer, out, rt)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        rt.close()


if __name__ == "__main__":
    main()
