"""What a cluster gains on one machine, and what one GPU does with the same work.

    python3 benchmarks/cluster.py [--workers 1,4] [--size 1536] [--runs 9]

Draws the Mandelbrot set of examples/cluster.py on worker processes of one core each, on this
process's CPU kernels with as many threads as the largest cluster has workers, and on Metal if
there is one. Rounds take turns, so that a busy spell slows every row alike. Prints the median
of whole calls (arrays in, arrays out) after one that compiles, with the fastest and slowest,
and fails if two pictures differ by a pixel.
"""
import argparse
import os
import pathlib
import platform
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", default="1,4")
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--runs", type=int, default=9)
    a = ap.parse_args()
    counts = sorted({int(n) for n in a.workers.split(",")})
    os.environ["OCOMPUTE_THREADS"] = str(counts[-1])  # read when the CPU target starts

    import numpy as np
    from cluster import mandelbrot

    import ocompute as oc
    from ocompute.router import Limits

    rt = oc.runtime()
    rt.router.limits = Limits(max_load=1e9)  # measure even if the machine is busy, and say how busy
    for b in oc.local_workers(counts[-1], threads=1):
        rt.register(b)
    rows = {f"{n} one-core worker{'s' * (n > 1)}": f"cluster({', '.join(f'local-{i}' for i in range(n))}, strict=true)" for n in counts}
    rows[f"cpu, {counts[-1]} threads, no cluster"] = "(cpu, strict=true)"
    if rt.router.backends["metal"].probe().available:
        rows["metal, no cluster"] = "(metal, strict=true)"
    re, im = np.meshgrid(np.linspace(-2.2, 0.8, a.size, dtype=np.float32), np.linspace(-1.5, 1.5, a.size, dtype=np.float32))
    times, first, differ = {k: [] for k in rows}, None, {}
    try:
        for i in range(a.runs + 1):
            for k, via in rows.items():
                t0 = time.perf_counter()
                v = mandelbrot.on(via)(re, im).value
                if i:
                    times[k].append((time.perf_counter() - t0) * 1e3)
                first = v if first is None else first
                differ[k] = max(differ.get(k, 0), int((v != first).sum()))
    finally:
        rt.close()
    base = statistics.median(next(iter(times.values())))
    load = f"{os.getloadavg()[0]:.1f}" if hasattr(os, "getloadavg") else "unknown"
    print(f"{platform.platform()}, {os.cpu_count()} cores, load average {load}, {a.size}x{a.size}, median of {a.runs}\n")
    print("| | median ms | fastest to slowest | times the first row | pixels that differ |\n|---|---|---|---|---|")
    for k, t in times.items():
        m = statistics.median(t)
        print(f"| {k} | {m:.0f} | {min(t):.0f} to {max(t):.0f} | {base / m:.1f} | {differ[k]} |")
    raise SystemExit(any(differ.values()))


if __name__ == "__main__":
    main()
