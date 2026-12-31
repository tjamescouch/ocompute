"""A small cluster on one machine, with a worker killed halfway.

    python3 examples/cluster.py [--workers 4] [--size 1536] [--lan]

Draws the Mandelbrot set on worker processes, kills one of them with SIGKILL
during the second run, and checks that not a bit changed. `--lan` adds the
machines in Command Center's registry; ocompute must be installed there.
"""
import argparse
import os
import signal
import threading
import time

import numpy as np

import ocompute as oc


@oc.omnijit
def mandelbrot(re, im):
    def step(t, x, y, n):
        inside = x * x + y * y < 4.0
        return oc.where(inside, x * x - y * y + re, x), oc.where(inside, 2.0 * x * y + im, y), n + oc.cast(inside, oc.i32)

    zero = oc.broadcast(oc.const(0.0, oc.f32), re.shape)
    return oc.iterate(step, (zero, zero, oc.cast(zero, oc.i32)), 1000)[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--lan", action="store_true")
    a = ap.parse_args()
    rt = oc.runtime()
    workers = oc.local_workers(a.workers)
    for b in [*workers, *(oc.lan_nodes() if a.lan else [])]:
        rt.register(b)
    names = ", ".join(b.name for b in rt.router.backends.values() if "remote" in b.capabilities)
    f = mandelbrot.on(f"cluster({names})")
    re, im = np.meshgrid(np.linspace(-2.2, 0.8, a.size, dtype=np.float32), np.linspace(-1.5, 1.5, a.size, dtype=np.float32))

    f(re, im)  # compiles
    t0 = time.perf_counter()
    first = f(re, im)
    took = time.perf_counter() - t0
    print(f"undisturbed: {took * 1e3:.0f} ms\n{first}\n")

    victim = workers[0].pipe.proc.pid
    threading.Timer(took / 3, os.kill, (victim, signal.SIGKILL)).start()
    t0 = time.perf_counter()
    second = f(re, im)
    print(f"{workers[0].name} killed after {took / 3 * 1e3:.0f} ms: {(time.perf_counter() - t0) * 1e3:.0f} ms\n{second}\n")
    same = np.array_equal(first.value, second.value)
    print("the two pictures are", "identical" if same else "DIFFERENT")
    rt.close()
    raise SystemExit(not same)


if __name__ == "__main__":
    main()
