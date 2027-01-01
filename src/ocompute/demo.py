"""Live fleet demo: real cluster tiles on every reachable node, with a dashboard.

    python -m ocompute.demo --dashboard
    python -m ocompute.demo --dashboard --discover
    python -m ocompute.demo --dashboard --nodes 10.0.0.10:7420,10.0.0.11:7420
    python -m ocompute.worker --listen 0.0.0.0:7420     # on each other machine

The coordinator always includes this machine's CPU, and Metal when it is there.
`--simulate N` starts N local TCP workers, for a machine with no LAN peers.
`--discover` browses `_ocompute._tcp` and adds or removes nodes live, beside any `--nodes`.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np

import ocompute as oc

from . import discovery, observe
from .backends.cpu import CpuBackend
from .backends.cuda import CudaBackend
from .backends.metal import MetalBackend
from .backends.oracle import OracleBackend
from .backends.remote import TcpBackend, parse_node
from .discovery import Found, Watch, skip_self
from .fleet import FleetServer
from .observe import Feed, backend_kind
from .ps5_node import IRStage, PS5CoordinatorServer, expected_shard_result
from .runtime import Runtime
from .token import load_token


@oc.omnijit
def mandelbrot(re, im):
    def step(t, x, y, n):
        inside = x * x + y * y < 4.0
        return oc.where(inside, x * x - y * y + re, x), oc.where(inside, 2.0 * x * y + im, y), n + oc.cast(inside, oc.i32)

    zero = oc.broadcast(oc.const(0.0, oc.f32), re.shape)
    return oc.iterate(step, (zero, zero, oc.cast(zero, oc.i32)), 160)[2]


def local_backends():
    found = [CpuBackend()]
    metal = MetalBackend()
    if metal.probe().available:
        found.append(metal)
    cuda = CudaBackend()
    if cuda.probe().available:
        found.append(cuda)
    return found


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_simulators(n: int) -> tuple[list[subprocess.Popen], list[str]]:
    procs, nodes = [], []
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    for i in range(n):
        port = free_port()
        p = subprocess.Popen([sys.executable, "-m", "ocompute.worker", "--listen", f"127.0.0.1:{port}"],
                             env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 8
        heard = b""
        while time.monotonic() < deadline:
            if p.poll() is not None:
                raise RuntimeError(f"simulated worker {i} exited: {p.stderr.read().decode(errors='replace')[-400:]}")
            line = p.stderr.readline()
            heard += line
            if b"listening" in line:
                break
        else:
            p.kill()
            raise RuntimeError(f"simulated worker {i} did not start: {heard.decode(errors='replace')[-400:]}")
        procs.append(p)
        nodes.append(f"127.0.0.1:{port}")
    return procs, nodes


def grid_inputs(size: int):
    re, im = np.meshgrid(np.linspace(-2.2, 0.8, size, dtype=np.float32), np.linspace(-1.5, 1.5, size, dtype=np.float32))
    return re, im


def cluster_via(names: list[str]) -> str:
    return "cluster(" + ", ".join(names) + ", tile=4)" if names else "cluster"


def announce(feed: Feed, backends) -> None:
    for b in backends:
        t = b.probe()
        feed.emit(observe.event("join" if t.available else "lost", node=b.name, backend=backend_kind(b),
                                status="ready" if t.available else "lost", why="" if t.available else t.reason))


def watch_ps5(feed: Feed, coord: PS5CoordinatorServer, stop: threading.Event) -> None:
    seen: set[str] = set()
    rng = np.random.default_rng(1)
    while not stop.is_set():
        workers = coord.active_workers()
        for wid, info in workers.items():
            name = f"ps5-{wid[:8]}"
            if name not in seen:
                feed.emit(observe.event("join", node=name, backend="PS5", status="ready",
                                        why=str(info.get("gpu") or "PS5")))
                seen.add(name)
            data = rng.integers(0, 1000, 64).tolist()
            stage = IRStage("demo", "gf_p_mac", "gf_p", {"p": 2147483647, "scale": 3, "bias": 1}, True)
            t0 = time.perf_counter()
            feed.emit(observe.event("lease", node=name, backend="PS5", first=0, last=1, tiles=1, job=0))
            try:
                got, *_ = coord.dispatch_shard(stage, data, timeout_s=8)
                want = expected_shard_result(stage.op, stage.params, data)
                verdict = "pass" if int(got) == int(want) else "fail"
            except Exception as e:
                feed.emit(observe.event("fail", node=name, backend="PS5", first=0, last=1, why=str(e)[:200]))
                continue
            feed.emit(observe.event("tile", node=name, backend="PS5", first=0, last=1, tiles=1,
                                    took_s=time.perf_counter() - t0, witness=verdict, job=0))
        for name in list(seen):
            if not any(f"ps5-{wid[:8]}" == name for wid in workers):
                feed.emit(observe.event("lost", node=name, backend="PS5", status="lost", why="no heartbeat"))
                seen.discard(name)
        stop.wait(1.0 if workers else 0.5)


def watch_ring(feed: Feed, ring, stop: threading.Event) -> None:
    seen: set[str] = set()
    while not stop.is_set():
        try:
            peers = ring.state().get("peers") or []
        except Exception:
            peers = []
        now = set()
        for p in peers:
            name = f"tab-{p['id']}"
            now.add(name)
            if name not in seen:
                kind = "browser"
                adapter = str(p.get("adapter") or "")
                feed.emit(observe.event("join", node=name, backend=kind, status="ready", why=adapter[:80]))
                seen.add(name)
        for name in list(seen):
            if name not in now:
                feed.emit(observe.event("lost", node=name, backend="browser", status="lost", why="tab closed"))
                seen.discard(name)
        stop.wait(1.0)


def run_jobs(rt: Runtime, feed: Feed, names, size: int, jobs: int, pause: float, stop: threading.Event) -> None:
    re, im = grid_inputs(size)
    n = 0
    while not stop.is_set() and (jobs <= 0 or n < jobs):
        n += 1
        live = names() if callable(names) else names
        f = oc.omnijit(mandelbrot.__wrapped__, via=cluster_via(live), rt=rt)
        try:
            w = f(re, im)
            checked = w.verify()
            feed.emit(observe.event("job", job=n, tiles=feed.state["tiles"], state="done"))
            snap = feed.snap()
            print(f"job {n}: {checked.trust}, {snap['done']}/{snap['tiles']} tiles, "
                  + ", ".join(f"{x['name']} {x['tiles']}" for x in snap["nodes"] if x["tiles"]))
        except Exception as e:
            feed.emit(observe.event("job", job=n, tiles=feed.state["tiles"], state="failed", why=str(e)[:300]))
            print(f"job {n} failed: {e}", file=sys.stderr)
            if jobs > 0:
                raise
        if pause:
            stop.wait(pause)


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ocompute.demo", description=__doc__.split("\n")[0])
    ap.add_argument("--dashboard", action="store_true", help="serve the fleet dashboard")
    ap.add_argument("--nodes", default="", help="comma-separated host:port workers")
    ap.add_argument("--discover", action="store_true", help="browse _ocompute._tcp and add or remove nodes live")
    ap.add_argument("--simulate", type=int, default=0, help="start this many local TCP workers")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7421)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--jobs", type=int, default=0, help="stop after this many jobs; 0 means keep going")
    ap.add_argument("--pause", type=float, default=0.4)
    ap.add_argument("--ps5-port", type=int, default=8788)
    ap.add_argument("--no-ps5", action="store_true")
    ap.add_argument("--no-ring", action="store_true")
    ap.add_argument("--headless", action="store_true", help="do not try to open a browser")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    feed = Feed()
    sims, sim_nodes = start_simulators(a.simulate) if a.simulate else ([], [])
    node_text = [x for x in (a.nodes.split(",") if a.nodes else []) if x.strip()] + sim_nodes
    backends = local_backends()
    remotes = []
    for text in node_text:
        host, port = parse_node(text)
        remotes.append(TcpBackend(f"node-{host}:{port}", host, port))
    rt = Runtime(backends)
    rt.register(OracleBackend())
    for b in remotes:
        rt.register(b)
    observe.attach(rt.cluster, feed)
    known = {b.address: b for b in remotes}
    pinned = set(known)  # --nodes and --simulate stay even if discovery loses them
    lock = threading.Lock()

    def live_names():
        with lock:
            return [b.name for b in backends] + [b.name for b in known.values()]

    announce(feed, backends + remotes)

    server = FleetServer(feed, a.host, a.port) if a.dashboard else None
    url = server.start() if server else ""
    ps5 = None if a.no_ps5 else PS5CoordinatorServer(bind_host="0.0.0.0", port=a.ps5_port)
    ps5_url = ps5.start() if ps5 else ""
    ring = None
    ring_url = ""
    if not a.no_ring:
        try:
            from .backends.browser import BrowserRing
            ring = BrowserRing()
            ring.watched = rt
            ring_url = ring.serve(host=a.host, port=0)
        except Exception as e:
            print(f"browser ring not started: {e}", file=sys.stderr)
            ring = None

    stop = threading.Event()
    threads = []
    watcher = None
    if a.discover:
        token = load_token()
        if token is None:
            print("no fleet token at ~/.config/ocompute/fleet.token; discovered workers that require one will refuse",
                  file=sys.stderr)

        def add_found(node: Found):
            if skip_self(node):
                return
            addr = (node.host, node.port)
            with lock:
                if addr in known:
                    return
                b = TcpBackend(f"node-{node.host}:{node.port}", node.host, node.port, token=token)
                known[addr] = b
            rt.register(b)
            announce(feed, [b])
            print(f"discovered {b.name}", flush=True)

        def drop_found(node: Found):
            addr = (node.host, node.port)
            if addr in pinned:
                return
            with lock:
                b = known.pop(addr, None)
            if b is None:
                return
            rt.router.backends.pop(b.name, None)
            b.close()
            feed.emit(observe.event("lost", node=b.name, backend="remote", status="lost", why="left the LAN"))
            print(f"lost {b.name}", flush=True)

        try:
            watcher = Watch(discovery.browser(), add_found, drop_found)
            watcher.start()
        except Exception as e:
            print(f"discovery not started: {e}", file=sys.stderr)
            watcher = None
    if ps5:
        threads.append(threading.Thread(target=watch_ps5, args=(feed, ps5, stop), daemon=True))
    if ring:
        threads.append(threading.Thread(target=watch_ring, args=(feed, ring, stop), daemon=True))
    for t in threads:
        t.start()

    print("ocompute fleet demo")
    print("cluster targets:", ", ".join(live_names()))
    if url:
        print("dashboard:", url)
        print("dashboard (loopback):", f"http://127.0.0.1:{server.httpd.server_address[1]}/")
    if ps5_url:
        print("PS5 / browser worker:", ps5_url)
    if ring_url:
        print("browser ring:", ring_url)
    if a.discover:
        print("discovering _ocompute._tcp workers on the LAN")
    else:
        print("on another machine: python3 -m ocompute.node install")
        print("or, by hand: python3 -m ocompute.worker --listen 0.0.0.0:7420  then --nodes that-host:7420")

    worker = threading.Thread(target=run_jobs, args=(rt, feed, live_names, a.size, a.jobs, a.pause, stop), daemon=True)
    worker.start()
    try:
        if a.jobs > 0:
            worker.join()
            if a.dashboard and not a.headless:
                pass
            elif a.headless or not a.dashboard:
                stop.set()
        else:
            while worker.is_alive():
                worker.join(0.5)
    except KeyboardInterrupt:
        stop.set()
    finally:
        if a.jobs > 0 and a.dashboard and a.headless:
            time.sleep(0.3)  # let a last snapshot go out
        if a.jobs <= 0:
            stop.set()
        worker.join(2)
        if server and (a.jobs <= 0 or not a.dashboard):
            server.stop()
        if ps5:
            ps5.stop()
        if ring:
            try:
                ring.close()
            except Exception:
                pass
        if watcher:
            watcher.stop()
        rt.close()
        for p in sims:
            p.kill()
            p.wait()
        if server and a.dashboard and a.jobs > 0 and not a.headless:
            print("dashboard still up; Ctrl-C to stop")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
