"""Live fleet demo: real cluster tiles on every reachable node, with a dashboard.

    python -m ocompute.demo --dashboard
    python -m ocompute.demo --dashboard --nodes 10.0.0.10:7420,10.0.0.11:7420
    python -m ocompute.worker --listen 0.0.0.0:7420     # on each other machine

The coordinator always includes this machine's CPU, and Metal when it is there.
`--simulate N` starts N local TCP workers, for a machine with no LAN peers.
`--dashboard` serves observation JSON and starts ocompute-ui, which draws the page.
`--observe` serves only the JSON interface.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time

import numpy as np

import ocompute as oc

from . import observe
from .backends.cpu import CpuBackend
from .backends.cuda import CudaBackend
from .backends.metal import MetalBackend
from .backends.oracle import OracleBackend
from .backends.remote import TcpBackend, parse_node
from .observe import Feed, backend_kind
from .observe_http import ObserveServer
from .ps5_node import IRStage, PS5CoordinatorServer, expected_shard_result
from .runtime import Runtime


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
            feed.emit(observe.event("tile_dispatched", node=name, backend="PS5", first=0, last=1, tiles=1, job=0))
            try:
                got, *_ = coord.dispatch_shard(stage, data, timeout_s=8)
                want = expected_shard_result(stage.op, stage.params, data)
                verdict = "pass" if int(got) == int(want) else "fail"
            except Exception as e:
                feed.emit(observe.event("fail", node=name, backend="PS5", first=0, last=1, why=str(e)[:200]))
                continue
            feed.emit(observe.event("tile_done", node=name, backend="PS5", first=0, last=1, tiles=1,
                                    took_s=time.perf_counter() - t0, witness=verdict, job=0))
            feed.emit(observe.event("witness_verdict", node=name, backend="PS5", first=0, last=1,
                                    witness=verdict, job=0))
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


def run_jobs(rt: Runtime, feed: Feed, names: list[str], size: int, jobs: int, pause: float, stop: threading.Event) -> None:
    f = oc.omnijit(mandelbrot.__wrapped__, via=cluster_via(names), rt=rt)
    re, im = grid_inputs(size)
    n = 0
    while not stop.is_set() and (jobs <= 0 or n < jobs):
        n += 1
        try:
            w = f(re, im)
            checked = w.verify()
            feed.emit(observe.event("job", job=n, tiles=feed.state["tiles"], state="done", trust=checked.trust))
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


def ui_env() -> dict[str, str]:
    """Environment that can import ocompute_ui, from an install or this checkout."""
    env = {**os.environ}
    if importlib.util.find_spec("ocompute_ui") is not None:
        return env
    src = pathlib.Path(__file__).resolve().parents[2] / "ocompute-ui" / "src"
    if not (src / "ocompute_ui" / "__main__.py").is_file():
        raise RuntimeError("ocompute-ui is not installed. From this checkout: pip install -e ./ocompute-ui")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(src), env.get("PYTHONPATH")]))
    return env


def start_ui(observe: str, host: str, port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "ocompute_ui", "--observe", observe, "--host", host, "--port", str(port)],
        env=ui_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
            raise RuntimeError(f"dashboard UI exited: {err[-400:]}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return proc
        except OSError:
            time.sleep(0.05)
    proc.kill()
    err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
    raise RuntimeError(f"dashboard UI did not start: {err[-400:]}")


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ocompute.demo", description=__doc__.split("\n")[0])
    ap.add_argument("--dashboard", action="store_true", help="serve observation JSON and start the fleet dashboard")
    ap.add_argument("--observe", action="store_true", help="serve the observation JSON interface")
    ap.add_argument("--nodes", default="", help="comma-separated host:port workers")
    ap.add_argument("--simulate", type=int, default=0, help="start this many local TCP workers")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7421, help="dashboard port")
    ap.add_argument("--observe-port", type=int, default=7422, help="observation JSON port")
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
    watching = a.dashboard or a.observe
    # Start child processes before any server thread. On macOS, fork after a
    # thread has started can leave the child stuck before exec.
    sims, sim_nodes = start_simulators(a.simulate) if a.simulate else ([], [])
    ui = None
    if a.dashboard and a.observe_port:
        ui = start_ui(f"http://127.0.0.1:{a.observe_port}", a.host, a.port)
    server = ObserveServer(feed, a.host, a.observe_port) if watching else None
    observe_url = server.start() if server else ""
    if a.dashboard and ui is None:
        ui = start_ui(server.loopback, a.host, a.port)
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
    names = [b.name for b in backends + remotes]
    announce(feed, backends + remotes)

    shown = socket.gethostname() if a.host in ("0.0.0.0", "::") else a.host
    url = f"http://{shown}:{a.port}/" if ui else ""
    loopback = f"http://127.0.0.1:{a.port}/" if ui else ""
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
    if ps5:
        threads.append(threading.Thread(target=watch_ps5, args=(feed, ps5, stop), daemon=True))
    if ring:
        threads.append(threading.Thread(target=watch_ring, args=(feed, ring, stop), daemon=True))
    for t in threads:
        t.start()

    print("ocompute fleet demo")
    print("cluster targets:", ", ".join(names))
    if observe_url:
        print("observe:", observe_url)
        print("observe (loopback):", server.loopback + "/")
    if url:
        print("dashboard:", url)
        print("dashboard (loopback):", loopback)
    if ps5_url:
        print("PS5 / browser worker:", ps5_url)
    if ring_url:
        print("browser ring:", ring_url)
    print("on another machine: python3 -m ocompute.worker --listen 0.0.0.0:7420")
    print("then add --nodes that-host:7420")

    worker = threading.Thread(target=run_jobs, args=(rt, feed, names, a.size, a.jobs, a.pause, stop), daemon=True)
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
        keep_ui = bool(ui and a.dashboard and a.jobs > 0 and not a.headless)
        if ui and not keep_ui:
            ui.kill()
            ui.wait()
        if server and not keep_ui:
            server.stop()
        if ps5:
            ps5.stop()
        if ring:
            try:
                ring.close()
            except Exception:
                pass
        rt.close()
        for p in sims:
            p.kill()
            p.wait()
        if keep_ui:
            print("dashboard still up; Ctrl-C to stop")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                ui.kill()
                ui.wait()
                server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
