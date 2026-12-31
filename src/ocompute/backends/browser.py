"""A ring of browser tabs: WebGPU kernels, WebRTC links, no tensor relay.

`serve()` starts a small server on this machine that hands out the peer page
and introduces peers to each other. A graph is cut into consecutive stages, one
per peer. The first peer takes the inputs from this process and gives back the
outputs; everything between stages goes straight from tab to tab.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import http.server
import json
import math
import os
import pathlib
import platform
import secrets
import socket
import ssl
import sys
import threading
import time
import urllib.parse

import numpy as np

from ..codegen import DIALECTS, Loop, Unsupported, lower
from ..ir import Graph, node_ops, partition, wire_name
from ..wire import pack, unpack
from ..witness import scrub
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry

WEB = pathlib.Path(__file__).resolve().parent.parent / "web"
FILES = {"/": ("ring.html", "text/html; charset=utf-8"), "/dashboard": ("dashboard.html", "text/html; charset=utf-8"),
         **{f"/{n}": (n, "text/javascript") for n in ("ring.js", "dashboard.js", "ui.js", "worker.js")}, "/ui.css": ("ui.css", "text/css")}
PORT = 7117  # where `browser_ring()` always listens, so its address can be kept
ROOM = pathlib.Path("~/.config/ocompute/room").expanduser()
PAGE_CSP = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; worker-src 'self'"
WORKER_CSP = "default-src 'none'; script-src 'unsafe-eval'"  # kernels run here, and can reach nothing
GONE_S = 8.0
MAX_JOB = 1 << 30


def _pages() -> dict[str, tuple[bytes, str, str]]:
    """Every page, read once. HTML names its scripts by the hash of all of
    them, so no cache anywhere can pair an old script with a new page."""
    raw = {path: ((WEB / name).read_bytes(), name, kind) for path, (name, kind) in FILES.items()}
    v = hashlib.sha256(b"".join(body for body, _, _ in raw.values())).hexdigest()[:12]
    return {path: (body.replace(b"?v=0", b"?v=" + v.encode()) if kind.startswith("text/html") else body, name, kind) for path, (body, name, kind) in raw.items()}


def saved_room(path: pathlib.Path = ROOM) -> str:
    """This machine's room key, made on first use and readable only by its owner."""
    for _ in range(100):
        try:
            if len(key := path.read_text().strip()) >= 20:
                return key
        except FileNotFoundError:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".room-{secrets.token_hex(4)}")
            try:
                tmp.touch(0o600)
                tmp.write_text(secrets.token_urlsafe(18) + "\n")
                os.link(tmp, path)  # whole or not at all, and never over another process's key
            except FileExistsError:
                pass
            finally:
                tmp.unlink(missing_ok=True)
            continue
        break
    raise BackendError(f"browser-ring: {path} holds no usable room key; delete it to make a new one")


def _program(g: Graph, dialect: str) -> dict | None:
    try:
        p = lower(g, dialect)
    except Unsupported:
        return None
    d = DIALECTS[dialect]

    def step(s):
        if isinstance(s, Loop):
            return {"turns": s.steps, "body": [step(x) for x in s.body], "counter": s.counter, "swaps": s.swaps}
        return {"name": s.name, "source": s.source, "reads": s.reads, "write": s.write, "size": s.size}

    bufs = []
    for b in p.buffers:
        init = None if b.init is None else np.asarray(b.init).reshape(-1)
        if init is not None and not np.isfinite(init).all():
            return None  # JSON has no infinity
        bufs.append({"type": d.type(b.dtype), "size": b.size, "input": -1 if b.input is None else b.input, "init": None if init is None else init.tolist()})
    outs = [{"buffer": i, "size": p.buffers[i].size, "wire": p.buffers[i].dtype.storage.name} for i, _ in p.outputs]
    return {"header": p.header, "buffers": bufs, "steps": [step(s) for s in p.steps], "outputs": outs}


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *a):
        self.open: set[socket.socket] = set()
        super().__init__(*a)

    def process_request(self, request, client_address):
        self.open.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        self.open.discard(request)
        super().shutdown_request(request)

    def server_close(self):
        """Also hang up on tabs. A kept-alive connection would go on being
        answered by this ring after another one took over its address."""
        super().server_close()
        for s in list(self.open):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # it had already gone

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):  # a tab closing is not an error
            super().handle_error(request, client_address)


class _Peer:
    def __init__(self, info: dict):
        self.info, self.seen, self.links, self.cadence = info, time.monotonic(), [], 1.0
        self.joined, self.stages, self.busy_ms = self.seen, 0, 0.0
        self.signals: list[dict] = []
        self.jobs: list[int] = []
        self.rate = (30.0 if info.get("gpu") else 1.0) * float(info.get("jsOps") or 1e8)  # ops/s, until measured


class BrowserRing(Backend):
    name = "browser-ring"
    label = "webgpu-ring"
    capabilities = frozenset({"webgpu", "ring"})
    auto = False
    latency_s, ops_per_s, bytes_per_s = 5e-2, 1e11, 1e8

    def __init__(self, timeout: float = 120.0):
        super().__init__()
        self.timeout = timeout
        self.token = secrets.token_urlsafe(18)
        self.peers: dict[int, _Peer] = {}
        self.jobs: dict[int, dict] = {}
        self.cv = threading.Condition()
        self.next_peer = self.next_job = 1
        self.httpd = None
        self.url = ""
        self.status: dict | None = None  # {job, stage, peer}: what the ring is doing
        self.biggest_signal = 0
        self.boot = secrets.token_hex(8)  # tells an open page that the server behind its address is a new one
        self.watched = None  # the Runtime whose targets and jobs the dashboard shows
        self._targets: list[dict] = []
        self._probed, self._probing = -math.inf, False

    # -- the server

    def serve(self, host: str = "127.0.0.1", port: int = 0, cert: str | None = None, key: str | None = None, room: str | None = None) -> str:
        """Start the ring's server and return the address peers open.

        Other machines need `host` set to this one's LAN address. Browsers
        offer WebGPU only over https or on localhost, so give `cert` and `key`
        then, or those peers compute in JavaScript. With `port` and `room` both
        given, the address is the same every time; a taken port is an error,
        never a reason to move.
        """
        with self.cv:
            if self.httpd:
                return self.url
            self.pages = _pages()
            try:
                self.httpd = _Server((host, port), self._handler())
            except OSError as e:
                if e.errno != errno.EADDRINUSE:
                    raise
                raise BackendError(f"browser-ring: port {port} is in use, probably by another ring. Stop that one, or pass port= to run this one at a different address") from None
            self.token, self.started = room or self.token, time.monotonic()
            if cert:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(cert, key)
                self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True)
            shown = socket.gethostname() if host in ("0.0.0.0", "::") else host
            port = self.httpd.server_address[1]
            self.hosts = {f"{h}:{port}" for h in (shown, host, "localhost", "127.0.0.1")}
            self.url = f"http{'s' if cert else ''}://{shown}:{port}/#room={self.token}"
            threading.Thread(target=self.httpd.serve_forever, args=(0.1,), daemon=True, name="ocompute-ring").start()
            return self.url

    def _handler(ring):  # noqa: N805
        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 60

            def log_message(self, *a):
                pass

            def reply(self, code, body=b"", kind="application/json", csp=PAGE_CSP):
                self.send_response(code)
                for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "Content-Security-Policy": csp,
                             "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def right_host(self):
                """One of this server's names, or the very address this connection came in on: DNS rebinding needs a name."""
                ip, port = self.connection.getsockname()[:2]
                return self.headers.get("Host") in ring.hosts | {f"{ip}:{port}"}

            def allowed(self):
                """Right host (against DNS rebinding) and right room."""
                return self.right_host() and hmac.compare_digest(self.headers.get("X-Ring-Token", "").encode(), ring.token.encode())

            def query(self):
                u = urllib.parse.urlsplit(self.path)
                return u.path, dict(urllib.parse.parse_qsl(u.query))

            def peer_id(self):
                h = self.headers.get("X-Ring-Peer", "0")
                return int(h) if h.isdigit() else 0

            def jobs_api(self, path):
                """Hand /jobs to `ocompute.jobs`, which checks the key itself. True if it was ours to answer."""
                if path != "/jobs" and not path.startswith("/jobs/"):
                    return False
                size, self.close_connection = int(self.headers.get("Content-Length") or 0), True
                if not self.right_host():
                    self.reply(403)
                    return True
                try:
                    from ..jobs import handle
                except ImportError:
                    self.reply(404)
                    return True
                # A stranger's body is never read into memory.
                known = hmac.compare_digest(self.headers.get("Authorization", "").rpartition(" ")[2].encode(), ring.token.encode())
                if known and size > MAX_JOB:
                    self.reply(413)
                    return True
                code, headers, body = handle(self.command, self.path, self.headers, self.rfile.read(size) if known else b"", ring.token)
                self.send_response(code)
                for k, v in {**dict(headers), "Content-Length": str(len(body))}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
                return True

            def do_DELETE(self):
                if not self.jobs_api(self.query()[0]):
                    self.reply(404)

            def do_GET(self):
                path, q = self.query()
                if self.jobs_api(path):
                    return
                if path in FILES and self.right_host():
                    body, name, kind = ring.pages[path]
                    return self.reply(200, body, kind, WORKER_CSP if name == "worker.js" else PAGE_CSP)
                if path == "/state":
                    return self.reply(200, json.dumps(ring.state()).encode()) if self.allowed() else self.reply(403)
                if path == "/job" and self.allowed():
                    job = ring.jobs.get(int(q.get("id", "0")))
                    if job and job["root"] == self.peer_id():
                        return self.reply(200, job["frame"], "application/octet-stream")
                self.reply(404)

            def do_POST(self):
                size = int(self.headers.get("Content-Length") or 0)
                path, q = self.query()
                if self.jobs_api(path):
                    return
                job = ring.jobs.get(int(q.get("id", "0"))) if path == "/result" else None
                limit = job["max_result"] if job else 65536
                if not self.allowed() or size > limit:
                    self.close_connection = True
                    return self.reply(403 if size <= limit else 413)
                body = self.rfile.read(size)
                if path == "/result":
                    if job and job["root"] == self.peer_id():
                        with ring.cv:
                            job.setdefault("result", body)
                            ring.cv.notify_all()
                    return self.reply(200, b"{}")
                try:
                    code, out = ring._api(path, self.peer_id(), json.loads(body))
                except (ValueError, KeyError, TypeError, AttributeError):
                    code, out = 400, {}
                self.reply(code, json.dumps(out).encode())

        return H

    def _api(self, path: str, me: int, m: dict) -> tuple[int, dict]:
        with self.cv:
            if path == "/join":
                if len(self.live()) >= 64:
                    return 503, {}
                me, self.next_peer = self.next_peer, self.next_peer + 1
                info = m["info"] if isinstance(m["info"], dict) else {}
                others = [i for i in self.live() if self.peers[i].info.get("links", True)] if info.get("links", True) else []
                self.peers[me] = _Peer(info)
                self.cv.notify_all()
                return 200, {"id": me, "peers": others}
            p = self.peers.get(me)
            if p is None or m.get("boot") not in (None, self.boot):  # ids start again with each server
                return 404, {}
            p.seen = time.monotonic()
            if path == "/signal":
                # Session descriptions only: this is the one path between
                # peers that crosses the server, and it cannot carry tensors.
                if m["type"] not in ("offer", "answer") or not isinstance(m["sdp"], str) or not m["sdp"].startswith("v=0"):
                    return 400, {}
                self.biggest_signal = max(self.biggest_signal, len(m["sdp"]))
                if to := self.peers.get(int(m["to"])):
                    to.signals.append({"from": me, "type": m["type"], "sdp": m["sdp"]})
                    self.cv.notify_all()
                return 200, {}
            if path == "/poll":
                p.links = [int(x) for x in m["links"]][:64]
                p.cadence = min(1.0, max(0.05, float(m["cadence"])))
                if m.get("status"):
                    self.status = {k: int(m["status"][k]) for k in ("job", "stage", "peer")}
                self.cv.notify_all()
                self.cv.wait_for(lambda: p.signals or p.jobs, 0.5)
                p.seen = time.monotonic()
                sig, p.signals = p.signals, []
                return 200, {"signals": sig, "job": p.jobs.pop(0) if p.jobs else 0, "boot": self.boot}
        return 404, {}

    # -- the dashboard

    def _probe_targets(self):
        found = []
        try:
            for b in list(self.watched.router.backends.values()):
                try:
                    t = b.probe()
                    found.append({"name": b.name, "label": b.label, "available": t.available, "reason": scrub(t.reason)[:300], "device": t.device})
                except Exception as e:  # one broken driver must not blank the page
                    found.append({"name": b.name, "label": b.label, "available": False, "reason": scrub(f"{type(e).__name__}: {e}")[:300], "device": ""})
        finally:
            with self.cv:
                self._targets, self._probed, self._probing = found, time.monotonic(), False

    def state(self) -> dict:
        """What the dashboard shows. Targets are probed off this thread, and only while someone is looking."""
        from .. import __version__

        now, host = time.monotonic(), host_telemetry()
        with self.cv:
            ids, ring = self.live(), set(self.meshed())
            peers = [{"id": i, "gpu": bool(p.info.get("gpu")), "adapter": str(p.info.get("adapter", ""))[:80], "ops_per_s": p.rate, "cadence": p.cadence, "links": p.links,
                      "joined_s": now - p.joined, "stages": p.stages, "busy_ms": p.busy_ms, "in_ring": i in ring} for i in ids for p in [self.peers[i]]]
            job = self.jobs.get(self.status["job"]) if self.status else None
            doing = {**self.status, "stages": job["stages"]} if job else None
            if self.watched and not self._probing and now - self._probed > 10:
                self._probing = True
                threading.Thread(target=self._probe_targets, daemon=True, name="ocompute-probe").start()
            names = [(b.name, b.label) for b in self.watched.router.backends.values()] if self.watched else []
            seen = {t["name"]: t for t in self._targets}
        machine = {"name": platform.node() or "this machine", "cores": os.cpu_count() or 1, "load": host["load"], "mem_free": host["mem_free"] if host["mem_free"] < 1 << 62 else None,
                   # No throttle flag is not proof of a cool machine, so without a reading this stays unknown.
                   "thermal": "throttled" if host["throttled"] else {None: None, 0: "normal", 1: "warm"}.get(host.get("heat"), "hot")}
        return {"version": __version__, "boot": self.boot, "uptime_s": now - self.started, "host": machine["name"], "peers": peers, "now": doing, "machines": [machine],
                "targets": [seen.get(n) or {"name": n, "label": label, "available": None, "reason": "", "device": ""} for n, label in names],
                "jobs": self.watched.recent() if self.watched else []}

    # -- membership

    def live(self) -> list[int]:
        now = time.monotonic()
        for i in [i for i, p in self.peers.items() if now - p.seen > GONE_S]:
            del self.peers[i]
        return sorted(self.peers)

    def meshed(self) -> list[int]:
        """The most live peers that can all reach each other; of equals, the fastest, then the first.

        A browser without WebRTC, such as a game console's, links to nobody. It
        works alone, and must not keep the others out by having come first.
        """
        ids, best = self.live(), []

        def worth(ring):
            return len(ring), sum(self.peers[i].rate for i in ring)

        for first in ids:
            ring = [first]
            for i in ids:
                if i != first and all(j in self.peers[i].links and i in self.peers[j].links for j in ring):
                    ring.append(i)
            if not best or worth(ring) > worth(best):
                best = ring
        return sorted(best)

    def wait_for(self, n: int, timeout: float = 30.0) -> list[int]:
        with self.cv:
            end = time.monotonic() + timeout
            while len(ring := self.meshed()) < n:
                if time.monotonic() > end:
                    raise BackendError(f"browser-ring: {len(ring)} of {n} peers joined; open {self.url.partition('#')[0] or 'the ring (call serve() first)'} in more tabs",
                                       retryable=True)
                self.cv.wait(0.25)
            return ring

    # -- the backend contract

    def probe(self) -> Telemetry:
        if not self.httpd:
            return Telemetry(False, "no ring is running; start one with ocompute.browser_ring()")
        with self.cv:
            n = len(self.live())
        return Telemetry(n > 0, "" if n else "no browser tab has joined the ring", f"{n} browser peers", **host_telemetry())

    def refuses(self, g: Graph):
        bad = [d.name for d in g.dtypes if not DIALECTS["js"].supports(d)]
        return f"browsers have no {', '.join(bad)}" if bad else None

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        return Artifact(self.name, g.hash, tier, self.label, (g, {}))  # stages are lowered once the peers are known

    def execute(self, art: Artifact, inputs) -> RawResult:
        return self.execute_with(art, inputs, None)

    def execute_with(self, art: Artifact, inputs, policy) -> RawResult:
        g, cache = art.payload
        want = int(policy.opt("peers", 1)) if policy else 1
        with self.lock:
            ring = self.wait_for(want, max(10.0, policy.queue_s if policy else 0))
            if policy and policy.opt("peers"):
                ring = ring[:want]
            return self._run(g, cache, inputs, ring)

    def _run(self, g, cache, inputs, ring) -> RawResult:
        weights = [self.peers[i].rate * self.peers[i].cadence if i in self.peers else 1.0 for i in ring]
        parts = partition(g, weights)
        stages, sent = [], {}
        for s in parts:
            if s.graph.hash not in cache:
                cache[s.graph.hash] = {"wgsl": _program(s.graph, "wgsl"), "js": _program(s.graph, "js")}
            prog = cache[s.graph.hash]
            if not prog["wgsl"] and not prog["js"]:
                raise Unsupported("browser-ring: no browser form for a stage of this graph")
            stages.append({**prog, "gives": [{"dtype": o.dtype.storage.name, "shape": o.shape} for o in s.graph.outputs]})
        first = dict(zip((f"in{i}" for i in range(len(inputs))), inputs))
        frame = pack({"job": self.next_job, "ring": ring, "place": ring[: len(stages)], "stages": stages}, [first[w] for w in parts[0].takes])
        size = sum(o.size * o.dtype.storage.itemsize for o in parts[-1].graph.outputs)
        t0 = time.perf_counter()
        with self.cv:
            n, self.next_job = self.next_job, self.next_job + 1
            job = self.jobs[n] = {"root": ring[0], "frame": frame, "max_result": size + (1 << 20), "stages": len(stages)}
            if ring[0] not in self.peers:
                raise BackendError("browser-ring: the first peer left", retryable=True)
            self.peers[ring[0]].jobs.append(n)
            self.cv.notify_all()
            end = time.monotonic() + self.timeout
            try:
                while "result" not in job:
                    if ring[0] not in self.live():
                        raise BackendError("browser-ring: the first peer left mid-ring", retryable=True)
                    if time.monotonic() > end:
                        raise BackendError(f"browser-ring: no answer in {self.timeout:g} s", retryable=True)
                    self.cv.wait(0.25)
            finally:
                del self.jobs[n]
                self.status = None
        dt = time.perf_counter() - t0
        try:
            head, arrays = unpack(job["result"])
        except (ValueError, KeyError, TypeError) as e:
            raise BackendError(f"browser-ring: unreadable result: {e}", retryable=True) from None
        if "error" in head:
            raise BackendError(f"browser-ring: {str(head['error'])[:1000]}", retryable=True)
        sent = dict(zip(parts[-1].gives, arrays))
        outs = []
        for o in g.outputs:
            w = wire_name(o)
            outs.append(np.array(o.data) if w is None else sent[w])
        recs = sorted(head["records"], key=lambda r: r["stage"])
        notes = [f"healed {head['healed']} time(s): a peer left mid-ring and its stage was run again elsewhere"] if head["healed"] else []
        notes += [f"stage {r['stage']} ran in JavaScript on peer {r['peer']}: {str(r['note'])[:200]}" for r in recs if r.get("note")]
        with self.cv:
            for r in recs:
                if p := self.peers.get(r["peer"]):
                    p.stages, p.busy_ms = p.stages + 1, p.busy_ms + float(r["ms"])
                ops = sum(node_ops(x) for x in parts[r["stage"]].graph.nodes)
                if (p := self.peers.get(r["peer"])) and ops > 1e8:  # a smaller job times shader compilation, not the peer
                    p.rate = 0.5 * p.rate + 0.5 * ops / (r["ms"] / 1e3)
        counters = {"peers": len(ring), "stages": len(stages), "healed": head["healed"], "ring_ms": round(head["ms"], 2)}
        for r in recs:
            counters[f"hop{r['stage']}"] = f"peer {r['peer']} {r['device']} {r['ms']:.1f} ms"
        kinds = {r["kind"] for r in recs}
        label = f"{'js' if kinds == {'js'} else 'webgpu' if kinds == {'webgpu'} else 'mixed'}-ring-{len(ring)}peers"
        dev = "browser ring: " + ", ".join(dict.fromkeys(str(r["device"]) for r in recs))
        return RawResult(outs, dt, dev, "native", counters, notes, label)

    def close(self):
        with self.cv:
            httpd, self.httpd = self.httpd, None
            self.peers.clear()
            self.cv.notify_all()
        if httpd:
            httpd.shutdown()
            httpd.server_close()
