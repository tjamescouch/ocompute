"""A ring of browser tabs: WebGPU kernels, WebRTC links, no tensor relay.

`serve()` starts a small server on this machine that hands out the peer page
and introduces peers to each other. A graph is cut into consecutive stages, one
per peer. The first peer takes the inputs from this process and gives back the
outputs; everything between stages goes straight from tab to tab.
"""
from __future__ import annotations

import hmac
import http.server
import json
import pathlib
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
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry

WEB = pathlib.Path(__file__).resolve().parent.parent / "web"
FILES = {"/": ("ring.html", "text/html"), "/ring.js": ("ring.js", "text/javascript"), "/worker.js": ("worker.js", "text/javascript")}
PAGE_CSP = "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; worker-src 'self'"
WORKER_CSP = "default-src 'none'; script-src 'unsafe-eval'"  # kernels run here, and can reach nothing
GONE_S = 8.0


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

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):  # a tab closing is not an error
            super().handle_error(request, client_address)


class _Peer:
    def __init__(self, info: dict):
        self.info, self.seen, self.links, self.cadence = info, time.monotonic(), [], 1.0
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

    # -- the server

    def serve(self, host: str = "127.0.0.1", port: int = 0, cert: str | None = None, key: str | None = None) -> str:
        """Start the ring's server and return the address peers open.

        Other machines need `host` set to this one's LAN address. Browsers
        offer WebGPU only over https or on localhost, so give `cert` and `key`
        then, or those peers compute in JavaScript.
        """
        with self.cv:
            if self.httpd:
                return self.url
            self.httpd = _Server((host, port), self._handler())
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

            def allowed(self):
                """Right host (against DNS rebinding) and right room."""
                return self.headers.get("Host") in ring.hosts and hmac.compare_digest(self.headers.get("X-Ring-Token", "").encode(), ring.token.encode())

            def query(self):
                u = urllib.parse.urlsplit(self.path)
                return u.path, dict(urllib.parse.parse_qsl(u.query))

            def peer_id(self):
                h = self.headers.get("X-Ring-Peer", "0")
                return int(h) if h.isdigit() else 0

            def do_GET(self):
                path, q = self.query()
                if path in FILES and self.headers.get("Host") in ring.hosts:
                    name, kind = FILES[path]
                    return self.reply(200, (WEB / name).read_bytes(), kind, WORKER_CSP if name == "worker.js" else PAGE_CSP)
                if path == "/job" and self.allowed():
                    job = ring.jobs.get(int(q.get("id", "0")))
                    if job and job["root"] == self.peer_id():
                        return self.reply(200, job["frame"], "application/octet-stream")
                self.reply(404)

            def do_POST(self):
                size = int(self.headers.get("Content-Length") or 0)
                path, q = self.query()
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
                others = self.live()
                self.peers[me] = _Peer(m["info"] if isinstance(m["info"], dict) else {})
                self.cv.notify_all()
                return 200, {"id": me, "peers": others}
            p = self.peers.get(me)
            if p is None:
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
                return 200, {"signals": sig, "job": p.jobs.pop(0) if p.jobs else 0}
        return 404, {}

    # -- membership

    def live(self) -> list[int]:
        now = time.monotonic()
        for i in [i for i, p in self.peers.items() if now - p.seen > GONE_S]:
            del self.peers[i]
        return sorted(self.peers)

    def meshed(self) -> list[int]:
        """Live peers that the first peer, and each other, can reach."""
        ids = self.live()
        ring: list[int] = []
        for i in ids:
            if all(j in self.peers[i].links and i in self.peers[j].links for j in ring):
                ring.append(i)
        return ring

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
            job = self.jobs[n] = {"root": ring[0], "frame": frame, "max_result": size + (1 << 20)}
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
