"""Local coordinator for the native Mac app. JSON on loopback, never a web page.

    python3 -m ocompute.macd

The first line on stdout is `{"ok": true, "port": ..., "token": ...}`. The Mac
app is the only client. Jobs go through `ocompute.jobs.Jobs` with `via cluster`.
"""
from __future__ import annotations

import argparse
import hmac
import http.server
import json
import os
import platform
import secrets
import sys
import threading
import time
from urllib.parse import urlsplit

from .backends.base import BackendError
from .backends.remote import REGISTRY, lan_nodes
from .jobs import JobError, Jobs
from .mcp import cluster_status
from .runtime import Runtime
from .witness import scrub

HIDE = frozenset({
    "oracle", "fpga", "browser-ring",
    "sel2metal-cpu", "metal-df64", "metal-f32", "cuda-f64", "cuda-df64", "cuda-f32",
})
MAX_BODY = 64 << 20


def friendly_host() -> str:
    cores = os.cpu_count() or 1
    node = (platform.node() or "").lower()
    if platform.system() == "Darwin":
        if "studio" in node or cores >= 20:
            return "Mac Studio"
        if "air" in node:
            return "MacBook Air"
        if "book" in node or "mbp" in node or cores >= 10:
            return "MacBook Pro"
        return "Mac"
    return platform.node() or "This machine"


def _kind(name: str) -> str:
    if name.startswith("lan-"):
        return "lan"
    if name in ("cpu", "metal", "cuda", "fpga-board"):
        return name
    return "other"


class Coordinator:
    """Owns a Runtime, a Jobs queue, and LAN registration from Command Center."""

    def __init__(self, lan: bool = True):
        self.rt = Runtime()
        self.jobs = Jobs(self.rt, via="cluster")
        self.lan = lan
        self.lan_note = ""
        self.lan_names: list[str] = []
        self._probe_at = 0.0
        self._machines: list[dict] = []
        self._lock = threading.Lock()
        self.refresh_lan()

    def close(self) -> None:
        self.jobs.close()
        self.rt.close()

    def refresh_lan(self) -> None:
        if not self.lan:
            self.lan_note = "LAN registration is off"
            return
        try:
            found = lan_nodes()
        except BackendError as e:
            self.lan_note = str(e)
            return
        have = set(self.rt.router.backends)
        added = []
        for node in found:
            if node.name not in have:
                self.rt.register(node)
                added.append(node.name)
        self.lan_names = [n.name for n in found]
        if added:
            self.lan_note = "added " + ", ".join(added)
        elif found:
            self.lan_note = f"{len(found)} LAN machine(s) from Command Center"
        else:
            self.lan_note = "Command Center registry has no other machines"

    def machines(self) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            if self._machines and now - self._probe_at < 0.8:
                cached = list(self._machines)
            else:
                cached = None
        if cached is None:
            self.refresh_lan()
            raw = cluster_status(self.rt)["machines"]
            live = self.rt.cluster.snapshot() or {}
            lanes = {x["name"]: x for x in live.get("lanes", [])}
            out = []
            for m in raw:
                name = m["machine"]
                if name in HIDE:
                    continue
                lane = lanes.get(name, {})
                card = {
                    "id": name,
                    "name": name,
                    "kind": _kind(name),
                    "available": bool(m.get("usable")),
                    "device": m.get("device") or "",
                    "why": m.get("why") or "",
                    "load": m.get("load_per_core"),
                    "heat": (m.get("heat") or {}).get("level"),
                    "heat_says": (m.get("heat") or {}).get("says") or "",
                    "free_memory_gb": m.get("free_memory_gb"),
                    "working": bool(lane.get("working")),
                    "lane": lane.get("state") or "",
                    "leases": lane.get("leases") or 0,
                    "tiles": lane.get("tiles") or 0,
                    "local": not name.startswith("lan-"),
                }
                out.append(card)
            with self._lock:
                self._machines, self._probe_at = out, time.monotonic()
            cached = out
        else:
            live = self.rt.cluster.snapshot() or {}
            lanes = {x["name"]: x for x in live.get("lanes", [])}
            cached = [{**m, "working": bool(lanes.get(m["id"], {}).get("working")),
                       "lane": lanes.get(m["id"], {}).get("state") or m.get("lane") or "",
                       "leases": lanes.get(m["id"], {}).get("leases") or m.get("leases") or 0,
                       "tiles": lanes.get(m["id"], {}).get("tiles") or m.get("tiles") or 0} for m in cached]
        return cached

    def current_job(self) -> dict | None:
        listing = self.jobs.list()["jobs"]
        running = next((j for j in listing if j["state"] in ("queued", "running")), None)
        job = running or (listing[0] if listing else None)
        if job is None:
            return None
        live = self.rt.cluster.snapshot()
        recent = self.rt.recent()
        doing = next((r for r in recent if r.get("state") == "running"), None)
        spread = "idle"
        progress = None
        tiles = done = None
        lanes = []
        note = ""
        if job["state"] == "running":
            if live and live.get("live"):
                spread, progress = "cluster", live["progress"]
                tiles, done, lanes = live["tiles"], live["done"], live["lanes"]
            else:
                spread, progress = "whole", None
                note = "this program has no independent axis to split, or the cluster has not started tiling yet"
        elif job["state"] == "done":
            spread = "done"
            progress = 1.0
            if live and not live.get("live"):
                tiles, done, lanes = live.get("tiles"), live.get("done"), live.get("lanes") or []
        elif job["state"] in ("failed", "cancelled"):
            spread = job["state"]
            progress = 0.0
        return {**job, "spread": spread, "progress": progress, "tiles": tiles, "done": done,
                "lanes": lanes, "note": note, "recent": doing}

    def status(self) -> dict:
        machines = self.machines()
        usable = [m for m in machines if m["available"]]
        notes = [
            "Jobs run through ocompute.jobs.Jobs with via cluster. Every machine shown was probed for real.",
            "This Mac's own targets (CPU, Metal, CUDA, FPGA) join when they probe available.",
        ]
        if self.lan:
            notes.append("Other Macs join only if they are in Command Center's registry at "
                         f"{REGISTRY} and reachable over SSH. main has no Bonjour browser.")
        if self.lan_note:
            notes.append(self.lan_note)
        notes.append("iPhone, PS5 and a browser ring are not started by this app.")
        if not any(m["id"].startswith("lan-") and m["available"] for m in machines):
            notes.append("No other machine is in the fabric right now. Work stays on this computer.")
        return {
            "real": True,
            "via": "cluster",
            "engine": "ocompute.jobs.Jobs",
            "host": {
                "name": platform.node() or "localhost",
                "friendly": friendly_host(),
                "system": platform.system(),
                "cores": os.cpu_count() or 1,
            },
            "discovery": {
                "lan": self.lan,
                "registry": str(REGISTRY),
                "registry_present": REGISTRY.is_file(),
                "lan_names": list(self.lan_names),
                "bonjour": False,
                "note": self.lan_note,
            },
            "machines": machines,
            "usable": len(usable),
            "job": self.current_job(),
            "jobs": self.jobs.list()["jobs"][:20],
            "notes": notes,
        }

    def submit(self, spec) -> dict:
        if isinstance(spec, dict):
            spec = {k: v for k, v in spec.items() if k in ("program", "graph", "hash", "inputs", "verify", "fresh")}
        jid, known = self.jobs.add(spec)
        return {**self.jobs.status(jid), "reused": known}


def serve(host: str = "127.0.0.1", port: int = 0, lan: bool = True) -> tuple[http.server.ThreadingHTTPServer, Coordinator, str]:
    coord = Coordinator(lan=lan)
    token = secrets.token_hex(16)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, *args):
            pass

        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _auth(self) -> bool:
            sent = self.headers.get("Authorization", "")
            scheme, _, got = sent.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(got.strip().encode(), token.encode()):
                self._send(401, {"error": "this needs the header Authorization: Bearer <token>"})
                return False
            return True

        def do_GET(self):
            if not self._auth():
                return
            path = urlsplit(self.path).path
            try:
                if path == "/v1/status":
                    return self._send(200, coord.status())
                parts = path.strip("/").split("/")
                if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "jobs":
                    if len(parts) == 3:
                        return self._send(200, coord.jobs.status(parts[2]))
                    if len(parts) == 4 and parts[3] == "result":
                        return self._send(200, coord.jobs.result(parts[2]))
                self._send(404, {"error": "have /v1/status, /v1/jobs, /v1/jobs/<id>, /v1/jobs/<id>/result"})
            except JobError as e:
                self._send(e.status, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": scrub(f"{type(e).__name__}: {e}")[:400]})

        def do_POST(self):
            if not self._auth():
                return
            path = urlsplit(self.path).path
            if path != "/v1/jobs":
                return self._send(404, {"error": "POST /v1/jobs"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._send(413, {"error": f"the request is over {MAX_BODY} bytes"})
            try:
                spec = json.loads(self.rfile.read(length) or b"{}")
                self._send(202, coord.submit(spec))
            except JobError as e:
                self._send(e.status, {"error": str(e)})
            except (ValueError, RecursionError):
                self._send(400, {"error": "the body is not JSON"})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": scrub(f"{type(e).__name__}: {e}")[:400]})

    httpd = http.server.ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, args=(0.2,), daemon=True, name="ocompute-macd")
    thread.start()
    return httpd, coord, token


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m ocompute.macd", description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-lan", action="store_true")
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "::1", "localhost"):
        print("ocompute.macd listens on loopback only", file=sys.stderr)
        return 2
    httpd, coord, token = serve(args.host, args.port, lan=not args.no_lan)
    bound = httpd.server_address
    print(json.dumps({"ok": True, "port": bound[1], "token": token, "host": bound[0]}), flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
        coord.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
