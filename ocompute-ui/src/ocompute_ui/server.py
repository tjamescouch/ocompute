"""Serve the fleet page and forward /state and /events to a running coordinator.

Stdlib HTTP only. The page talks to this process; this process talks to observe.
"""
from __future__ import annotations

import argparse
import errno
import http.server
import pathlib
import socketserver
import sys
import threading
import urllib.error
import urllib.request

WEB = pathlib.Path(__file__).resolve().parent / "web"
FILES = {
    "/": ("fleet.html", "text/html; charset=utf-8"),
    "/fleet": ("fleet.html", "text/html; charset=utf-8"),
    "/fleet.html": ("fleet.html", "text/html; charset=utf-8"),
    "/fleet.js": ("fleet.js", "text/javascript; charset=utf-8"),
    "/fleet.css": ("fleet.css", "text/css; charset=utf-8"),
}
CSP = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'"
PROXIED = frozenset({"/state", "/events", "/schema"})


class _Server(http.server.ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind calls getfqdn, which can stall on a bad reverse lookup.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def observe_url(base: str, path: str) -> str:
    return base.rstrip("/") + path


class UiServer:
    def __init__(self, observe: str, host: str = "0.0.0.0", port: int = 7421):
        self.observe, self.host, self.port = observe.rstrip("/"), host, port
        self.httpd: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if not self.httpd:
            return ""
        bound = self.httpd.server_address
        shown = self.host if self.host not in ("0.0.0.0", "::") else "127.0.0.1"
        return f"http://{shown}:{bound[1]}/"

    def start(self) -> str:
        if self.httpd:
            return self.url
        observe, files = self.observe, FILES

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 60

            def log_message(self, *a):
                pass

            def _send(self, code, body=b"", kind="application/json"):
                self.send_response(code)
                for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                             "Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff"}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in files:
                    name, kind = files[path]
                    return self._send(200, (WEB / name).read_bytes(), kind)
                if path in PROXIED:
                    return self._proxy(path)
                self._send(404, b'{"error":"not found"}')

            def _proxy(self, path):
                url = observe_url(observe, path)
                try:
                    resp = urllib.request.urlopen(url, timeout=None if path == "/events" else 5)
                except (urllib.error.URLError, TimeoutError, OSError):
                    return self._send(502, b'{"error":"observe unreachable"}')
                try:
                    if path == "/events":
                        return self._sse(resp)
                    body = resp.read()
                    kind = resp.headers.get("Content-Type", "application/json")
                    self._send(resp.status, body, kind)
                finally:
                    resp.close()

            def _sse(self, resp):
                self.send_response(200)
                for k, v in {"Content-Type": "text/event-stream", "Cache-Control": "no-store",
                             "Connection": "keep-alive", "Content-Security-Policy": CSP,
                             "X-Accel-Buffering": "no"}.items():
                    self.send_header(k, v)
                self.end_headers()
                try:
                    while True:
                        chunk = resp.read(1024)
                        if not chunk:
                            return
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        try:
            self.httpd = _Server((self.host, self.port), H)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            raise OSError(f"fleet dashboard: port {self.port} is in use") from None
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, args=(0.2,), daemon=True, name="ocompute-ui")
        self.thread.start()
        return self.url

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ocompute_ui", description="Live fleet dashboard for ocompute")
    ap.add_argument("--observe", default="http://127.0.0.1:7422", help="coordinator observation URL")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7421)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    server = UiServer(a.observe, a.host, a.port)
    url = server.start()
    print("ocompute fleet dashboard")
    print("dashboard:", url)
    print("dashboard (loopback):", f"http://127.0.0.1:{server.httpd.server_address[1]}/")
    print("observe:", a.observe)
    print("listening", f"127.0.0.1:{server.httpd.server_address[1]}", file=sys.stderr, flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0
