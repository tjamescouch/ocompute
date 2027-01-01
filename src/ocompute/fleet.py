"""The fleet dashboard: one page, JSON snapshots, and a Server-Sent Events stream.

Stdlib HTTP only. The coordinator owns a Feed; this serves it.
"""
from __future__ import annotations

import errno
import http.server
import json
import pathlib
import socket
import threading

from .observe import Feed

WEB = pathlib.Path(__file__).resolve().parent / "web"
FILES = {
    "/": ("fleet.html", "text/html; charset=utf-8"),
    "/fleet": ("fleet.html", "text/html; charset=utf-8"),
    "/fleet.html": ("fleet.html", "text/html; charset=utf-8"),
    "/fleet.js": ("fleet.js", "text/javascript; charset=utf-8"),
    "/fleet.css": ("fleet.css", "text/css; charset=utf-8"),
}
CSP = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'"


class FleetServer:
    def __init__(self, feed: Feed, host: str = "0.0.0.0", port: int = 7421):
        self.feed, self.host, self.port = feed, host, port
        self.httpd: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if not self.httpd:
            return ""
        bound = self.httpd.server_address
        shown = socket.gethostname() if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{shown}:{bound[1]}/"

    def start(self) -> str:
        if self.httpd:
            return self.url
        feed = self.feed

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
                if path in FILES:
                    name, kind = FILES[path]
                    return self._send(200, (WEB / name).read_bytes(), kind)
                if path == "/state":
                    return self._send(200, json.dumps(feed.snap()).encode())
                if path == "/events":
                    return self._sse()
                self._send(404, b'{"error":"not found"}')

            def _sse(self):
                self.send_response(200)
                for k, v in {"Content-Type": "text/event-stream", "Cache-Control": "no-store",
                             "Connection": "keep-alive", "Content-Security-Policy": CSP,
                             "X-Accel-Buffering": "no"}.items():
                    self.send_header(k, v)
                self.end_headers()
                seq = 0
                try:
                    while True:
                        payload = json.dumps(feed.snap())
                        self.wfile.write(f"data: {payload}\n\n".encode())
                        self.wfile.flush()
                        seq = feed.wait(seq, 0.25)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        try:
            self.httpd = http.server.ThreadingHTTPServer((self.host, self.port), H)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            raise OSError(f"fleet dashboard: port {self.port} is in use") from None
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, args=(0.2,), daemon=True, name="ocompute-fleet")
        self.thread.start()
        return self.url

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
