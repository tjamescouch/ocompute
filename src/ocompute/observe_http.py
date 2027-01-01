"""HTTP observation of a Feed: JSON snapshots and a Server-Sent Events stream.

This is the public interface a UI consumes. It serves no pages.

    GET /state   one snapshot, application/json
    GET /events  the same snapshots as `data:` lines
    GET /schema  field names of a snapshot

Snapshot fields are listed in `observe.SCHEMA`. `recent` holds the live
events a UI animates: job_submitted, tile_dispatched, compile_start,
compile_end, tile_done, witness_verdict.
"""
from __future__ import annotations

import errno
import http.server
import json
import socketserver
import threading

from .observe import SCHEMA, Feed

CSP = "default-src 'none'; connect-src 'self'"


class _Server(http.server.ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind calls getfqdn, which can stall on a bad reverse lookup.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class ObserveServer:
    def __init__(self, feed: Feed, host: str = "0.0.0.0", port: int = 7422):
        self.feed, self.host, self.port = feed, host, port
        self.httpd: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if not self.httpd:
            return ""
        bound = self.httpd.server_address
        shown = self.host if self.host not in ("0.0.0.0", "::") else "127.0.0.1"
        return f"http://{shown}:{bound[1]}/"

    @property
    def loopback(self) -> str:
        if not self.httpd:
            return ""
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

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
                if path == "/state":
                    return self._send(200, json.dumps(feed.snap()).encode())
                if path == "/schema":
                    return self._send(200, json.dumps(SCHEMA).encode())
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
            self.httpd = _Server((self.host, self.port), H)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            raise OSError(f"observe: port {self.port} is in use") from None
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, args=(0.2,), daemon=True, name="ocompute-observe")
        self.thread.start()
        return self.url

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
