"""The dashboard talks HTTP to an observation server. It does not import ocompute."""
import json
import pathlib
import socket
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ocompute_ui.server import UiServer, observe_url

SNAP = {
    "job": 1, "job_state": "running", "tiles": 4, "done": 2, "grid": ["cpu", "cpu", None, None],
    "nodes": [{"name": "cpu", "backend": "CPU", "status": "working", "why": "", "tiles": 2, "leases": 1,
               "busy": 1, "jobs_per_s": 1.5, "witness_pass": 1, "witness_fail": 0, "witness_rate": 1.0,
               "spark": [2], "color": "#5eead4"}],
    "order": ["cpu"], "progress": 0.5, "recent": [], "now": 1.0, "colors": {"cpu": "#5eead4"},
}


class _Observe(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/state":
            body = json.dumps(SNAP).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/schema":
            body = b'{"job":"int"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(SNAP)}\n\n".encode())
            self.wfile.flush()
            return
        self.send_response(404)
        self.end_headers()


def _free():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def observe():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Observe)
    thread = threading.Thread(target=httpd.serve_forever, args=(0.2,), daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_ui_does_not_import_ocompute():
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "ocompute_ui"
    text = "\n".join(p.read_text() for p in root.rglob("*.py"))
    assert "import ocompute" not in text and "from ocompute" not in text
    before = set(sys.modules)
    import ocompute_ui.server  # noqa: F401
    loaded = set(sys.modules) - before
    assert not any(name == "ocompute" or name.startswith("ocompute.") for name in loaded)


def test_observe_url_joins_path():
    assert observe_url("http://127.0.0.1:7422/", "/state") == "http://127.0.0.1:7422/state"


def test_ui_serves_the_page_and_proxies_state(observe):
    srv = UiServer(observe, "127.0.0.1", 0)
    srv.start()
    try:
        port = srv.httpd.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r:
            html = r.read().decode()
        assert "ocompute fleet" in html and "fleet.js" in html and 'id="stage"' in html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=3) as r:
            state = json.loads(r.read().decode())
        assert state["nodes"][0]["name"] == "cpu"
        assert state["nodes"][0]["witness_pass"] == 1
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/fleet.js", timeout=3) as r:
            js = r.read().decode()
        assert "/events" in js and "/state" in js
        assert "requestAnimationFrame" in js and "tile_dispatched" in js and "compile_start" in js
    finally:
        srv.stop()


def test_ui_proxies_events(observe):
    srv = UiServer(observe, "127.0.0.1", 0)
    srv.start()
    try:
        port = srv.httpd.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=3) as r:
            line = r.readline().decode()
        assert line.startswith("data: ")
        payload = json.loads(line[6:])
        assert payload["nodes"][0]["witness_pass"] == 1
    finally:
        srv.stop()


def test_ui_reports_when_observe_is_down():
    srv = UiServer("http://127.0.0.1:1", "127.0.0.1", 0)
    srv.start()
    try:
        port = srv.httpd.server_address[1]
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=3)
        assert e.value.code == 502
    finally:
        srv.stop()
