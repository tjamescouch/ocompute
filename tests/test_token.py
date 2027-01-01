"""The fleet-token handshake: pure checks, then a listening worker."""
import socket
import subprocess
import sys
import threading
import time

import numpy as np

import ocompute as oc
from ocompute import discovery, worker
from ocompute.backends.remote import TcpBackend
from ocompute.runtime import Runtime
from ocompute.token import ensure_token, hello_head, hello_ok, hello_reply, load_token, tokens_match


def test_hello_ok_is_pure():
    secret = "a" * 24
    assert hello_ok({"op": "hello", "token": secret}, secret)
    assert not hello_ok({"op": "hello", "token": "b" * 24}, secret)
    assert not hello_ok({"op": "probe"}, secret)
    assert hello_ok({"op": "probe"}, None)  # tokenless: the first frame need not be hello
    assert tokens_match(secret, secret) and not tokens_match("short", secret)
    assert hello_reply(True)["ok"] and not hello_reply(False)["ok"]
    assert hello_head(secret)["op"] == "hello"


def test_load_token_missing_is_tokenless(tmp_path, monkeypatch):
    monkeypatch.setenv("OCOMPUTE_CONFIG", str(tmp_path / "none"))
    assert load_token() is None


def test_tokenless_worker_still_runs_a_graph():
    port = _free()
    proc = subprocess.Popen([sys.executable, "-m", "ocompute.worker", "--listen", f"127.0.0.1:{port}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_listen(proc)
        b = TcpBackend("far", "127.0.0.1", port, token="")
        rt = Runtime([])
        rt.register(b)
        try:
            x = np.arange(6.0)
            g, _ = oc.trace(lambda a: a * a, [(oc.f64, (6,))])
            out, _ = rt.run_encoded(g, [x], "far")
            np.testing.assert_allclose(out[0], x * x)
        finally:
            rt.close()
    finally:
        proc.kill()
        proc.wait()


def test_worker_requires_the_fleet_token_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("OCOMPUTE_CONFIG", str(tmp_path / "cfg"))
    secret = ensure_token()
    port = _free()
    proc = subprocess.Popen([sys.executable, "-m", "ocompute.worker", "--listen", f"127.0.0.1:{port}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_listen(proc)
        bad = TcpBackend("far", "127.0.0.1", port, token="")
        assert not bad.probe().available
        bad.close()
        wrong = TcpBackend("far", "127.0.0.1", port, token="z" * 24)
        t = wrong.probe()
        assert not t.available and "token" in t.reason
        wrong.close()
        good = TcpBackend("far", "127.0.0.1", port, token=secret)
        assert good.probe().available
        good.close()
    finally:
        proc.kill()
        proc.wait()


def test_listen_accepts_while_advertise_is_slow(monkeypatch):
    gate = threading.Event()

    def slow(*_a, **_k):
        gate.wait(30)
        return discovery.NullAdvert()

    monkeypatch.setattr(worker.discovery, "advertise", slow)
    port = _free()
    threading.Thread(target=worker.listen, args=(f"127.0.0.1:{port}",), daemon=True).start()
    deadline, b = time.monotonic() + 5, None
    while time.monotonic() < deadline:
        b = TcpBackend("far", "127.0.0.1", port, token="")
        if b.probe().available:
            break
        b.close()
        time.sleep(0.05)
    try:
        assert b is not None and b.probe().available
    finally:
        if b:
            b.close()
        gate.set()


def _free():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait_listen(proc, timeout=8):
    end = time.monotonic() + timeout
    buf = b""
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise AssertionError(proc.stderr.read().decode(errors="replace"))
        line = proc.stderr.readline()
        buf += line
        if b"listening" in line:
            return
    proc.kill()
    raise AssertionError(f"worker did not listen: {buf!r}")
