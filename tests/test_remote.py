import io
import json
import pathlib
import socket
import sys
import threading
import time

import numpy as np
import pytest
from fuzz import CARRIERS, agree, random_graph

import ocompute as oc
from ocompute import wire
from ocompute.backends import remote
from ocompute.backends.base import BackendError
from ocompute.interp import evaluate
from ocompute.runtime import Runtime

SRC = pathlib.Path(oc.__file__).resolve().parents[1]
WORKER = [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(SRC)!r}); from ocompute.worker import main; main()"]
X = np.arange(6.0)
square = lambda x: x * x  # noqa: E731


@pytest.fixture
def rt():
    r = Runtime([])
    yield r
    r.close()


def test_a_worker_gives_the_oracle_answer(rt):
    b = rt.register(oc.RemoteBackend("far", WORKER))
    assert b.probe().available
    for d in CARRIERS:
        g, x = random_graph(5, d)
        out, (rec,) = rt.run_encoded(g, x, "far")
        agree(out, evaluate(g, x))
        assert rec.label.startswith("far/")


def test_a_dead_or_silent_worker_is_a_retryable_error():
    g, _ = oc.trace(square, [(oc.f64, (6,))])
    for cmd, t in ((["false"], 5), (["sleep", "30"], 0.3), (["echo", "hello there"], 5)):
        b = oc.RemoteBackend("far", cmd, timeout=t)
        t0 = time.monotonic()
        with pytest.raises(BackendError) as e:
            b.execute(b.compile(g), [X])
        assert e.value.retryable and time.monotonic() - t0 < 4
        b.close()


def test_frames_refuse_garbage():
    f = io.BytesIO()
    wire.write(f, {"a": 1}, [np.float32(3), np.zeros((2, 0), np.uint8)])
    f.seek(0)
    head, (a, b) = wire.read(f)
    assert head == {"a": 1} and a.shape == () and a == 3 and b.shape == (2, 0)
    data = f.getvalue()
    for bad in (data[:-1], data[:5], b"\xff" * 40):
        with pytest.raises(ValueError):
            wire.read(io.BytesIO(bad))
    with pytest.raises(KeyError):
        wire.unpack(wire.pack({}, [np.float32(1)]).replace(b"float32", b"object0"))


# ---------------------------------------------------------------- the LAN


@pytest.mark.parametrize("ip,ok", [("192.168.1.5", 1), ("10.1.2.3", 1), ("169.254.3.4", 1), ("fe80::1%en0", 1), ("fd00::5", 1), ("8.8.8.8", 0), ("100.64.0.1", 0),
                                   ("127.0.0.1", 0), ("::1", 0), ("::ffff:192.168.1.5", 0), ("fd7a:115c:a1e0::1", 0), ("172.32.0.1", 0), ("example.com", 0)])
def test_lan_addresses(ip, ok):
    assert remote.is_lan(ip) == bool(ok)


def test_a_name_must_resolve_inside_the_lan(monkeypatch):
    found = []
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", (ip, 22)) for ip in found])
    found[:] = ["fe80::1%en0", "192.168.1.9"]
    assert remote.lan_address("studio.local") == "192.168.1.9"
    found[:] = ["192.168.1.9", "8.8.8.8"]
    for name in ("studio.local", "studio.example.com", "a.b.local", "localhost"):
        with pytest.raises(BackendError):
            remote.lan_address(name)


def test_lan_nodes_come_from_the_registry_with_pinned_ssh(tmp_path):
    reg = tmp_path / "nodes.json"
    reg.write_text(json.dumps({"nodes": {"me": {"host": "10.0.0.1", "user": "a", "local": True}, "studio": {"host": "10.0.0.2", "user": "a", "port": 22, "identity_file": "~/k"}}}))
    (node,) = oc.lan_nodes(reg)
    assert node.name == "lan-studio" and not node.off_lan
    cmd = remote.ssh_command(node.node, reg, "python3")
    for opt in ("StrictHostKeyChecking=yes", "ProxyCommand=none", "ProxyJump=none", "ForwardAgent=no", "ClearAllForwardings=yes", "BatchMode=yes"):
        assert opt in cmd
    assert cmd[:3] == ["ssh", "-F", "/dev/null"] and cmd[-3:] == ["--", "10.0.0.2", "python3 -m ocompute.worker"]
    for bad in ({"host": "8.8.8.8", "user": "a"}, {"host": "10.0.0.2", "user": "-oProxyCommand=x"}):
        with pytest.raises(BackendError):
            remote.ssh_command(bad, reg, "python3")
    with pytest.raises(BackendError, match="registry"):
        oc.lan_nodes(tmp_path / "none.json")


# ---------------------------------------------------------------- budgets


def cloud(tmp_path, **k):
    k = {"rate": 3600.0, "session_budget": 60.0, **k}  # one unit a second
    return oc.CloudBackend("gpu", WORKER, teardown=["touch", str(tmp_path / "down")], **k)


def test_a_run_is_metered_and_idling_tears_down(tmp_path, rt):
    b = rt.register(cloud(tmp_path, idle_s=0.4))
    f = oc.omnijit(square, rt=rt)
    with pytest.raises(oc.OffLanError):
        f.on("gpu")(X)
    assert b.pipe.proc is None and b.spent == 0
    w = f.on("gpu(budget=30)")(X)
    np.testing.assert_array_equal(w.value, X * X)
    assert 0 < dict(w.provenance[0].counters)["units"] <= 30
    end = time.monotonic() + 10
    while not (tmp_path / "down").exists() and time.monotonic() < end:
        time.sleep(0.05)
    assert (tmp_path / "down").exists() and b.pipe.proc is None
    spent = b.spent
    time.sleep(0.2)
    assert b.spent == spent  # the meter stopped


@pytest.mark.parametrize("via,session", [("gpu(budget=0.05)", 60.0), ("gpu(budget=50)", 0.05)])
def test_a_budget_stops_a_run(tmp_path, rt, via, session):
    b = rt.register(cloud(tmp_path, session_budget=session))
    b.pipe.command = ["sleep", "30"]
    t0 = time.monotonic()
    with pytest.raises(BackendError, match="budget"):
        oc.omnijit(square, rt=rt).on(via)(X)
    assert time.monotonic() - t0 < 5 and (tmp_path / "down").exists()
    if session < 1:
        with pytest.raises(oc.RoutingError, match="spent"):
            oc.omnijit(square, rt=rt).on(via)(X)


def test_closing_a_worker_pipe_twice_or_from_two_threads_is_quiet():
    b = oc.RemoteBackend("far", WORKER)
    assert b.probe().available
    b.pipe.close()
    b.pipe.close()
    b = oc.RemoteBackend("far", WORKER)
    assert b.probe().available
    threads = [threading.Thread(target=b.pipe.close) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b.pipe.proc is None and b.pipe.err is None
