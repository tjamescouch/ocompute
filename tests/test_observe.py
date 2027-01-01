"""The fleet event feed: wrapping a Board, aggregating events, and the HTTP observation interface."""
import json
import pathlib
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from test_sharding import ShardToy

import ocompute as oc
from ocompute import observe
from ocompute.backends.remote import TcpBackend, parse_node
from ocompute.ir import analyze_shards, i32
from ocompute.observe import SCHEMA, Feed, apply, empty, pass_rate, rate, snapshot, witness_lease
from ocompute.observe_http import ObserveServer
from ocompute.runtime import Runtime


def graph_and_inputs():
    x = np.arange(32, dtype=np.int32).reshape(16, 2)
    g, _ = oc.trace(lambda a: a * a + 1, [(i32, x.shape)])
    spec = analyze_shards(g)
    return spec, [x]


def test_new_event_kinds_drive_the_same_aggregation():
    s = apply(empty(), observe.event("job_submitted", t=1.0, job=1, tiles=2, state="running"))
    s = apply(s, observe.event("compile_start", t=1.05, node="cpu", backend="CPU"))
    assert s["nodes"]["cpu"]["compiling"] is True
    s = apply(s, observe.event("compile_end", t=1.1, node="cpu", backend="CPU", ok=True))
    s = apply(s, observe.event("tile_dispatched", t=1.2, node="cpu", backend="CPU", first=0, last=2, tiles=2, job=1))
    s = apply(s, observe.event("tile_done", t=1.4, node="cpu", backend="CPU", first=0, last=2, tiles=2, witness="pass", job=1))
    s = apply(s, observe.event("witness_verdict", t=1.4, node="cpu", backend="CPU", first=0, last=2, witness="pass", job=1))
    s = apply(s, observe.event("job", t=1.5, job=1, tiles=2, state="done", trust="AGREE"))
    assert s["grid"] == ["cpu", "cpu"] and s["done"] == 2
    assert s["nodes"]["cpu"]["witness_pass"] == 1 and s["trust"] == "AGREE"
    assert snapshot(s, 1.5)["trust"] == "AGREE"
    assert [e["kind"] for e in snapshot(s, 1.5)["compiles"]] == ["compile_start", "compile_end"]


def test_apply_is_pure_and_paints_tiles_by_node():
    s0 = empty()
    s1 = apply(s0, observe.event("job", t=1.0, job=1, tiles=4, state="running"))
    s2 = apply(s1, observe.event("join", t=1.1, node="cpu", backend="CPU", status="ready"))
    s3 = apply(s2, observe.event("lease", t=1.2, node="cpu", backend="CPU", first=0, last=2, tiles=2, job=1))
    s4 = apply(s3, observe.event("tile", t=1.4, node="cpu", backend="CPU", first=0, last=2, tiles=2, witness="pass", job=1))
    assert s0["nodes"] == {} and s0["grid"] == []
    assert s4["grid"] == ["cpu", "cpu", None, None] and s4["done"] == 2
    assert s4["nodes"]["cpu"]["tiles"] == 2 and s4["nodes"]["cpu"]["witness_pass"] == 1
    snap = snapshot(s4, 1.5)
    assert snap["progress"] == 0.5 and snap["nodes"][0]["witness_rate"] == 1.0
    assert snap["colors"]["cpu"]


def test_lost_and_fail_and_rates():
    s = empty()
    s = apply(s, observe.event("join", t=0.0, node="n", backend="CPU", status="ready"))
    s = apply(s, observe.event("tile", t=1.0, node="n", first=0, last=1, tiles=2, witness="pass", job=0))
    s = apply(s, observe.event("tile", t=2.0, node="n", first=1, last=2, tiles=2, witness="fail", job=0))
    assert pass_rate(1, 1) == 0.5 and pass_rate(0, 0) is None
    assert rate(s["nodes"]["n"]["history"], 2.0) == 2.0
    assert rate(s["nodes"]["n"]["history"], 2.0, window=4.0) == 2.0
    s = apply(s, observe.event("lost", t=2.1, node="n", why="gone"))
    assert s["nodes"]["n"]["status"] == "lost"
    assert snapshot(s, 2.1)["nodes"][0]["jobs_per_s"] == 2.0


def test_ps5_tiles_do_not_paint_the_cluster_grid():
    s = apply(empty(), observe.event("job", t=1.0, job=1, tiles=3, state="running"))
    s = apply(s, observe.event("tile", t=1.1, node="ps5", backend="PS5", first=0, last=1, tiles=1, witness="pass", job=0))
    assert s["grid"] == [None, None, None] and s["done"] == 0
    assert s["nodes"]["ps5"]["tiles"] == 1


def test_witness_lease_passes_and_catches_a_bent_tile():
    spec, inputs = graph_and_inputs()
    width = 4
    start, stop = 0, width
    xs = observe.lease_inputs(spec, inputs, start, stop)
    from ocompute.interp import evaluate
    want = evaluate(spec.graph_for(width), xs)
    parts = [[(0, want[0])]]
    assert witness_lease(spec, inputs, width, 0, 1, parts) == "pass"
    bad = [[(0, want[0] + 1)]]
    assert witness_lease(spec, inputs, width, 0, 1, bad) == "fail"


def test_watch_board_emits_join_lease_and_tile():
    a, b = ShardToy("fast", speed=8e11), ShardToy("slow", speed=1e11)
    rt = Runtime([a, b])
    feed = Feed()
    observe.attach(rt.cluster, feed)
    x = oc.array(np.arange(64, dtype=np.int32).reshape(32, 2), i32)
    try:
        w = oc.omnijit(lambda v: v * v + 3, via="cluster(fast, slow, tile=4)", rt=rt)(x)
        np.testing.assert_array_equal(w.value, np.arange(64, dtype=np.int32).reshape(32, 2) ** 2 + 3)
    finally:
        rt.close()
    kinds = [e["kind"] for e in feed.state["recent"]]
    assert "job_submitted" in kinds and "join" in kinds and "tile_dispatched" in kinds and "tile_done" in kinds
    assert "compile_start" in kinds and "compile_end" in kinds and "witness_verdict" in kinds
    tiles = [e for e in feed.state["recent"] if e["kind"] == "tile_done"]
    assert tiles and all(e["witness"] == "pass" for e in tiles)
    verdicts = [e for e in feed.state["recent"] if e["kind"] == "witness_verdict"]
    assert verdicts and all(e["witness"] == "pass" for e in verdicts)
    snap = feed.snap()
    assert snap["done"] == snap["tiles"] > 0
    assert {n["name"] for n in snap["nodes"]} >= {"fast", "slow"}


def test_a_bent_target_is_a_witness_fail():
    bad = ShardToy("bent")
    bad.bend = lambda outs: [outs[0] + 1]
    good = ShardToy("good")
    rt = Runtime([bad, good])
    feed = Feed()
    observe.attach(rt.cluster, feed)
    x = oc.array(np.arange(32, dtype=np.int32), i32)
    try:
        oc.omnijit(lambda v: v + 1, via="cluster(bent, good, tile=4)", rt=rt)(x)
    finally:
        rt.close()
    fails = [e for e in feed.state["recent"] if e["kind"] == "tile_done" and e["node"] == "bent"]
    assert fails and all(e["witness"] == "fail" for e in fails)
    bad = [e for e in feed.state["recent"] if e["kind"] == "witness_verdict" and e["node"] == "bent"]
    assert bad and all(e["witness"] == "fail" for e in bad)


def test_parse_node_accepts_lan_and_loopback_only():
    assert parse_node("127.0.0.1:7420") == ("127.0.0.1", 7420)
    assert parse_node("10.0.0.133:7420") == ("10.0.0.133", 7420)
    with pytest.raises(Exception):
        parse_node("8.8.8.8:7420")
    with pytest.raises(Exception):
        parse_node("noport")


def test_tcp_worker_runs_a_graph():
    port = _free()
    proc = subprocess.Popen([sys.executable, "-m", "ocompute.worker", "--listen", f"127.0.0.1:{port}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _wait_listen(proc)
        b = TcpBackend("far", "127.0.0.1", port)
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


def test_snapshot_matches_the_public_schema():
    feed = Feed()
    feed.emit(observe.event("join", node="cpu", backend="CPU", status="ready"))
    snap = feed.snap()
    for key in ("job", "job_state", "tiles", "done", "grid", "nodes", "order", "progress", "recent", "compiles", "now", "colors", "trust"):
        assert key in snap and key in SCHEMA
    node = snap["nodes"][0]
    for key in ("name", "backend", "status", "why", "tiles", "leases", "busy", "jobs_per_s",
                "witness_pass", "witness_fail", "witness_rate", "spark", "color", "compiling"):
        assert key in node and f"node.{key}" in SCHEMA


def test_observe_serves_state_and_schema_not_a_page():
    feed = Feed()
    feed.emit(observe.event("join", node="cpu", backend="CPU", status="ready"))
    srv = ObserveServer(feed, "127.0.0.1", 0)
    url = srv.start()
    try:
        port = srv.httpd.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=3) as r:
            assert r.headers["Content-Type"].startswith("application/json")
            state = json.loads(r.read().decode())
        assert state["nodes"][0]["name"] == "cpu"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/schema", timeout=3) as r:
            schema = json.loads(r.read().decode())
        assert schema["nodes"].startswith("list")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3)
        assert e.value.code == 404
        assert url.startswith("http://")
    finally:
        srv.stop()


def test_core_package_has_no_fleet_ui():
    root = pathlib.Path(oc.__file__).resolve().parent
    assert not (root / "fleet.py").exists()
    assert not (root / "web" / "fleet.html").exists()
    assert not (root / "web" / "fleet.js").exists()
    assert not (root / "web" / "fleet.css").exists()
    text = (root / "demo.py").read_text()
    assert "FleetServer" not in text and "fleet.html" not in text
    assert "ObserveServer" in text


def test_metal_probe_needs_no_apple_framework_on_linux():
    from ocompute.backends.metal import MetalBackend
    t = MetalBackend().probe()
    if sys.platform != "darwin":
        assert t.available is False
        assert "MLX" in t.reason or "Metal" in t.reason or "not" in t.reason.lower()


def test_demo_help():
    r = subprocess.run([sys.executable, "-m", "ocompute.demo", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--dashboard" in r.stdout and "--nodes" in r.stdout and "--observe" in r.stdout


def test_demo_dashboard_serves_the_same_page_over_observe():
    ui_port, observe_port = _free(), _free()
    proc = subprocess.Popen(
        [sys.executable, "-m", "ocompute.demo", "--dashboard", "--simulate", "1", "--headless",
         "--jobs", "1", "--size", "64", "--no-ps5", "--no-ring", "--pause", "0",
         "--host", "127.0.0.1", "--port", str(ui_port), "--observe-port", str(observe_port)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        html = _wait_http(f"http://127.0.0.1:{ui_port}/", timeout=60, proc=proc)
        assert "ocompute fleet" in html and "fleet.js" in html
        state = _wait_state(f"http://127.0.0.1:{observe_port}/state", timeout=30)
        assert state["nodes"], state
        assert any(n["tiles"] > 0 for n in state["nodes"])
        assert any(n["name"].startswith("node-") and n["tiles"] > 0 for n in state["nodes"])
        assert all("witness_pass" in n and "witness_fail" in n for n in state["nodes"])
        assert sum(n["witness_pass"] for n in state["nodes"]) > 0
        with urllib.request.urlopen(f"http://127.0.0.1:{ui_port}/state", timeout=3) as r:
            via_ui = json.loads(r.read().decode())
        assert {n["name"] for n in via_ui["nodes"]} == {n["name"] for n in state["nodes"]}
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err
        assert "dashboard (loopback):" in out
        assert f"http://127.0.0.1:{ui_port}/" in out
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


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


def _wait_http(url, timeout=20, proc=None):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        if proc is not None and proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"demo exited {proc.returncode} before {url}: {err}")
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                return r.read().decode()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
            time.sleep(0.1)
    extra = ""
    if proc is not None:
        proc.kill()
        out, err = proc.communicate(timeout=5)
        extra = f" demo stdout={out!r} stderr={err!r}"
    raise AssertionError(f"{url} did not answer: {last}.{extra}")


def _wait_state(url, timeout=30):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                state = json.loads(r.read().decode())
            if state.get("job_state") == "done" and state.get("nodes"):
                return state
            last = state
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError) as e:
            last = e
        time.sleep(0.2)
    raise AssertionError(f"{url} did not finish a job: {last}")
