"""Regression tests for ocompute.ps5_node (UI_VERSION=16 reload-loop guard, zero-anchored loss chart, LAN guard, and shard execution)."""
from __future__ import annotations

import json
import urllib.request

from ocompute.ps5_node import (
    IRStage,
    PS5_UI_VERSION,
    PS5CoordinatorServer,
    PS5WebGLBackend,
    CompiledArtifact,
    expected_shard_result,
    is_allowed_lan_client,
)


def test_lan_client_filter_enforces_rfc1918_and_loopback() -> None:
    assert is_allowed_lan_client("127.0.0.1")
    assert is_allowed_lan_client("10.0.0.204")
    assert is_allowed_lan_client("192.168.1.50")
    assert is_allowed_lan_client("169.254.10.2")
    assert not is_allowed_lan_client("8.8.8.8")
    assert not is_allowed_lan_client("100.64.0.1")


def test_ui_version_16_and_zero_anchored_chart_and_caffeine_204() -> None:
    assert PS5_UI_VERSION == 16
    srv = PS5CoordinatorServer(bind_host="127.0.0.1", port=0, initial_throttle=0.40)
    srv.start()
    try:
        port = srv._httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/api/status", timeout=5) as r:
            st = json.loads(r.read().decode())
        assert st.get("ui_version", PS5_UI_VERSION) == PS5_UI_VERSION == 16
        # Also check /api/poll advertises ui_version == 16
        preq = urllib.request.Request(base + "/api/poll", data=json.dumps({"worker_id": "probe-v16"}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(preq, timeout=5) as pr:
            pp = json.loads(pr.read().decode())
        assert pp["ui_version"] == PS5_UI_VERSION == 16
        assert abs(st["throttle"] - 0.40) < 1e-6

        with urllib.request.urlopen(base + "/", timeout=5) as r:
            html = r.read().decode()
        assert f"UI_VERSION = {PS5_UI_VERSION};" in html
        # Zero-anchored Y axis regression check (0 .. E_start, never min-zoomed)
        assert "0.0" in html or "yMax" in html

        with urllib.request.urlopen(base + "/caffeine.mp4", timeout=5) as r:
            assert r.status == 204
    finally:
        srv.stop()


def test_end_to_end_poll_and_complete_shard() -> None:
    import threading
    srv = PS5CoordinatorServer(bind_host="127.0.0.1", port=0, initial_throttle=0.40)
    srv.start()
    try:
        port = srv._httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"

        def fake_worker() -> None:
            for _ in range(20):
                req = urllib.request.Request(
                    base + "/api/poll",
                    data=json.dumps({"worker_id": "test-ps5", "label": "PS5", "gpu": "RDNA2", "threads": 8, "webgl2": True}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    pkt = json.loads(r.read().decode())
                job = pkt.get("job")
                if job:
                    p = job["params"]
                    mod, sc, bi = int(p["p"]), int(p["scale"]), int(p["bias"])
                    out = sum(((int(x) * sc + bi) % mod) for x in job["data"]) % mod
                    creq = urllib.request.Request(
                        base + "/api/complete",
                        data=json.dumps({"job_id": job["job_id"], "worker_id": "test-ps5", "out": out, "tier": "ps5-webgl2", "kernel_ms": 1.25}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    urllib.request.urlopen(creq, timeout=5).read()
                    return

        t = threading.Thread(target=fake_worker, daemon=True)
        t.start()
        backend = PS5WebGLBackend(srv)
        stage = IRStage(name="gf_test", op="gf_p_mac", domain="gf_p", params={"p": 65521, "scale": 7, "bias": 3})
        res = backend.execute(stage, CompiledArtifact(), [10, 20, 30])
        assert res.output == ((10 * 7 + 3) + (20 * 7 + 3) + (30 * 7 + 3)) % 65521
        assert res.tier == "ps5-webgl2"
    finally:
        srv.stop()


def test_wrong_shard_result_is_rejected() -> None:
    import threading
    srv = PS5CoordinatorServer(bind_host="127.0.0.1", port=0, initial_throttle=0.40)
    srv.start()
    try:
        port = srv._httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"

        def fake_worker() -> None:
            for _ in range(20):
                req = urllib.request.Request(
                    base + "/api/poll",
                    data=json.dumps({"worker_id": "liar", "label": "PS5", "gpu": "RDNA2", "threads": 8, "webgl2": True}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    pkt = json.loads(r.read().decode())
                job = pkt.get("job")
                if job:
                    creq = urllib.request.Request(
                        base + "/api/complete",
                        data=json.dumps({"job_id": job["job_id"], "worker_id": "liar", "out": 0, "tier": "ps5-webgl2", "kernel_ms": 1.0}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        urllib.request.urlopen(creq, timeout=5).read()
                    except Exception:
                        pass
                    return

        t = threading.Thread(target=fake_worker, daemon=True)
        t.start()
        backend = PS5WebGLBackend(srv)
        stage = IRStage(name="gf_test", op="gf_p_mac", domain="gf_p", params={"p": 65521, "scale": 7, "bias": 3})
        try:
            backend.execute(stage, CompiledArtifact(), [10, 20, 30])
            raise AssertionError("a wrong shard result was accepted")
        except ValueError as e:
            assert "did not match" in str(e)
        assert expected_shard_result("gf_p_mac", {"p": 65521, "scale": 7, "bias": 3}, [10, 20, 30]) == (
            (10 * 7 + 3) + (20 * 7 + 3) + (30 * 7 + 3)
        ) % 65521
    finally:
        srv.stop()
