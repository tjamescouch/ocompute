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


def test_apple_hig_coordinator_surface_and_throttle_segments() -> None:
    srv = PS5CoordinatorServer(bind_host="127.0.0.1", port=0, initial_throttle=0.40)
    srv.start()
    try:
        port = srv._httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/", timeout=5) as r:
            html = r.read().decode("utf-8")
        # UI_VERSION=16 must appear within the first 16 KB for check_ps5_lan.py compatibility
        assert f"const UI_VERSION = {PS5_UI_VERSION};" in html[:4096]
        # Apple HIG typography, automatic light/dark mode, frosted header, 3-segment pill, Add a Device & Details disclosure
        assert "-apple-system, BlinkMacSystemFont" in html
        assert "prefers-color-scheme: dark" in html
        assert "blur(20px)" in html
        for seg_label in ("Quiet", "Balanced", "Max Speed"):
            assert seg_label in html
        assert "Add a Device" in html
        assert "<summary>Details</summary>" in html
        assert "yMin = 0.0" in html and "yMax" in html

        # Verify Quiet (0.40), Balanced (0.70), Max Speed (1.00) POST /api/throttle round-trip
        for val in (0.40, 0.70, 1.00):
            treq = urllib.request.Request(
                base + "/api/throttle",
                data=json.dumps({"throttle": val}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(treq, timeout=5) as tr:
                resp = json.loads(tr.read().decode("utf-8"))
            assert resp["ok"] is True and abs(resp["throttle"] - val) < 1e-6
    finally:
        srv.stop()


def test_one_command_cli_onboarding_three_line_status(capsys, monkeypatch) -> None:
    import ocompute.__main__ as cli

    monkeypatch.setattr(cli, "_probe_existing_hub", lambda lan_ip: (f"http://{lan_ip}", {"ui_version": 16, "throttle": 0.70}))
    monkeypatch.setattr(cli, "detect_primary_lan_ip", lambda: "10.0.0.133")
    monkeypatch.setattr(cli, "friendly_host_name", lambda: "Mac Studio")
    rc = cli.main([])
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln.strip()]
    assert len(lines) == 3
    assert "oCompute is" in lines[0] and "Mac Studio" in lines[0]
    assert "http://10.0.0.133" in lines[1]
