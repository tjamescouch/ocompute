"""Unit tests for `scripts/check_ps5_lan.py` (strict-LAN PS5 DDP UDP 987 & hub diagnostics)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import socket
import sys
import threading
import http.server

import pytest

SCRIPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "check_ps5_lan.py"
_SPEC = importlib.util.spec_from_file_location("check_ps5_lan", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
check_ps5_lan = importlib.util.module_from_spec(_SPEC)
sys.modules["check_ps5_lan"] = check_ps5_lan
_SPEC.loader.exec_module(check_ps5_lan)


def test_strict_lan_guard_allows_rfc1918_and_rejects_wan_or_tailscale() -> None:
    assert check_ps5_lan.validate_strict_lan_ip("10.0.0.166") == "10.0.0.166"
    assert check_ps5_lan.validate_strict_lan_ip("192.168.1.42") == "192.168.1.42"
    assert check_ps5_lan.validate_strict_lan_ip("172.16.5.9") == "172.16.5.9"
    assert check_ps5_lan.validate_strict_lan_ip("127.0.0.1") == "127.0.0.1"
    assert check_ps5_lan.validate_strict_lan_ip("255.255.255.255", allow_limited_broadcast=True) == "255.255.255.255"

    # Reject public WAN IPs
    with pytest.raises(ValueError, match="non-RFC1918"):
        check_ps5_lan.validate_strict_lan_ip("8.8.8.8")

    # Reject Tailscale CGNAT & IPv6 ULA overlays
    with pytest.raises(ValueError, match="Tailscale"):
        check_ps5_lan.validate_strict_lan_ip("100.100.100.100")
    with pytest.raises(ValueError, match="Tailscale"):
        check_ps5_lan.validate_strict_lan_ip("fd7a:115c:a1e0::1")

    # Reject DNS hostnames
    with pytest.raises(ValueError, match="Invalid IP literal"):
        check_ps5_lan.validate_strict_lan_ip("playstation.example.com")


def test_parse_ddp_awake_and_standby_packets() -> None:
    awake_pkt = (
        b"HTTP/1.1 200 Ok\n"
        b"host-id:C84BD6112233\n"
        b"host-type:PS5\n"
        b"host-name:PS5-OCTOPUS\n"
        b"host-mdp-port:987\n"
        b"device-discovery-protocol-version:00030010\n"
        b"system-version:10010008\n\x00"
    )
    awake = check_ps5_lan.parse_ddp_response(awake_pkt, ("10.0.0.166", 987), rtt_ms=1.84)
    assert awake.power_state == "AWAKE"
    assert awake.status_code == 200
    assert awake.host_name == "PS5-OCTOPUS"
    assert awake.host_type == "PS5"
    assert awake.host_id == "C84BD6112233"
    assert awake.ddp_version == "00030010"

    standby_pkt = (
        b"HTTP/1.1 620 Server Standby\r\n"
        b"host-id:C84BD6112233\r\n"
        b"host-type:PS5\r\n"
        b"host-name:PS5-OCTOPUS\r\n"
        b"device-discovery-protocol-version:00030010\r\n\r\n"
    )
    standby = check_ps5_lan.parse_ddp_response(standby_pkt, ("10.0.0.166", 987), rtt_ms=2.1)
    assert standby.power_state == "STANDBY"
    assert standby.status_code == 620
    assert standby.host_name == "PS5-OCTOPUS"


def test_discover_ps5_ddp_loopback_roundtrip() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    received: list[bytes] = []

    def responder() -> None:
        srv.settimeout(2.0)
        try:
            data, addr = srv.recvfrom(1024)
            received.append(data)
            reply = (
                b"HTTP/1.1 620 Server Standby\n"
                b"host-id:AABBCCDDEEFF\n"
                b"host-type:PS5\n"
                b"host-name:JAMES-PS5\n"
                b"device-discovery-protocol-version:00030010\n"
            )
            srv.sendto(reply, addr)
        finally:
            srv.close()

    t = threading.Thread(target=responder, daemon=True)
    t.start()
    found = check_ps5_lan.discover_ps5_ddp(["127.0.0.1"], port=port, timeout_s=0.35, bind_ip="127.0.0.1")
    t.join(timeout=2.0)

    assert len(received) == 1
    assert received[0].startswith(b"SRCH * HTTP/1.1\n")
    assert b"device-discovery-protocol-version:00030010" in received[0]
    assert len(found) == 1
    assert found[0].power_state == "STANDBY"
    assert found[0].host_name == "JAMES-PS5"
    assert found[0].ip == "127.0.0.1"


def test_cli_json_and_human_report_with_ephemeral_hub(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class _StubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/status"):
                body = json.dumps({
                    "lan_only": True,
                    "ui_version": 15,
                    "build_hash": "deadbeef01",
                    "workers": {
                        "playstation-5-zen2-1a2b": {
                            "label": "PLAYSTATION 5 · ZEN2",
                            "threads": 8,
                            "webgl2": False,
                        }
                    },
                }).encode("utf-8")
                ctype = "application/json"
            else:
                body = b"<script>const UI_VERSION = 16;</script>"
                ctype = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _StubHandler)
    hub_port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        fake_resp = check_ps5_lan.PS5DdpResponse(
            ip="10.0.0.166",
            port=987,
            status_code=200,
            status_text="Ok",
            power_state="AWAKE",
            host_name="PS5-LIVINGROOM",
            host_type="PS5",
            host_id="112233445566",
            system_version="10010008",
            ddp_version="00030010",
            headers={"host-name": "PS5-LIVINGROOM"},
            rtt_ms=1.2,
        )
        monkeypatch.setattr(check_ps5_lan, "discover_ps5_ddp", lambda *a, **kw: [fake_resp])
        monkeypatch.setattr(check_ps5_lan, "probe_tcp_port", lambda *a, **kw: True)

        rc = check_ps5_lan.main([
            "--target", "10.0.0.166",
            "--broadcast", "10.0.0.255",
            "--hub-host", "127.0.0.1",
            "--hub-port", str(hub_port),
            "--json",
        ])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["power_state"] == "AWAKE"
        assert payload["device_name"] == "PS5-LIVINGROOM"
        assert payload["tcp_9295_open"] is True
        assert payload["launch_url"] == f"http://127.0.0.1:{hub_port}"
        assert payload["hub"]["reachable"] is True
        assert payload["hub"]["html_ui_version"] == 16
        assert payload["hub"]["ui_version_mismatch"] is True
        assert len(payload["hub"]["ps5_workers"]) == 1

        rc_human = check_ps5_lan.main([
            "--target", "10.0.0.166",
            "--broadcast", "10.0.0.255",
            "--hub-host", "127.0.0.1",
            "--hub-port", str(hub_port),
        ])
        assert rc_human == 0
        human_out = capsys.readouterr().out
        assert "PS5 Power State : AWAKE" in human_out
        assert "UI_VERSION MISMATCH" in human_out
        assert f"http://127.0.0.1:{hub_port}" in human_out
    finally:
        httpd.shutdown()
        httpd.server_close()
