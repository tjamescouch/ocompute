#!/usr/bin/env python3
"""Read-only LAN diagnostic for retail PlayStation 5 DDP (UDP 987) & ocompute hub entry.

Strictly adheres to RFC 1918 LAN-only boundaries (rejecting public IPs and VPN overlays
such as Tailscale 100.64.0.0/10) and performs zero-mutation discovery:
  1. UDP 987 PlayStation Device Discovery Protocol (DDP v00030010 `SRCH * HTTP/1.1`)
     distinguishing `200 Ok` (AWAKE) vs `620 Server Standby` (REST MODE) vs `OFFLINE`.
  2. TCP 9295 read-only socket connect check on the known/discovered PS5 LAN IP.
  3. Read-only `GET /api/status` check on the local plain-HTTP `ocompute` hub (`:8788`)
     and prints the exact 1-step plain-HTTP Game Base launch URL for retail PS5 WebKit.
"""

from __future__ import annotations

import argparse
import dataclasses
import ipaddress
import json
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from typing import Any

DDP_PORT = 987
PS5_REMOTE_PLAY_TCP_PORT = 9295
DDP_VERSION_PS5 = "00030010"
DDP_SEARCH_PACKET = (
    f"SRCH * HTTP/1.1\ndevice-discovery-protocol-version:{DDP_VERSION_PS5}\n"
).encode("ascii")

PRIVATE_LAN_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
)
TAILSCALE_IPV4_NET = ipaddress.ip_network("100.64.0.0/10")
TAILSCALE_IPV6_NET = ipaddress.ip_network("fd7a:115c:a1e0::/48")


def validate_strict_lan_ip(raw_ip: str, *, allow_limited_broadcast: bool = False) -> str:
    """Validate that `raw_ip` is strictly on a private local network (never WAN or VPN overlay)."""
    cleaned = raw_ip.split("%", 1)[0].strip().strip("[]")
    if cleaned.startswith("::ffff:"):
        cleaned = cleaned[7:]
    if allow_limited_broadcast and cleaned == "255.255.255.255":
        return cleaned
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid IP literal {raw_ip!r} (DNS hostnames disallowed for strict LAN guard)") from exc

    if isinstance(addr, ipaddress.IPv4Address):
        if addr in TAILSCALE_IPV4_NET:
            raise ValueError(f"Rejected VPN overlay address {cleaned} (Tailscale 100.64.0.0/10 forbidden)")
        if any(addr in net for net in PRIVATE_LAN_NETS):
            return str(addr)
        raise ValueError(f"Rejected non-RFC1918 public/external IPv4 address {cleaned}")

    if addr in TAILSCALE_IPV6_NET:
        raise ValueError(f"Rejected VPN overlay IPv6 address {cleaned} (Tailscale ULA forbidden)")
    if addr.is_loopback or addr.is_link_local or addr.is_private:
        return str(addr)
    raise ValueError(f"Rejected non-LAN IPv6 address {cleaned}")


def detect_lan_ip(peer_hint: str = "10.0.0.1") -> str:
    """Determine the primary local RFC 1918 IPv4 address via kernel routing lookup (zero packets sent)."""
    target = validate_strict_lan_ip(peer_hint)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((target, DDP_PORT))
        candidate = sock.getsockname()[0]
        if validate_strict_lan_ip(candidate) and not candidate.startswith("127."):
            return candidate
    except OSError:
        pass
    finally:
        sock.close()
    return "127.0.0.1"


def infer_subnet_broadcast(lan_ip: str) -> str:
    """Infer /24 broadcast address for a private IPv4 LAN address."""
    clean = validate_strict_lan_ip(lan_ip)
    addr = ipaddress.ip_address(clean)
    if isinstance(addr, ipaddress.IPv4Address) and not addr.is_loopback:
        net = ipaddress.ip_network(f"{clean}/24", strict=False)
        return str(net.broadcast_address)
    return "127.0.0.1"


@dataclasses.dataclass(frozen=True)
class PS5DdpResponse:
    ip: str
    port: int
    status_code: int
    status_text: str
    power_state: str  # "AWAKE" | "STANDBY" | "UNKNOWN"
    host_name: str
    host_type: str
    host_id: str
    system_version: str
    ddp_version: str
    headers: dict[str, str]
    rtt_ms: float


def parse_ddp_response(raw: bytes | str, source_addr: tuple[str, int], rtt_ms: float = 0.0) -> PS5DdpResponse:
    """Parse a PlayStation UDP 987 DDP HTTP-like response datagram."""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    cleaned = text.replace("\x00", "").strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty DDP response datagram")

    status_line = lines[0]
    parts = status_line.split(None, 2)
    if len(parts) < 2 or not parts[0].upper().startswith("HTTP/"):
        raise ValueError(f"Malformed DDP status line: {status_line!r}")
    try:
        status_code = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid DDP status code in {status_line!r}") from exc
    status_text = parts[2].strip() if len(parts) > 2 else ""

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    if status_code == 200:
        power_state = "AWAKE"
    elif status_code == 620:
        power_state = "STANDBY"
    else:
        power_state = f"STATUS_{status_code}"

    return PS5DdpResponse(
        ip=source_addr[0],
        port=source_addr[1],
        status_code=status_code,
        status_text=status_text,
        power_state=power_state,
        host_name=headers.get("host-name", "UNKNOWN"),
        host_type=headers.get("host-type", "PS5"),
        host_id=headers.get("host-id", ""),
        system_version=headers.get("system-version", ""),
        ddp_version=headers.get("device-discovery-protocol-version", ""),
        headers=headers,
        rtt_ms=round(rtt_ms, 2),
    )


def discover_ps5_ddp(
    targets: list[str],
    *,
    port: int = DDP_PORT,
    timeout_s: float = 1.5,
    bind_ip: str = "0.0.0.0",
) -> list[PS5DdpResponse]:
    """Send read-only UDP 987 `SRCH` packets to strict-LAN targets and collect unique PS5 responses."""
    validated_targets = [validate_strict_lan_ip(t, allow_limited_broadcast=True) for t in targets]
    if bind_ip != "0.0.0.0":
        validate_strict_lan_ip(bind_ip)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind((bind_ip, 0))
        t0 = time.perf_counter()
        for host in dict.fromkeys(validated_targets):
            try:
                sock.sendto(DDP_SEARCH_PACKET, (host, port))
            except OSError:
                continue

        deadline = t0 + max(0.05, timeout_s)
        by_ip: dict[str, PS5DdpResponse] = {}
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            sock.settimeout(remaining)
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                break
            except OSError:
                break

            try:
                validate_strict_lan_ip(addr[0])
                parsed = parse_ddp_response(data, addr, rtt_ms=(time.perf_counter() - t0) * 1000.0)
            except ValueError:
                continue
            by_ip[parsed.ip] = parsed

        return sorted(by_ip.values(), key=lambda r: r.ip)
    finally:
        sock.close()


def probe_tcp_port(ip: str, port: int = PS5_REMOTE_PLAY_TCP_PORT, timeout_s: float = 0.6) -> bool:
    """Read-only TCP 3-way handshake check against a strict-LAN IP."""
    clean_ip = validate_strict_lan_ip(ip)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(max(0.05, timeout_s))
    try:
        return sock.connect_ex((clean_ip, port)) == 0
    except OSError:
        return False
    finally:
        sock.close()


def check_hub_status(hub_ip: str, hub_port: int = 8788, timeout_s: float = 1.2) -> dict[str, Any]:
    """Read-only check of the local plain-HTTP ocompute coordinator `/api/status`."""
    clean_ip = validate_strict_lan_ip(hub_ip)
    url = f"http://{clean_ip}:{hub_port}/api/status"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            workers = payload.get("workers") or {}
            ps5_workers = [
                {"id": wid, **info}
                for wid, info in workers.items()
                if "PLAYSTATION" in str(info.get("label", "")).upper()
                or "PS5" in str(info.get("label", "")).upper()
            ]
            ui_ver = payload.get("ui_version")
            bhash = payload.get("build_hash")
            html_ui_ver: int | None = None
            if bhash:
                try:
                    html_url = f"http://{clean_ip}:{hub_port}/?b={bhash}"
                    with urllib.request.urlopen(html_url, timeout=timeout_s) as hresp:
                        html_txt = hresp.read(16384).decode("utf-8", errors="replace")
                        m = re.search(r"\bconst\s+UI_VERSION\s*=\s*(\d+)\s*;", html_txt)
                        if m:
                            html_ui_ver = int(m.group(1))
                except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                    pass
            mismatch = (
                ui_ver is not None
                and html_ui_ver is not None
                and int(ui_ver) != int(html_ui_ver)
            )
            return {
                "reachable": True,
                "status_url": url,
                "ui_version": ui_ver,
                "html_ui_version": html_ui_ver,
                "ui_version_mismatch": mismatch,
                "build_hash": bhash,
                "active_workers_count": len(workers),
                "ps5_workers": ps5_workers,
            }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {
            "reachable": False,
            "status_url": url,
            "error": str(exc),
            "active_workers_count": 0,
            "ps5_workers": [],
        }


def build_diagnostic_report(
    *,
    target_ip: str = "10.0.0.166",
    broadcast_ip: str | None = None,
    hub_ip: str | None = None,
    hub_port: int = 8788,
    timeout_s: float = 1.5,
) -> dict[str, Any]:
    """Run full read-only PS5 LAN discovery + TCP 9295 + plain-HTTP hub diagnostic."""
    clean_target = validate_strict_lan_ip(target_ip)
    local_ip = validate_strict_lan_ip(hub_ip) if hub_ip else detect_lan_ip(clean_target)
    bcast = (
        validate_strict_lan_ip(broadcast_ip, allow_limited_broadcast=True)
        if broadcast_ip
        else infer_subnet_broadcast(local_ip)
    )

    probe_targets = [clean_target]
    if bcast not in probe_targets:
        probe_targets.append(bcast)

    ddp_devices = discover_ps5_ddp(probe_targets, timeout_s=timeout_s)
    matched = next((d for d in ddp_devices if d.ip == clean_target), None)
    if matched is None and ddp_devices:
        matched = ddp_devices[0]

    effective_ps5_ip = matched.ip if matched else clean_target
    tcp_9295_open = probe_tcp_port(effective_ps5_ip, PS5_REMOTE_PLAY_TCP_PORT, timeout_s=min(0.75, timeout_s))

    if matched is not None:
        power_state = matched.power_state
        device_name = matched.host_name
        host_type = matched.host_type
        system_version = matched.system_version
        ddp_status = f"{matched.status_code} {matched.status_text}".strip()
    elif tcp_9295_open:
        power_state = "TCP_9295_REACHABLE"
        device_name = "UNKNOWN (UDP 987 filtered)"
        host_type = "PS5"
        system_version = ""
        ddp_status = "NO_UDP_987_RESPONSE"
    else:
        power_state = "OFFLINE"
        device_name = "UNREACHABLE"
        host_type = "PS5"
        system_version = ""
        ddp_status = "NO_RESPONSE"

    launch_url = f"http://{local_ip}:{hub_port}"
    hub_info = check_hub_status(local_ip, hub_port=hub_port)

    if power_state == "AWAKE":
        next_step = (
            f"PS5 is AWAKE at {effective_ps5_ip} ({device_name}). Send `{launch_url}` in a PSN Game Base "
            f"message and tap it on the PS5 (use plain HTTP :{hub_port}; PS5 WebView blocks self-signed HTTPS :8790)."
        )
    elif power_state == "STANDBY":
        next_step = (
            f"PS5 is in REST MODE (`620 Server Standby`) at {effective_ps5_ip} ({device_name}). "
            f"Wake the console to a solid white LED first (PS5 suspends WebKit timers/sockets in Rest Mode), "
            f"then open `{launch_url}`."
        )
    elif power_state == "TCP_9295_REACHABLE":
        next_step = (
            f"PS5 TCP 9295 responded at {effective_ps5_ip}, though UDP 987 broadcast/unicast was not returned. "
            f"Open `{launch_url}` via PSN Game Base message."
        )
    else:
        next_step = (
            f"No PS5 detected on {clean_target} or {bcast} (UDP 987 empty, TCP 9295 closed/unreachable). "
            f"Verify console AC power / LED state (see PS5-002 Safe Mode checklist) and LAN settings, "
            f"then open `{launch_url}` once awake."
        )

    return {
        "power_state": power_state,
        "ps5_ip": effective_ps5_ip,
        "target_ip": clean_target,
        "broadcast_ip": bcast,
        "device_name": device_name,
        "host_type": host_type,
        "system_version": system_version,
        "ddp_status": ddp_status,
        "tcp_9295_open": tcp_9295_open,
        "discovered_devices": [dataclasses.asdict(d) for d in ddp_devices],
        "hub_lan_ip": local_ip,
        "launch_url": launch_url,
        "https_warning": (
            "Use plain HTTP (:8788), NOT self-signed HTTPS (:8790): retail PS5 SceWebKit rejects "
            "untrusted TLS certs with no UI bypass button."
        ),
        "hub": hub_info,
        "next_step": next_step,
    }


def format_human_report(report: dict[str, Any]) -> str:
    """Format diagnostic report as a crisp terminal summary."""
    hub = report["hub"]
    if hub.get("reachable"):
        warn = (
            f" [WARNING: UI_VERSION MISMATCH html={hub.get('html_ui_version')} != api={hub.get('ui_version')} -> RELOAD LOOP!]"
            if hub.get("ui_version_mismatch")
            else ""
        )
        hub_line = (
            f"ONLINE ({hub['active_workers_count']} worker(s), ui_v={hub.get('ui_version')}, "
            f"build={hub.get('build_hash')}){warn}"
        )
    else:
        hub_line = f"OFFLINE ({hub.get('error', 'unreachable')})"
    lines = [
        "=== OCOMPUTE // RETAIL PS5 LAN DIAGNOSTIC (READ-ONLY) ===",
        f"PS5 Power State : {report['power_state']} (DDP: {report['ddp_status']})",
        f"PS5 LAN IP      : {report['ps5_ip']} (probed {report['target_ip']} + {report['broadcast_ip']})",
        f"PS5 Device Name : {report['device_name']} ({report['host_type']}"
        + (f", fw={report['system_version']}" if report["system_version"] else "")
        + ")",
        f"TCP 9295 Probe  : {'OPEN' if report['tcp_9295_open'] else 'CLOSED / UNREACHABLE'}",
        f"Coordinator Hub : {hub_line}",
        f"1-Step PS5 URL  : {report['launch_url']}  [PLAIN HTTP REQUIRED — DO NOT USE SELF-SIGNED HTTPS :8790]",
        f"Action          : {report['next_step']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only LAN DDP (UDP 987) + TCP 9295 diagnostic for retail PlayStation 5 ocompute worker."
    )
    parser.add_argument("--target", default="10.0.0.166", help="Known/expected PS5 RFC1918 LAN IP (default: 10.0.0.166)")
    parser.add_argument("--broadcast", default=None, help="Optional /24 LAN broadcast IP (default: inferred from LAN IP)")
    parser.add_argument("--hub-host", default=None, help="Local ocompute hub RFC1918 LAN IP (default: auto-detected)")
    parser.add_argument("--hub-port", type=int, default=8788, help="Plain-HTTP ocompute hub port (default: 8788)")
    parser.add_argument("--timeout", type=float, default=1.5, help="UDP DDP discovery wait timeout in seconds (default: 1.5)")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    args = parser.parse_args(argv)

    try:
        report = build_diagnostic_report(
            target_ip=args.target,
            broadcast_ip=args.broadcast,
            hub_ip=args.hub_host,
            hub_port=args.hub_port,
            timeout_s=args.timeout,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_human_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
