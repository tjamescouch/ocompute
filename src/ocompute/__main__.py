"""One-command Apple-clean CLI entry point for oCompute (`python3 -m ocompute`)."""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import urllib.error
import urllib.request
from typing import Any

from .ps5_node import PS5CoordinatorServer, _macos_thermal_label, detect_primary_lan_ip


def friendly_host_name() -> str:
    """Return a friendly Apple device name for this machine."""
    cores = os.cpu_count() or 4
    node = (platform.node() or "").lower()
    if platform.system() == "Darwin":
        if "studio" in node or cores >= 20:
            return "Mac Studio"
        if "air" in node:
            return "MacBook Air"
        if "book" in node or "mbp" in node or cores >= 10:
            return "MacBook Pro"
        return "Mac"
    return platform.node() or "Local Host"


def _probe_existing_hub(lan_ip: str) -> tuple[str, dict[str, Any]] | None:
    """Check whether an oCompute hub is already serving locally on :80 or :8788."""
    for port in (80, 8788):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.45) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict) and "ui_version" in data:
                    url = f"http://{lan_ip}" if port == 80 else f"http://{lan_ip}:{port}"
                    return url, data
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue
    return None


def _speed_word(throttle: float) -> str:
    if throttle <= 0.52:
        return "Quiet"
    if throttle <= 0.85:
        return "Balanced"
    return "Max Speed"


def format_onboarding_lines(host_name: str, url: str, *, speed: str = "Balanced", running_here: bool = False) -> str:
    """Format a clean 3-line Apple-style status and local URL summary."""
    _, t_lbl = _macos_thermal_label()
    state = "Cool & Ready" if t_lbl in ("NOMINAL", "FAIR") else "Quiet Cooling"
    third = (
        "Add any Mac, iPhone, iPad, or PS5 by opening that address (Control-C to stop)."
        if running_here
        else "Add any Mac, iPhone, iPad, or PS5 by opening that address on your local network."
    )
    return "\n".join([
        f"oCompute is {state} on {host_name} ({speed} mode).",
        f"Local address: {url}",
        third,
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ocompute",
        description="Start oCompute or show your local device hub address.",
    )
    parser.add_argument("--port", type=int, default=8788, help="Local HTTP port if starting a new hub (default: 8788)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address when starting a new hub (default: 0.0.0.0)")
    parser.add_argument("--status", action="store_true", help="Print status and exit without blocking")
    parser.add_argument("--once", action="store_true", help="Start or check hub, print 3-line status, and exit cleanly")
    args = parser.parse_args(argv)

    lan_ip = detect_primary_lan_ip()
    host_name = friendly_host_name()

    existing = _probe_existing_hub(lan_ip)
    if existing is not None:
        url, st = existing
        speed = _speed_word(float(st.get("throttle", 0.70)))
        print(format_onboarding_lines(host_name, url, speed=speed, running_here=False), flush=True)
        return 0

    if args.status:
        fallback_url = f"http://{lan_ip}:{args.port}"
        print(format_onboarding_lines(host_name, fallback_url, speed="Balanced", running_here=False), flush=True)
        return 0

    try:
        srv = PS5CoordinatorServer(bind_host=args.host, port=args.port, initial_throttle=0.70)
        url = srv.start()
    except OSError:
        srv = PS5CoordinatorServer(bind_host=args.host, port=0, initial_throttle=0.70)
        url = srv.start()

    try:
        print(format_onboarding_lines(host_name, url, speed="Balanced", running_here=not args.once), flush=True)
        if args.once:
            return 0
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 0
    finally:
        srv.stop()


if __name__ == "__main__":
    raise SystemExit(main())
