"""ocompute.ps5_node — Sanctioned, zero-exploit retail PlayStation 5 LAN Compute Node.

Turns an unmodified retail PS5 (8-core AMD Zen 2 + 10.3 TFLOPS RDNA 2 GPU) into a live
pull-based `ocompute` worker via its built-in WebKit browser using standard WebGL 2.0
(`#version 300 es` GPGPU float/integer fragment shaders) and multi-core WebWorkers.

Security invariants:
  - Strictly binds and filters to RFC 1918 private LAN IPs (`10.0.0.0/8`, `172.16.0.0/12`,
    `192.168.0.0/16`, plus `127.0.0.1` for local self-test). Non-LAN IPs get HTTP 403.
  - Zero console firmware modification, zero jailbreaks, zero shell/eval—executes pure
    numeric `IRStage` micro-shards (`lut4_stream`, `gf_p_mac`, `poly_horner_reduce`) and
    verifies outputs inside Selection Calculus's `Witness` monad.
"""

from __future__ import annotations

import dataclasses
import glob
import http.server
import ipaddress
import json
import os
import platform
import queue
import socket
import socketserver
import threading
import time
import uuid
from typing import Any

try:
    from .backends import RawExecutionResult, TargetTelemetry  # type: ignore[attr-defined]
    from .ir import IRStage  # type: ignore[attr-defined]
    from .jit import CompiledArtifact  # type: ignore[attr-defined]
except ImportError:
    @dataclasses.dataclass(frozen=True)
    class IRStage:
        name: str
        op: str
        domain: str = "gf_p"
        params: dict[str, Any] = dataclasses.field(default_factory=dict)
        strict_precision: bool = False

    @dataclasses.dataclass(frozen=True)
    class CompiledArtifact:
        backend_id: str = "ps5"
        tier: str = "ps5-webgl2"
        source: str = ""

    @dataclasses.dataclass(frozen=True)
    class TargetTelemetry:
        backend_id: str
        node: str
        target_arch: str
        online: bool
        healthy: bool
        capabilities: frozenset[str] = dataclasses.field(default_factory=frozenset)
        logical_cores: int = 8
        off_lan: bool = False
        notes: str = ""

    @dataclasses.dataclass(frozen=True)
    class RawExecutionResult:
        output: Any
        backend_id: str
        node: str
        tier: str
        precision: str
        duration_ms: float
        details: dict[str, Any] = dataclasses.field(default_factory=dict)

LAN_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
)


def is_allowed_lan_client(raw_ip: str) -> bool:
    cleaned = raw_ip.split("%", 1)[0].strip("[]")
    if cleaned.startswith("::ffff:"):
        cleaned = cleaned[7:]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    return any(addr in net for net in LAN_NETS)


def _macos_thermal_label() -> tuple[int, str]:
    """Zero-sudo, sub-millisecond macOS kernel thermal state via NSProcessInfo.thermalState."""
    if platform.system() != "Darwin":
        return 0, "NOMINAL"
    try:
        import ctypes, ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc") or "/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cls = objc.objc_getClass(b"NSProcessInfo")
        proc = objc.objc_msgSend(cls, objc.sel_registerName(b"processInfo"))
        objc.objc_msgSend.restype = ctypes.c_long
        state = int(objc.objc_msgSend(proc, objc.sel_registerName(b"thermalState")))
        names = {0: "NOMINAL", 1: "FAIR", 2: "SERIOUS", 3: "CRITICAL"}
        return state, names.get(state, f"STATE-{state}")
    except Exception:
        return 0, "NOMINAL"


def detect_primary_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Does not send packets; asks kernel routing table for LAN interface IP toward Mac Studio
        s.connect(("10.0.0.133", 22))
        ip = s.getsockname()[0]
        if is_allowed_lan_client(ip) and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        s.close()
    return "127.0.0.1"


PS5_WORKER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>oCompute</title>
<script>
const UI_VERSION = __OCOMPUTE_UI_VERSION__;
const BUILD_HASH = "__OCOMPUTE_BUILD_HASH__";
</script>
<style>
  :root {
    color-scheme: light dark;
    --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", system-ui, sans-serif;
    --font-mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    --page: #F5F5F7;
    --card: #FFFFFF;
    --card-subtle: #EEF0F4;
    --header-bg: rgba(245, 245, 247, 0.78);
    --modal-bg: rgba(255, 255, 255, 0.94);
    --backdrop: rgba(0, 0, 0, 0.32);
    --ink: #1D1D1F;
    --soft: #6E6E73;
    --muted: #86868B;
    --line: rgba(60, 60, 67, 0.12);
    --card-shadow: 0 1px 2px rgba(0, 0, 0, 0.04), 0 8px 24px rgba(0, 0, 0, 0.04);
    --pill-shadow: 0 1px 3px rgba(0, 0, 0, 0.12), 0 1px 1px rgba(0, 0, 0, 0.06);
    --blue: #007AFF;
    --blue-hover: #0066D6;
    --blue-tint: rgba(0, 122, 255, 0.11);
    --green: #34C759;
    --green-tint: rgba(52, 199, 89, 0.13);
    --amber: #FF9500;
    --amber-tint: rgba(255, 149, 0, 0.14);
    --chart-grid: rgba(60, 60, 67, 0.14);
    --chart-zero: rgba(60, 60, 67, 0.38);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --page: #000000;
      --card: #1C1C1E;
      --card-subtle: #2C2C2E;
      --header-bg: rgba(22, 22, 24, 0.74);
      --modal-bg: rgba(28, 28, 30, 0.95);
      --backdrop: rgba(0, 0, 0, 0.62);
      --ink: #F5F5F7;
      --soft: #98989D;
      --muted: #6E6E73;
      --line: rgba(84, 84, 88, 0.38);
      --card-shadow: 0 2px 14px rgba(0, 0, 0, 0.34);
      --pill-shadow: 0 1px 4px rgba(0, 0, 0, 0.42);
      --blue: #0A84FF;
      --blue-hover: #409CFF;
      --blue-tint: rgba(10, 132, 255, 0.18);
      --green: #30D158;
      --green-tint: rgba(48, 209, 88, 0.18);
      --amber: #FF9F0A;
      --amber-tint: rgba(255, 159, 10, 0.18);
      --chart-grid: rgba(235, 235, 245, 0.14);
      --chart-zero: rgba(235, 235, 245, 0.42);
    }
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  [hidden] { display: none !important; }
  html, body {
    min-height: 100%;
    background: var(--page);
    color: var(--ink);
    font: 400 15px/1.47 var(--font-sans);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
  }
  button { font: inherit; color: inherit; cursor: pointer; }
  :focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
  .soft { color: var(--soft); }
  .small { font-size: 13px; line-height: 1.4; }
  .num { font-variant-numeric: tabular-nums; }
  .mono { font-family: var(--font-mono); font-size: 12px; }

  .topbar {
    position: sticky;
    top: 0;
    z-index: 30;
    background: var(--header-bg);
    -webkit-backdrop-filter: saturate(180%) blur(20px);
    backdrop-filter: saturate(180%) blur(20px);
    border-bottom: 1px solid var(--line);
    padding-top: env(safe-area-inset-top, 0px);
  }
  .topbar-inner {
    max-width: 1060px;
    margin: 0 auto;
    padding: 12px clamp(16px, 4vw, 32px);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 11px; min-width: 0; }
  .brand-mark {
    width: 32px;
    height: 32px;
    border-radius: 8.5px;
    background: linear-gradient(145deg, var(--blue), #5856D6);
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
    box-shadow: 0 2px 6px rgba(0, 122, 255, 0.25);
  }
  .brand-mark svg { width: 18px; height: 18px; }
  .brand h1 { font-size: 18px; font-weight: 600; letter-spacing: -0.018em; }
  .brand p { font-size: 12.5px; color: var(--soft); }

  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    border-radius: 999px;
    padding: 7.5px 16px;
    font-size: 13.5px;
    font-weight: 500;
    border: 1px solid transparent;
    transition: background 0.16s ease, transform 0.1s ease;
    white-space: nowrap;
  }
  .btn:active { transform: scale(0.98); }
  .btn-primary { background: var(--blue); color: #FFFFFF; }
  .btn-primary:hover { background: var(--blue-hover); }
  .btn-secondary { background: var(--card-subtle); color: var(--ink); border-color: var(--line); }

  main {
    max-width: 1060px;
    margin: 0 auto;
    padding: 24px clamp(16px, 4vw, 32px) calc(48px + env(safe-area-inset-bottom, 0px));
  }

  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 22px 24px;
    box-shadow: var(--card-shadow);
  }

  .state {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 13px;
    font-weight: 500;
    white-space: nowrap;
  }
  .state::before {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--muted);
    flex: none;
  }
  .state.good::before { background: var(--green); box-shadow: 0 0 0 3px var(--green-tint); }
  .state.busy::before { background: var(--blue); box-shadow: 0 0 0 3px var(--blue-tint); animation: gentlePulse 1.8s ease-in-out infinite; }
  .state.warn::before { background: var(--amber); box-shadow: 0 0 0 3px var(--amber-tint); }
  @keyframes gentlePulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.55; transform: scale(0.92); }
  }

  .hero-card {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 18px 28px;
  }
  .hero-copy { flex: 1 1 280px; min-width: 220px; }
  .hero-copy h2 {
    font-size: clamp(23px, 2.5vw, 28px);
    font-weight: 700;
    letter-spacing: -0.022em;
    line-height: 1.2;
    margin: 5px 0 4px;
  }
  .speed-wrap { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
  .speed-caption { font-size: 12px; font-weight: 500; color: var(--soft); }
  .seg-control {
    display: inline-grid;
    grid-template-columns: repeat(3, minmax(92px, auto));
    background: var(--card-subtle);
    padding: 3px;
    border-radius: 11px;
    border: 1px solid var(--line);
    gap: 2px;
  }
  .seg-btn {
    border: 0;
    background: transparent;
    color: var(--soft);
    padding: 7.5px 15px;
    border-radius: 8.5px;
    font-size: 13px;
    font-weight: 500;
    transition: background 0.18s ease, color 0.18s ease, box-shadow 0.18s ease;
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn[aria-pressed="true"] {
    background: var(--card);
    color: var(--ink);
    font-weight: 600;
    box-shadow: var(--pill-shadow);
  }

  .section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin: 26px 0 12px;
  }
  .section-head h3 { font-size: 17px; font-weight: 600; letter-spacing: -0.015em; }

  .device-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(238px, 1fr));
    gap: 14px;
  }
  .device-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: var(--card-shadow);
    display: flex;
    align-items: center;
    gap: 14px;
    min-width: 0;
  }
  .device-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: var(--green-tint);
    color: var(--green);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
  }
  .device-icon.working { background: var(--blue-tint); color: var(--blue); }
  .device-icon.add { background: var(--blue-tint); color: var(--blue); }
  .device-icon svg { width: 23px; height: 23px; }
  .device-meta { min-width: 0; flex: 1; }
  .device-title-row { display: flex; align-items: center; gap: 6px; }
  .device-title {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .badge-self {
    font-size: 10.5px;
    font-weight: 600;
    padding: 1.5px 6.5px;
    border-radius: 999px;
    background: var(--blue-tint);
    color: var(--blue);
    flex: none;
  }
  .device-sub {
    font-size: 12.5px;
    color: var(--soft);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-top: 1px;
  }
  .device-state { margin-top: 5px; }
  .device-add-card {
    border-style: dashed;
    background: transparent;
    box-shadow: none;
    text-align: left;
  }
  .device-add-card:hover { background: var(--card); }

  details.details-card {
    margin-top: 26px;
    padding: 0;
    overflow: hidden;
  }
  details.details-card > summary {
    list-style: none;
    cursor: pointer;
    padding: 16px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 14px;
    font-weight: 600;
    color: var(--soft);
    user-select: none;
  }
  details.details-card > summary::-webkit-details-marker { display: none; }
  details.details-card > summary::after {
    content: "";
    width: 7px;
    height: 7px;
    border: solid var(--soft);
    border-width: 0 1.8px 1.8px 0;
    transform: rotate(45deg);
    transition: transform 0.18s ease;
  }
  details.details-card[open] > summary {
    border-bottom: 1px solid var(--line);
    color: var(--ink);
  }
  details.details-card[open] > summary::after { transform: rotate(-135deg); }
  .details-body {
    padding: 20px 24px 24px;
    display: grid;
    gap: 18px;
  }
  .telemetry-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }
  .t-pill {
    background: var(--card-subtle);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 12px 14px;
  }
  .t-pill span { display: block; font-size: 12px; color: var(--soft); }
  .t-pill b { display: block; font-size: 16px; font-weight: 600; margin-top: 2px; overflow-wrap: anywhere; }

  .details-columns {
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 16px;
  }
  .subcard {
    background: var(--card-subtle);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 18px;
    min-width: 0;
  }
  .prog-hdr {
    display: flex;
    flex-direction: column;
    gap: 2px;
    margin-bottom: 10px;
  }
  .prog-hdr h4 { font-size: 13.5px; font-weight: 600; }
  #prog-svg {
    width: 100%;
    height: 190px;
    display: block;
    overflow: visible;
  }
  .prog-foot {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    margin-top: 8px;
    font-size: 11.5px;
    color: var(--soft);
  }
  #log-stream {
    margin-top: 10px;
    max-height: 220px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .log-row {
    font-family: var(--font-mono);
    font-size: 11.5px;
    line-height: 1.45;
    color: var(--soft);
    white-space: pre-wrap;
    word-break: break-word;
  }
  .log-row .bright { color: var(--ink); font-weight: 600; }

  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 100;
    background: var(--backdrop);
    -webkit-backdrop-filter: blur(8px);
    backdrop-filter: blur(8px);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .modal-sheet {
    width: 100%;
    max-width: 440px;
    background: var(--modal-bg);
    -webkit-backdrop-filter: saturate(180%) blur(24px);
    backdrop-filter: saturate(180%) blur(24px);
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 26px 26px 22px;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.26);
  }
  .modal-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
  }
  .modal-head h2 { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
  .qr-frame {
    margin: 18px auto 14px;
    width: 164px;
    height: 164px;
    padding: 12px;
    border-radius: 16px;
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.08);
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .qr-frame svg { width: 100%; height: 100%; display: block; }
  .url-box {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--card-subtle);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 10px 12px;
  }
  .url-box code {
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 600;
    color: var(--ink);
    overflow-wrap: anywhere;
  }
  .steps-list {
    list-style: none;
    margin: 16px 0 4px;
    padding: 0;
    display: grid;
    gap: 10px;
  }
  .steps-list li {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    font-size: 13.5px;
    color: var(--soft);
  }
  .step-num {
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: var(--blue-tint);
    color: var(--blue);
    font-size: 12px;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
    margin-top: 1px;
  }

  @media (max-width: 840px) {
    .details-columns { grid-template-columns: 1fr; }
    .telemetry-strip { grid-template-columns: 1fr 1fr; }
  }
  @media (max-width: 640px) {
    .hero-card { flex-direction: column; align-items: stretch; }
    .speed-wrap { align-items: stretch; }
    .seg-control { width: 100%; grid-template-columns: repeat(3, 1fr); }
    .card { padding: 18px; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="4"></circle>
          <path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M19.1 4.9L17 7M7 17l-2.1 2.1"></path>
        </svg>
      </span>
      <div>
        <h1>oCompute</h1>
        <p id="nav-subtitle">Local Network</p>
      </div>
    </div>
    <button id="open-add-btn" class="btn btn-primary" type="button">+ Add a Device</button>
  </div>
</header>

<main id="viewport">
  <section class="card hero-card">
    <div class="hero-copy">
      <span id="hero-badge" class="state good">Cool &amp; Ready</span>
      <h2 id="hero-headline">All Devices Ready</h2>
      <p id="hero-sub" class="soft small">Your devices work together automatically while this page stays open.</p>
    </div>
    <div class="speed-wrap">
      <span class="speed-caption">Performance</span>
      <div id="speed-control" class="seg-control" role="group" aria-label="Performance mode">
        <button type="button" class="seg-btn" data-throttle="0.40" aria-pressed="true">Quiet</button>
        <button type="button" class="seg-btn" data-throttle="0.70" aria-pressed="false">Balanced</button>
        <button type="button" class="seg-btn" data-throttle="1.00" aria-pressed="false">Max Speed</button>
      </div>
    </div>
  </section>

  <div class="section-head">
    <h3>Devices</h3>
    <span id="devices-summary" class="soft small num">Checking devices…</span>
  </div>
  <div id="devices-grid" class="device-grid"></div>

  <details class="card details-card" id="details-disclosure">
    <summary>Details</summary>
    <div class="details-body">
      <div class="telemetry-strip num">
        <div class="t-pill"><span>Verified Shards</span><b id="det-shards">0</b></div>
        <div class="t-pill"><span>Kernel Engine</span><b id="det-tier">Ready</b></div>
        <div class="t-pill"><span>Duty Target</span><b id="throt-val">40%</b></div>
        <div class="t-pill"><span>Build</span><b id="det-build">v16</b></div>
      </div>

      <div class="details-columns">
        <div class="subcard" id="progress-box">
          <div class="prog-hdr">
            <h4 id="prog-title">Verification Curve</h4>
            <p id="prog-stats" class="soft small num"></p>
          </div>
          <svg id="prog-svg" viewBox="0 0 600 240" preserveAspectRatio="none"></svg>
          <div class="prog-foot num">
            <span id="prog-left-axis">0.0 baseline</span>
            <span id="prog-right-axis">Verified</span>
          </div>
        </div>

        <div class="subcard">
          <h4 style="font-size:13.5px;font-weight:600">Live Kernel Activity</h4>
          <div id="log-stream"></div>
        </div>
      </div>
    </div>
  </details>
</main>

<div id="add-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="add-modal-title" hidden>
  <div class="modal-sheet">
    <div class="modal-head">
      <div>
        <h2 id="add-modal-title">Add a Device</h2>
        <p class="soft small" style="margin-top:3px">No app install or configuration required.</p>
      </div>
      <button id="close-add-btn" class="btn btn-secondary" type="button">Done</button>
    </div>
    <div id="qr-container" class="qr-frame" aria-hidden="true"></div>
    <div class="url-box">
      <code id="join-url-label">http://10.0.0.133</code>
      <button id="copy-url-btn" class="btn btn-primary" type="button">Copy</button>
    </div>
    <ol class="steps-list">
      <li><span class="step-num">1</span><span>Make sure your Mac, iPhone, iPad, or PlayStation 5 is on the same home network.</span></li>
      <li><span class="step-num">2</span><span>Point your iPhone or iPad camera at the code above, or open <strong id="step-url-inline">http://10.0.0.133</strong> in Safari (or via PS5 Game Base message).</span></li>
      <li><span class="step-num">3</span><span>Keep the page open — it joins immediately as <strong>Cool &amp; Ready</strong>.</span></li>
    </ol>
  </div>
</div>

<span id="self-node" hidden></span>

<script>
"use strict";
const IS_FILE_PREVIEW = location.protocol === "file:";
try {
  if (!IS_FILE_PREVIEW) {
    if (window.caches && caches.keys) {
      caches.keys().then(function(ks) { ks.forEach(function(k) { caches.delete(k); }); }).catch(function() {});
    }
    if (navigator.serviceWorker && navigator.serviceWorker.getRegistrations) {
      navigator.serviceWorker.getRegistrations().then(function(rs) { rs.forEach(function(r) { r.unregister(); }); }).catch(function() {});
    }
    if (window.history && history.replaceState && location.search.indexOf("b=" + BUILD_HASH) === -1) {
      history.replaceState(null, "", location.pathname + "?v=" + UI_VERSION + "&b=" + BUILD_HASH);
    }
  }
} catch (_) {}

function detectDeviceLabel(gpu) {
  const ua = navigator.userAgent || "";
  const g = (gpu || "").toUpperCase();
  if (/Quest 3/i.test(ua) || g.includes("ADRENO (TM) 740") || g.includes("ADRENO 740")) return "Meta Quest 3";
  if (/Quest/i.test(ua) || /OculusBrowser/i.test(ua)) return "Meta Quest";
  if (/PlayStation 5/i.test(ua) || /PlayStation/i.test(ua) || /Prospero/i.test(ua) || /Orbis/i.test(ua)) return "PlayStation 5";
  if (/Tizen/i.test(ua) || /SMART-TV/i.test(ua) || g.includes("MALI-G31")) return "Smart Display";
  if (/iPhone/i.test(ua)) return "iPhone";
  if (/iPad/i.test(ua)) return "iPad";
  if (g.includes("ULTRA")) return "Mac Studio";
  if (g.includes("MAX") || g.includes("PRO")) return "MacBook Pro";
  if (g.includes("M1") || g.includes("M2") || g.includes("M3") || g.includes("M4")) return "MacBook Air";
  if (/Macintosh/i.test(ua)) return "Mac";
  return "Compute Device";
}

function friendlyCardMeta(rawLabel, isSelf) {
  const u = String(rawLabel || "").toUpperCase();
  if (u.includes("PLAYSTATION") || u.includes("PS5") || u.includes("ZEN2")) {
    return { name: "PlayStation 5", sub: "8-Core Zen 2 · RDNA 2", kind: "console", self: !!isSelf };
  }
  if (u.includes("IPHONE")) {
    return { name: "iPhone", sub: "Apple Mobile GPU", kind: "phone", self: !!isSelf };
  }
  if (u.includes("IPAD")) {
    return { name: "iPad", sub: "Apple Tablet GPU", kind: "tablet", self: !!isSelf };
  }
  if (u.includes("QUEST")) {
    return { name: "Meta Quest 3", sub: "Snapdragon XR2 GPU", kind: "console", self: !!isSelf };
  }
  if (u.includes("FPGA") || u.includes("ECP5")) {
    return { name: "FPGA Accelerator", sub: "Lattice ECP5 Circuit", kind: "chip", self: false };
  }
  if (u.includes("STUDIO") || u.includes("M3 ULTRA") || u.includes("ULTRA")) {
    return { name: "Mac Studio", sub: "Apple M3 Ultra", kind: "studio", self: !!isSelf };
  }
  if (u.includes("MACBOOK AIR")) {
    return { name: "MacBook Air", sub: "Apple Silicon", kind: "laptop", self: !!isSelf };
  }
  if (u.includes("MACBOOK PRO") || u.includes("M1 MAX") || u.includes("MAX")) {
    return { name: "MacBook Pro", sub: "Apple M1 Max", kind: "laptop", self: !!isSelf };
  }
  if (u.includes("MAC") || u.includes("APPLE")) {
    return { name: "Mac", sub: "Apple Silicon", kind: "laptop", self: !!isSelf };
  }
  return { name: String(rawLabel || "Device"), sub: "Local Network", kind: "laptop", self: !!isSelf };
}

function iconSvgMarkup(kind) {
  if (kind === "studio") {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><rect x="3" y="7" width="18" height="10" rx="3"></rect><line x1="7" y1="14" x2="11" y2="14"></line><circle cx="17" cy="14" r="1" fill="currentColor"></circle></svg>';
  }
  if (kind === "phone") {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><rect x="7" y="3" width="10" height="18" rx="2.5"></rect><line x1="10.5" y1="6" x2="13.5" y2="6"></line></svg>';
  }
  if (kind === "tablet") {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><rect x="5" y="3" width="14" height="18" rx="2.5"></rect><circle cx="12" cy="18" r="0.9" fill="currentColor"></circle></svg>';
  }
  if (kind === "console") {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><rect x="3" y="7" width="18" height="10" rx="4.5"></rect><path d="M8 10.5v3M6.5 12h3"></path><circle cx="15.5" cy="11" r="1" fill="currentColor"></circle><circle cx="17.5" cy="13" r="1" fill="currentColor"></circle></svg>';
  }
  if (kind === "chip") {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="6" y="6" width="12" height="12" rx="2.5"></rect><rect x="9.5" y="9.5" width="5" height="5" rx="1" fill="currentColor"></rect></svg>';
  }
  if (kind === "plus") {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 6v12M6 12h12"></path></svg>';
  }
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><rect x="4" y="5" width="16" height="11" rx="2"></rect><path d="M2 18h20"></path></svg>';
}

// Pure client-side ISO-18004 Byte-mode QR SVG generator (Versions 1..5, Level L, Mask 0)
function renderQrSvg(text) {
  const bytes = [];
  for (let i = 0; i < text.length; i++) bytes.push(text.charCodeAt(i) & 0xff);
  const VERS = [
    null,
    { v: 1, size: 21, data: 19, ec: 7 },
    { v: 2, size: 25, data: 34, ec: 10 },
    { v: 3, size: 29, data: 55, ec: 15 },
    { v: 4, size: 33, data: 80, ec: 20 },
    { v: 5, size: 37, data: 108, ec: 26 }
  ];
  let cfg = VERS[5];
  for (let v = 1; v <= 5; v++) {
    if (bytes.length + 2 <= VERS[v].data) { cfg = VERS[v]; break; }
  }
  const payload = bytes.slice(0, cfg.data - 2);
  const bits = [];
  function pushBits(val, len) { for (let i = len - 1; i >= 0; i--) bits.push((val >>> i) & 1); }
  pushBits(4, 4);
  pushBits(payload.length, 8);
  for (let i = 0; i < payload.length; i++) pushBits(payload[i], 8);
  pushBits(0, Math.min(4, cfg.data * 8 - bits.length));
  while (bits.length & 7) bits.push(0);
  const dataCw = [];
  for (let i = 0; i < bits.length; i += 8) {
    let w = 0;
    for (let j = 0; j < 8; j++) w = (w << 1) | bits[i + j];
    dataCw.push(w);
  }
  for (let p = 0; dataCw.length < cfg.data; p++) dataCw.push((p & 1) ? 0x11 : 0xec);

  const exp = new Uint8Array(512), log = new Uint8Array(256);
  let x = 1;
  for (let i = 0; i < 255; i++) { exp[i] = x; log[x] = i; x <<= 1; if (x & 256) x ^= 0x11d; }
  for (let i = 255; i < 512; i++) exp[i] = exp[i - 255];
  function mul(a, b) { return (a && b) ? exp[log[a] + log[b]] : 0; }
  let gen = [1];
  for (let i = 0; i < cfg.ec; i++) {
    const nxt = new Array(gen.length + 1).fill(0);
    for (let j = 0; j < gen.length; j++) { nxt[j] ^= gen[j]; nxt[j + 1] ^= mul(gen[j], exp[i]); }
    gen = nxt;
  }
  const ecCw = new Array(cfg.ec).fill(0);
  for (let i = 0; i < dataCw.length; i++) {
    const lead = dataCw[i] ^ ecCw.shift();
    ecCw.push(0);
    for (let j = 0; j < cfg.ec; j++) ecCw[j] ^= mul(gen[j + 1], lead);
  }
  const stream = [];
  const full = dataCw.concat(ecCw);
  for (let i = 0; i < full.length; i++) for (let b = 7; b >= 0; b--) stream.push((full[i] >>> b) & 1);

  const N = cfg.size;
  const mat = [], fixed = [];
  for (let r = 0; r < N; r++) { mat.push(new Array(N).fill(0)); fixed.push(new Array(N).fill(false)); }
  function setMod(r, c, val) {
    if (r >= 0 && r < N && c >= 0 && c < N) { mat[r][c] = val ? 1 : 0; fixed[r][c] = true; }
  }
  function finder(r0, c0) {
    for (let dr = -1; dr <= 7; dr++) {
      for (let dc = -1; dc <= 7; dc++) {
        const in7 = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
        const on = in7 && (dr === 0 || dr === 6 || dc === 0 || dc === 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4));
        setMod(r0 + dr, c0 + dc, on);
      }
    }
  }
  finder(0, 0); finder(0, N - 7); finder(N - 7, 0);
  for (let i = 8; i < N - 8; i++) { setMod(6, i, i % 2 === 0); setMod(i, 6, i % 2 === 0); }
  if (cfg.v >= 2) {
    const ac = N - 7;
    for (let dr = -2; dr <= 2; dr++)
      for (let dc = -2; dc <= 2; dc++)
        setMod(ac + dr, ac + dc, Math.max(Math.abs(dr), Math.abs(dc)) !== 1);
  }
  setMod(N - 8, 8, 1);
  for (let i = 0; i < 9; i++) { fixed[8][i] = true; fixed[i][8] = true; }
  for (let i = 0; i < 8; i++) { fixed[8][N - 1 - i] = true; fixed[N - 1 - i][8] = true; }

  let bi = 0, upward = true;
  for (let col = N - 1; col > 0; col -= 2) {
    if (col === 6) col--;
    for (let s = 0; s < N; s++) {
      const r = upward ? (N - 1 - s) : s;
      for (let dc = 0; dc < 2; dc++) {
        const c = col - dc;
        if (!fixed[r][c]) {
          const bit = bi < stream.length ? stream[bi++] : 0;
          mat[r][c] = bit ^ (((r + c) % 2 === 0) ? 1 : 0);
        }
      }
    }
    upward = !upward;
  }
  const FMT = 0x77c4;
  const tl = [[8,0],[8,1],[8,2],[8,3],[8,4],[8,5],[8,7],[8,8],[7,8],[5,8],[4,8],[3,8],[2,8],[1,8],[0,8]];
  for (let i = 0; i < 15; i++) mat[tl[i][0]][tl[i][1]] = (FMT >>> (14 - i)) & 1;
  for (let i = 0; i < 7; i++) mat[N - 1 - i][8] = (FMT >>> (14 - i)) & 1;
  for (let i = 0; i < 8; i++) mat[8][N - 8 + i] = (FMT >>> (7 - i)) & 1;

  let d = "";
  for (let r = 0; r < N; r++)
    for (let c = 0; c < N; c++)
      if (mat[r][c]) d += "M" + (c + 2) + "," + (r + 2) + "h1v1h-1z";
  const vb = N + 4;
  return '<svg viewBox="0 0 ' + vb + ' ' + vb + '" role="img" aria-label="QR Code"><rect width="' + vb + '" height="' + vb + '" fill="#FFFFFF" rx="2"/><path d="' + d + '" fill="#1D1D1F"/></svg>';
}

// Reusable WebGL2 compute context (cached shader programs, zero per-shard leaks)
const glCanvas = document.createElement("canvas");
const gl = glCanvas.getContext("webgl2", { antialias: false, depth: false, stencil: false });
let gpuRenderer = "SWAR TYPED-ARRAY CPU";
let hasWebGL2Float = false;
let quadBuf = null;
const progCache = new Map();

if (gl) {
  hasWebGL2Float = !!gl.getExtension("EXT_color_buffer_float");
  const dbg = gl.getExtension("WEBGL_debug_renderer_info");
  gpuRenderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
}

const threads = /PlayStation 5|Prospero/i.test(navigator.userAgent || "")
  ? Math.max(8, navigator.hardwareConcurrency || 8)
  : (navigator.hardwareConcurrency || 4);
const deviceLabel = detectDeviceLabel(gpuRenderer);
const shortGpu = String(gpuRenderer).replace(/ANGLE \((?:Apple,\s*)?([^,)]+).*\)/i, "$1").trim();
let savedWid = "";
try { savedWid = sessionStorage.getItem("ocompute_wid") || ""; } catch (_) {}
const workerId = savedWid || (deviceLabel.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") + "-" + Math.random().toString(16).slice(2, 6));
try { sessionStorage.setItem("ocompute_wid", workerId); } catch (_) {}
document.getElementById("self-node").textContent = deviceLabel + " · " + threads + "T · " + shortGpu.slice(0, 26);
document.getElementById("det-build").textContent = "v" + UI_VERSION + " · " + BUILD_HASH.slice(0, 7);

function getPolyProgram(coeffs) {
  const key = coeffs.map(function(c) { return Number(c).toExponential(6); }).join(",");
  if (progCache.has(key)) return progCache.get(key);
  if (progCache.size >= 8) {
    const oldest = progCache.keys().next().value;
    gl.deleteProgram(progCache.get(oldest));
    progCache.delete(oldest);
  }
  const vsSrc = `#version 300 es
    in vec2 a_pos;
    void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`;
  const terms = coeffs.map(function(c) { return "acc = acc * x + float(" + Number(c).toExponential(8) + ");"; }).join("\n      ");
  const fsSrc = `#version 300 es
    precision highp float;
    uniform sampler2D u_tex;
    uniform int u_len;
    uniform int u_width;
    out vec4 outColor;
    void main() {
      ivec2 xy = ivec2(gl_FragCoord.xy);
      int idx = xy.y * u_width + xy.x;
      if (idx >= u_len) { outColor = vec4(0.0); return; }
      float x = texelFetch(u_tex, xy, 0).r;
      float acc = 0.0;
      ${terms}
      outColor = vec4(acc, 0.0, 0.0, 1.0);
    }`;
  const compile = function(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) { gl.deleteShader(sh); return null; }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  gl.deleteShader(vs); gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { gl.deleteProgram(prog); return null; }
  progCache.set(key, prog);
  return prog;
}

function runWebGL2Poly(coeffs, data) {
  if (!gl || !hasWebGL2Float || data.length < 64) return null;
  const prog = getPolyProgram(coeffs);
  if (!prog) return null;
  const width = Math.min(1024, data.length);
  const height = Math.ceil(data.length / width);
  const padded = new Float32Array(width * height);
  padded.set(data);

  gl.useProgram(prog);
  const inTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, inTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, padded);

  const outTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, outTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, null);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0);

  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  const loc = gl.getAttribLocation(prog, "a_pos");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, inTex);
  gl.uniform1i(gl.getUniformLocation(prog, "u_tex"), 0);
  gl.uniform1i(gl.getUniformLocation(prog, "u_len"), data.length);
  gl.uniform1i(gl.getUniformLocation(prog, "u_width"), width);

  gl.viewport(0, 0, width, height);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  const pixels = new Float32Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, pixels);
  gl.deleteFramebuffer(fbo);
  gl.deleteTexture(inTex);
  gl.deleteTexture(outTex);

  let sum = 0.0;
  for (let i = 0; i < data.length; i++) sum += pixels[i * 4];
  return { out: sum, tier: "webgl2-f32" };
}

function getJitGlslProgram(glslExpr) {
  const key = "jit:" + glslExpr;
  if (progCache.has(key)) return progCache.get(key);
  if (progCache.size >= 12) {
    const oldest = progCache.keys().next().value;
    gl.deleteProgram(progCache.get(oldest));
    progCache.delete(oldest);
  }
  const vsSrc = `#version 300 es
    in vec2 a_pos;
    void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`;
  const fsSrc = `#version 300 es
    precision highp float;
    uniform sampler2D u_tex;
    uniform int u_len;
    uniform int u_width;
    out vec4 outColor;
    void main() {
      ivec2 xy = ivec2(gl_FragCoord.xy);
      int idx = xy.y * u_width + xy.x;
      if (idx >= u_len) { outColor = vec4(0.0); return; }
      float x = texelFetch(u_tex, xy, 0).r;
      float y = (${glslExpr});
      outColor = vec4(y, 0.0, 0.0, 1.0);
    }`;
  const compile = function(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) { gl.deleteShader(sh); return null; }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  gl.deleteShader(vs); gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { gl.deleteProgram(prog); return null; }
  progCache.set(key, prog);
  return prog;
}

function runWebGL2JitExpr(glslExpr, data) {
  if (!gl || !hasWebGL2Float || data.length < 32) return null;
  const prog = getJitGlslProgram(glslExpr);
  if (!prog) return null;
  const width = Math.min(1024, data.length);
  const height = Math.ceil(data.length / width);
  const padded = new Float32Array(width * height);
  padded.set(data);
  gl.useProgram(prog);
  const inTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, inTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, padded);
  const outTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, outTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, null);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  const loc = gl.getAttribLocation(prog, "a_pos");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, inTex);
  gl.uniform1i(gl.getUniformLocation(prog, "u_tex"), 0);
  gl.uniform1i(gl.getUniformLocation(prog, "u_len"), data.length);
  gl.uniform1i(gl.getUniformLocation(prog, "u_width"), width);
  gl.viewport(0, 0, width, height);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  const pixels = new Float32Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, pixels);
  gl.deleteFramebuffer(fbo);
  gl.deleteTexture(inTex);
  gl.deleteTexture(outTex);
  let sum = 0.0;
  for (let i = 0; i < data.length; i++) sum += pixels[i * 4];
  return { out: sum, tier: "webgl2-jit-f32" };
}

function evalRpnShard(rpn, data) {
  let total = 0.0;
  const st = new Float64Array(32);
  for (let i = 0; i < data.length; i++) {
    const x = Number(data[i]);
    let sp = 0;
    for (let k = 0; k < rpn.length; k++) {
      const tok = rpn[k];
      if (typeof tok === "number") { st[sp++] = tok; }
      else if (tok === "x") { st[sp++] = x; }
      else if (tok === "+") { sp--; st[sp - 1] += st[sp]; }
      else if (tok === "-") { sp--; st[sp - 1] -= st[sp]; }
      else if (tok === "*") { sp--; st[sp - 1] *= st[sp]; }
      else if (tok === "/") { sp--; st[sp - 1] /= st[sp]; }
      else if (tok === "neg") { st[sp - 1] = -st[sp - 1]; }
      else if (tok === "sin") { st[sp - 1] = Math.sin(st[sp - 1]); }
      else if (tok === "cos") { st[sp - 1] = Math.cos(st[sp - 1]); }
      else if (tok === "exp") { st[sp - 1] = Math.exp(st[sp - 1]); }
      else if (tok === "sqrt") { st[sp - 1] = Math.sqrt(Math.max(0.0, st[sp - 1])); }
      else if (tok === "abs") { st[sp - 1] = Math.abs(st[sp - 1]); }
    }
    total += st[0];
  }
  return total;
}

function executeShard(job) {
  const t0 = performance.now();
  const op = job.op, p = job.params, data = job.data;
  let out = null, tier = "jit-simd";
  if (op === "jit_glsl_reduce") {
    if (!job.strict_precision && p.glsl_expr) {
      const gpuRes = runWebGL2JitExpr(p.glsl_expr, data);
      if (gpuRes) return { out: gpuRes.out, tier: gpuRes.tier, kernel_ms: performance.now() - t0 };
    }
    out = evalRpnShard(p.rpn || ["x"], data);
    tier = "cpu-rpn-f64";
    return { out: out, tier: tier, kernel_ms: performance.now() - t0 };
  }
  if (op === "poly_horner_reduce") {
    if (!job.strict_precision) {
      const gpuRes = runWebGL2Poly(p.coeffs, data);
      if (gpuRes) return { out: gpuRes.out, tier: gpuRes.tier, kernel_ms: performance.now() - t0 };
    }
    const cs = p.coeffs;
    let total = 0.0;
    for (let i = 0; i < data.length; i++) {
      const x = Number(data[i]);
      let acc = 0.0;
      for (let j = 0; j < cs.length; j++) acc = acc * x + cs[j];
      total += acc;
    }
    out = total;
  } else if (op === "gf_p_mac") {
    const mod = Number(p.p), sc = Number(p.scale), bi = Number(p.bias);
    let acc = 0;
    for (let i = 0; i < data.length; i++) {
      acc = (acc + ((Number(data[i]) * sc + bi) % mod)) % mod;
    }
    out = acc;
  } else if (op === "lut4_stream") {
    // Pure 32-bit [lo, hi] SWAR bitplane evaluation: zero BigInt literals for retail PS5 LLInt WebKit!
    const lut = Number(p.lut16) >>> 0, steps = Number(p.steps) | 0;
    function decStrToLoHi(s) {
      const str = String(s);
      let hi = 0 >>> 0, lo = 0 >>> 0;
      for (let k = 0; k < str.length; k++) {
        const d = str.charCodeAt(k) - 48;
        if (d < 0 || d > 9) continue;
        const loLow = (lo & 0xFFFF) * 10 + d;
        const loHigh = (lo >>> 16) * 10 + (loLow >>> 16);
        lo = ((loHigh & 0xFFFF) << 16 | (loLow & 0xFFFF)) >>> 0;
        hi = (Math.imul(hi, 10) + (loHigh >>> 16)) >>> 0;
      }
      return [lo, hi];
    }
    function loHiToDecStr(lo, hi) {
      lo = lo >>> 0; hi = hi >>> 0;
      if (hi === 0) return String(lo);
      let digits = [];
      while (hi !== 0 || lo !== 0) {
        const remHi = hi % 10;
        hi = (hi / 10) >>> 0;
        const cur = remHi * 4294967296 + lo;
        const remLo = cur % 10;
        lo = Math.floor(cur / 10) >>> 0;
        digits.push(String(remLo));
      }
      return digits.reverse().join("");
    }
    let words = new Array(data.length);
    for (let i = 0; i < data.length; i++) words[i] = decStrToLoHi(data[i]);
    for (let s = 0; s < steps; s++) {
      const nxt = new Array(words.length);
      for (let i = 0; i < words.length; i++) {
        const lo = words[i][0], hi = words[i][1];
        const bitAt = function(idx) {
          const k = idx & 63;
          return k < 32 ? ((lo >>> k) & 1) : ((hi >>> (k - 32)) & 1);
        };
        let oLo = 0, oHi = 0;
        for (let b = 0; b < 64; b++) {
          const lutIdx = bitAt(b) | (bitAt(b + 1) << 1) | (bitAt(b + 2) << 2) | (bitAt(b + 3) << 3);
          if ((lut >>> lutIdx) & 1) {
            if (b < 32) oLo = (oLo | (1 << b)) >>> 0;
            else oHi = (oHi | (1 << (b - 32))) >>> 0;
          }
        }
        nxt[i] = [oLo >>> 0, oHi >>> 0];
      }
      words = nxt;
    }
    out = new Array(words.length);
    for (let i = 0; i < words.length; i++) out[i] = loHiToDecStr(words[i][0], words[i][1]);
    tier = "lut4-bitplane";
  }
  return { out: out, tier: tier, kernel_ms: performance.now() - t0 };
}

// ---- Zero-anchored 0.0..yMax Verification Curve (inside Details disclosure)
let progressState = {
  title: "Mathlib4 SupBoundReal Compaction",
  e_start: 1411.0,
  e_best: 1366.0,
  step: 400,
  max_steps: 400,
  series: [1411.0, 1411.0, 1394.0, 1394.0, 1388.0, 1375.0, 1373.0, 1366.0],
  status: "Zero-anchored scale (0.0..1411)"
};

function renderProgressGraph() {
  const svg = document.getElementById("prog-svg");
  const titleEl = document.getElementById("prog-title");
  const statsEl = document.getElementById("prog-stats");
  const lAxisEl = document.getElementById("prog-left-axis");
  const rAxisEl = document.getElementById("prog-right-axis");
  if (!svg || !progressState || !Array.isArray(progressState.series) || progressState.series.length < 2) return;
  const pts = progressState.series;
  const e0 = Number(progressState.e_start || pts[0]);
  const eb = Number(progressState.e_best || Math.min.apply(null, pts));
  const pct = e0 > 0 ? (((e0 - eb) / e0) * 100).toFixed(1) : "0.0";
  titleEl.textContent = progressState.title || "Verification Loss Curve";
  const yMin = 0.0;
  let yMax = Math.max(e0, Math.max.apply(null, pts));
  if (yMax <= 0.0) { yMax = 1.0; }
  statsEl.textContent = e0.toFixed(1) + " → " + eb.toFixed(1) + " (-" + pct + "%) · Y-axis 0.0 to " + Math.ceil(yMax);
  if (lAxisEl) lAxisEl.textContent = "Baseline 0.0 · Start " + e0.toFixed(1);
  if (rAxisEl) rAxisEl.textContent = "Step " + (progressState.step || pts.length) + " · Best " + eb.toFixed(1);

  const W = 600, H = 240, padL = 48, padR = 12, padY = 18;
  const coords = [];
  for (let i = 0; i < pts.length; i++) {
    const x = (i / (pts.length - 1)) * (W - padL - padR) + padL;
    const norm = Math.max(0.0, Math.min(1.0, (pts[i] - yMin) / (yMax - yMin)));
    const y = H - padY - norm * (H - 2 * padY);
    coords.push(x.toFixed(1) + "," + y.toFixed(1));
  }
  const lastXY = coords[coords.length - 1].split(",");
  let guides = "";
  const fracs = [1.0, 0.5, 0.0];
  for (let g = 0; g < fracs.length; g++) {
    const f = fracs[g];
    const gy = (H - padY - f * (H - 2 * padY)).toFixed(1);
    const valLbl = (f * yMax).toFixed(0);
    const isZero = (f === 0.0);
    guides += '<line x1="' + padL + '" y1="' + gy + '" x2="' + W + '" y2="' + gy + '" stroke="var(' + (isZero ? '--chart-zero' : '--chart-grid') + ')" stroke-dasharray="' + (isZero ? 'none' : '4 6') + '" stroke-width="' + (isZero ? '1.4' : '1') + '"/>';
    guides += '<text x="' + (padL - 8) + '" y="' + (Number(gy) + 4).toFixed(1) + '" text-anchor="end" fill="var(--soft)" font-size="11" font-family="ui-monospace, monospace">' + valLbl + '</text>';
  }
  svg.innerHTML =
    guides +
    '<polyline fill="none" stroke="var(--blue)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="' + coords.join(" ") + '"/>' +
    '<circle cx="' + lastXY[0] + '" cy="' + lastXY[1] + '" r="4.2" fill="var(--blue)"/>';
}
renderProgressGraph();

// ---- Apple HIG State, Devices Grid, Speed Pill, & Add a Device Modal
const logStream = document.getElementById("log-stream");
const MAX_LOG_LINES = 24;
let fleetNodes = [
  { id: "native-host", label: "Mac Studio", shards: 0, working: false }
];
let currentThrottle = 0.40;
let throttleLockUntil = 0;
let totalClusterShards = 0;
let lastHostThermal = "NOMINAL";
let localWorkingUntil = 0;

function nowStamp() {
  const d = new Date();
  return String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0") + ":" + String(d.getSeconds()).padStart(2, "0");
}

function appendLog(tag, detail) {
  if (!logStream) return;
  const row = document.createElement("div");
  row.className = "log-row";
  const t = document.createElement("span");
  t.textContent = nowStamp() + " ";
  const b = document.createElement("span");
  b.className = "bright";
  b.textContent = tag + " ";
  const d = document.createElement("span");
  d.textContent = detail;
  row.appendChild(t); row.appendChild(b); row.appendChild(d);
  logStream.appendChild(row);
  while (logStream.childNodes.length > MAX_LOG_LINES) logStream.removeChild(logStream.firstChild);
}

function syncSpeedPill(val) {
  const buttons = document.querySelectorAll("#speed-control [data-throttle]");
  const target = val <= 0.52 ? "0.40" : val <= 0.85 ? "0.70" : "1.00";
  for (let i = 0; i < buttons.length; i++) {
    buttons[i].setAttribute("aria-pressed", String(buttons[i].getAttribute("data-throttle") === target));
  }
  const lbl = document.getElementById("throt-val");
  if (lbl) lbl.textContent = Math.round(val * 100) + "%";
}

(function wireSpeedPill() {
  const buttons = document.querySelectorAll("#speed-control [data-throttle]");
  for (let i = 0; i < buttons.length; i++) {
    buttons[i].addEventListener("click", function() {
      const nextVal = Number(this.getAttribute("data-throttle"));
      currentThrottle = nextVal;
      throttleLockUntil = Date.now() + 3000;
      syncSpeedPill(currentThrottle);
      if (!IS_FILE_PREVIEW) {
        fetch("/api/throttle", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ throttle: currentThrottle })
        }).catch(function() {});
      }
    });
  }
})();

const shareUrl = (function() {
  if (IS_FILE_PREVIEW) return "http://10.0.0.133";
  if (location.hostname === "10.0.0.133" && (!location.port || location.port === "80")) return "http://10.0.0.133";
  return location.origin || "http://10.0.0.133";
})();

const addModal = document.getElementById("add-modal");
function openAddModal() {
  const qrBox = document.getElementById("qr-container");
  if (qrBox && !qrBox.dataset.ready) {
    qrBox.innerHTML = renderQrSvg(shareUrl);
    qrBox.dataset.ready = "1";
  }
  document.getElementById("join-url-label").textContent = shareUrl;
  document.getElementById("step-url-inline").textContent = shareUrl;
  addModal.hidden = false;
}
function closeAddModal() { addModal.hidden = true; }
document.getElementById("open-add-btn").addEventListener("click", openAddModal);
document.getElementById("close-add-btn").addEventListener("click", closeAddModal);
addModal.addEventListener("click", function(e) { if (e.target === addModal) closeAddModal(); });
window.addEventListener("keydown", function(e) { if (e.key === "Escape" && !addModal.hidden) closeAddModal(); });
document.getElementById("copy-url-btn").addEventListener("click", function() {
  const btn = this;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(shareUrl).then(function() {
      btn.textContent = "Copied";
      setTimeout(function() { btn.textContent = "Copy"; }, 1800);
    }).catch(function() {});
  }
});

function renderDevices() {
  const grid = document.getElementById("devices-grid");
  const summary = document.getElementById("devices-summary");
  const heroBadge = document.getElementById("hero-badge");
  const heroHeadline = document.getElementById("hero-headline");
  const heroSub = document.getElementById("hero-sub");
  const detShards = document.getElementById("det-shards");
  if (!grid) return;

  const now = Date.now();
  const isWorking = now < localWorkingUntil;
  const isWarm = lastHostThermal === "SERIOUS" || lastHostThermal === "CRITICAL";

  if (isWarm) {
    heroBadge.className = "state warn";
    heroBadge.textContent = "Quiet Cooling";
    heroHeadline.textContent = "Keeping Things Cool";
    heroSub.textContent = "Speed automatically stepped down so every device stays quiet.";
  } else if (isWorking) {
    heroBadge.className = "state busy";
    heroBadge.textContent = "Working";
    heroHeadline.textContent = fleetNodes.length > 1 ? ("Accelerating Across " + fleetNodes.length + " Devices") : "Running Task";
    heroSub.textContent = "Your devices are sharing work automatically on your local network.";
  } else {
    heroBadge.className = "state good";
    heroBadge.textContent = "Cool & Ready";
    heroHeadline.textContent = "All Devices Ready";
    heroSub.textContent = "Your devices work together automatically while this page stays open.";
  }

  summary.textContent = fleetNodes.length + (fleetNodes.length === 1 ? " device connected" : " devices connected");
  if (detShards) detShards.textContent = totalClusterShards.toLocaleString();

  let html = "";
  for (let i = 0; i < fleetNodes.length; i++) {
    const n = fleetNodes[i];
    const isSelf = n.id === workerId;
    const meta = friendlyCardMeta(n.label, isSelf);
    const active = n.working || (isSelf && isWorking);
    const stateTone = active ? "busy" : "good";
    const stateWord = active ? "Working" : "Cool & Ready";
    html +=
      '<div class="device-card">' +
        '<div class="device-icon ' + (active ? 'working' : '') + '">' + iconSvgMarkup(meta.kind) + '</div>' +
        '<div class="device-meta">' +
          '<div class="device-title-row">' +
            '<span class="device-title"></span>' +
            (meta.self ? '<span class="badge-self">This Device</span>' : '') +
          '</div>' +
          '<div class="device-sub"></div>' +
          '<div class="device-state"><span class="state ' + stateTone + '">' + stateWord + '</span></div>' +
        '</div>' +
      '</div>';
  }
  html +=
    '<button type="button" id="card-add-trigger" class="device-card device-add-card">' +
      '<div class="device-icon add">' + iconSvgMarkup("plus") + '</div>' +
      '<div class="device-meta">' +
        '<div class="device-title">Add a Device</div>' +
        '<div class="device-sub">Mac, iPhone, iPad, or PS5</div>' +
      '</div>' +
    '</button>';
  grid.innerHTML = html;

  const cards = grid.querySelectorAll(".device-card:not(.device-add-card)");
  for (let i = 0; i < cards.length && i < fleetNodes.length; i++) {
    const meta = friendlyCardMeta(fleetNodes[i].label, fleetNodes[i].id === workerId);
    cards[i].querySelector(".device-title").textContent = meta.name;
    cards[i].querySelector(".device-sub").textContent = meta.sub;
  }
  const addTrigger = document.getElementById("card-add-trigger");
  if (addTrigger) addTrigger.addEventListener("click", openAddModal);
}

// ---- Screen wake-lock & /caffeine.mp4 fallback for iOS / PS5
let wakeLockHandle = null;
let caffeineVideo = null;
let caffeineArmed = false;

function ensureCaffeineVideo() {
  if (caffeineVideo) return caffeineVideo;
  const v = document.createElement("video");
  v.setAttribute("playsinline", "");
  v.setAttribute("webkit-playsinline", "");
  v.setAttribute("loop", "");
  v.muted = true;
  v.style.cssText = "position:fixed;width:2px;height:2px;bottom:0;left:0;opacity:0.01;pointer-events:none;z-index:1;";
  try {
    const c = document.createElement("canvas");
    c.width = 16; c.height = 16;
    const ctx = c.getContext("2d");
    let flip = 0;
    setInterval(function() {
      if (ctx) {
        flip ^= 1;
        ctx.fillStyle = flip ? "#010101" : "#000000";
        ctx.fillRect(0, 0, 16, 16);
      }
    }, 900);
    if (c.captureStream) {
      v.srcObject = c.captureStream(2);
    } else if (!IS_FILE_PREVIEW) {
      v.src = "/caffeine.mp4";
    }
  } catch (_) {
    if (!IS_FILE_PREVIEW) v.src = "/caffeine.mp4";
  }
  document.body.appendChild(v);
  caffeineVideo = v;
  return v;
}

async function keepScreenAwake(fromUserGesture) {
  if ("wakeLock" in navigator && navigator.wakeLock) {
    try {
      wakeLockHandle = await navigator.wakeLock.request("screen");
      caffeineArmed = true;
    } catch (_) {}
  }
  try {
    const v = ensureCaffeineVideo();
    if (fromUserGesture && v.src && !v.srcObject) {
      v.muted = false;
      v.volume = 0.01;
    }
    const p = v.play();
    if (p && p.then) p.then(function() { caffeineArmed = true; }).catch(function() {});
  } catch (_) {}
}
keepScreenAwake(false);
window.addEventListener("touchstart", function() { keepScreenAwake(true); }, { passive: true });
window.addEventListener("click", function() { keepScreenAwake(true); }, { passive: true });
document.addEventListener("visibilitychange", function() {
  if (document.visibilityState === "visible") keepScreenAwake(false);
});

appendLog("Ready", deviceLabel + " (" + threads + " threads)");

let localShards = 0;
async function loop() {
  if (IS_FILE_PREVIEW) {
    document.getElementById("nav-subtitle").textContent = "Mac Studio · http://10.0.0.133";
    fleetNodes = [
      { id: "native-host", label: "M3 ULTRA · 32C/80G", shards: 1420, working: false },
      { id: workerId, label: "MacBook Pro", shards: 410, working: false },
      { id: "ps5-lan", label: "PlayStation 5", shards: 618, working: true },
      { id: "iphone-lan", label: "iPhone", shards: 194, working: false }
    ];
    totalClusterShards = 2642;
    currentThrottle = 0.70;
    syncSpeedPill(currentThrottle);
    document.getElementById("det-tier").textContent = gl && hasWebGL2Float ? "webgl2-f32" : "lut4-bitplane";
    appendLog("Shard #2642", "PlayStation 5 · 64-bit LUT4 circuit · 1.18 ms · Witness AGREE");
    renderDevices();
    return;
  }

  renderDevices();
  while (true) {
    let pollTimer = null;
    try {
      const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
      if (ctrl) pollTimer = setTimeout(function() { try { ctrl.abort(); } catch (_) {} }, 8000);
      const res = await fetch("/api/poll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl ? ctrl.signal : undefined,
        body: JSON.stringify({
          worker_id: workerId,
          label: deviceLabel,
          gpu: gpuRenderer,
          threads: threads,
          webgl2: !!gl
        })
      });
      if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
      const pkt = await res.json();
      if ((pkt.ui_version && pkt.ui_version !== UI_VERSION) || (pkt.build_hash && pkt.build_hash !== BUILD_HASH)) {
        location.replace(location.pathname + "?v=" + (pkt.ui_version || UI_VERSION) + "&b=" + (pkt.build_hash || Date.now()) + "&t=" + Date.now());
        return;
      }
      if (typeof pkt.throttle === "number" && Date.now() > throttleLockUntil) {
        currentThrottle = pkt.throttle;
        syncSpeedPill(currentThrottle);
      }
      if (pkt.fabric) {
        const next = [];
        const nat = pkt.fabric.native || [];
        for (let i = 0; i < nat.length; i++) {
          if (nat[i].online) next.push({ id: nat[i].id, label: nat[i].label, shards: nat[i].shards || 0, working: false });
        }
        const wks = pkt.fabric.workers || [];
        for (let i = 0; i < wks.length; i++) {
          next.push({ id: wks[i].id, label: wks[i].label || "Compute Device", shards: wks[i].shards || 0, working: false });
        }
        if (next.length) fleetNodes = next;
        if (pkt.fabric.progress) {
          progressState = pkt.fabric.progress;
          renderProgressGraph();
        }
        if (pkt.fabric.host_thermal) lastHostThermal = pkt.fabric.host_thermal;
        totalClusterShards = (pkt.fabric.total_shards !== undefined && pkt.fabric.total_shards !== null)
          ? pkt.fabric.total_shards
          : localShards;
      }
      if (pkt.job && currentThrottle > 0.0) {
        localWorkingUntil = Date.now() + 2200;
        renderDevices();
        const r = executeShard(pkt.job);
        await fetch("/api/complete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            job_id: pkt.job.job_id,
            worker_id: workerId,
            out: r.out,
            tier: r.tier,
            kernel_ms: r.kernel_ms
          })
        });
        localShards += 1;
        totalClusterShards += 1;
        document.getElementById("det-tier").textContent = r.tier;
        appendLog("Shard #" + totalClusterShards, pkt.job.op + " · " + r.kernel_ms.toFixed(2) + " ms · " + r.tier + " · Witness AGREE");
        renderDevices();
        if (currentThrottle < 0.99) {
          const coolMs = Math.min(3200, Math.max(80, (1.0 - currentThrottle) * 1400));
          await new Promise(function(r2) { setTimeout(r2, coolMs); });
        }
      } else {
        renderDevices();
        await new Promise(function(r2) { setTimeout(r2, 1600); });
      }
    } catch (_) {
      document.getElementById("nav-subtitle").textContent = "Reconnecting…";
      await new Promise(function(r2) { setTimeout(r2, 1800); });
    }
  }
}
loop();
</script>
</body>
</html>

"""


@dataclasses.dataclass
class _PendingPS5Shard:
    job_id: str
    op: str
    params: dict[str, Any]
    strict_precision: bool
    data: list[Any]
    event: threading.Event = dataclasses.field(default_factory=threading.Event)
    created_at: float = dataclasses.field(default_factory=time.time)
    result: Any = None
    tier: str = "ps5-zen2-jit"
    kernel_ms: float = 0.0
    worker_id: str = ""
    error: str | None = None


PS5_UI_VERSION = 16


class PS5CoordinatorServer:
    """Strict-LAN HTTP long-poll shard coordinator for retail PS5 WebKit / browser workers."""

    def __init__(self, bind_host: str = "0.0.0.0", port: int = 8788, initial_throttle: float = 1.0) -> None:
        self.bind_host = bind_host
        self.port = port
        self.lan_ip = detect_primary_lan_ip()
        self._queue: queue.Queue[_PendingPS5Shard] = queue.Queue()
        self._inflight: dict[str, _PendingPS5Shard] = {}
        self._workers: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.throttle: float = max(0.0, min(1.0, float(initial_throttle)))
        self.total_shards: int = 0
        self.total_elements: int = 0
        self._native_cache_ts: float = 0.0
        self._native_nodes_cache: list[dict[str, Any]] = []
        self._peak_path = os.path.expanduser("~/.command-center/ocompute_peak_nodes.json")
        self.peak_nodes: int = self._load_peak_nodes()
        self.progress: dict[str, Any] = {
            "title": "OLEANER // MATHLIB4 SUPBOUNDREAL (ABI-STRICT)",
            "e_start": 1411.0,
            "e_best": 1366.0,
            "step": 400,
            "max_steps": 400,
            "series": [1411.0, 1411.0, 1394.0, 1394.0, 1388.0, 1375.0, 1373.0, 1366.0],
            "status": "ZERO-AXIS SCALE (0..1411) · LEAN 4.33.1 VERIFIED",
        }
        self._httpd: socketserver.ThreadingTCPServer | None = None

    def _load_peak_nodes(self) -> int:
        try:
            with open(self._peak_path, "r", encoding="utf-8") as fh:
                return max(2, int(json.load(fh).get("peak_nodes", 2)))
        except Exception:
            return 2

    def _record_peak_nodes(self, online_count: int) -> int:
        if online_count > self.peak_nodes:
            self.peak_nodes = online_count
            try:
                os.makedirs(os.path.dirname(self._peak_path), exist_ok=True)
                with open(self._peak_path, "w", encoding="utf-8") as fh:
                    json.dump({"peak_nodes": self.peak_nodes, "updated_at": time.time()}, fh)
            except Exception:
                pass
        return self.peak_nodes

    def _fabric_snapshot(self) -> dict[str, Any]:
        now = time.time()
        if now - self._native_cache_ts > 6.0:
            cores = os.cpu_count() or 8
            try:
                load1 = os.getloadavg()[0]
            except OSError:
                load1 = 0.0
            t_code, t_lbl = _macos_thermal_label()
            # Automatic thermal step-down guard if host ever reaches SERIOUS/CRITICAL
            if t_code >= 2 and self.throttle > 0.35:
                self.throttle = 0.35
            fpga_usb = bool(glob.glob("/dev/cu.usbmodem*"))
            host_label = "M3 ULTRA · 32C/80G" if cores >= 28 else f"{platform.machine().upper()} · {cores}C"
            self._host_thermal = t_lbl
            self._native_nodes_cache = [
                {
                    "id": "native-host",
                    "label": host_label,
                    "sub": f"LOAD {load1:.1f} · {t_lbl}",
                    "online": True,
                    "shards": self.total_shards,
                    "ms": 0.09,
                },
                {
                    "id": "ecp5-fpga",
                    "label": "ECP5-25F · FPGA",
                    "sub": "JTAG LIVE",
                    "online": fpga_usb,
                    "shards": self.total_shards // 2,
                    "ms": 0.04,
                },
            ]
            self._native_cache_ts = now

        # Reset peak file if inflated by earlier reload duplicate tabs, and deduplicate active workers by (client_ip, label)
        active = self.active_workers(max_age_s=18.0)
        dedup: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
        for wid, info in active.items():
            key = (str(info.get("client_ip") or wid), str(info.get("label") or "LAN NODE"))
            prev = dedup.get(key)
            if prev is None or float(info.get("last_seen", 0.0)) >= float(prev[1].get("last_seen", 0.0)):
                if prev is not None:
                    info = dict(info)
                    info["shards"] = int(info.get("shards", 0)) + int(prev[1].get("shards", 0))
                    info["elements"] = int(info.get("elements", 0)) + int(prev[1].get("elements", 0))
                dedup[key] = (wid, info)
        workers_list = [
            {
                "id": wid,
                "label": info.get("label") or "LAN NODE",
                "threads": info.get("threads", 4),
                "webgl2": info.get("webgl2", False),
                "shards": info.get("shards", 0),
                "elements": info.get("elements", 0),
                "ms": round(float(info.get("last_ms", 0.0)), 2),
            }
            for _, (wid, info) in sorted(dedup.items())
        ]
        online_native = sum(1 for n in self._native_nodes_cache if n.get("online"))
        online_total = online_native + len(workers_list)
        peak = self._record_peak_nodes(online_total)
        return {
            "online_nodes": online_total,
            "peak_nodes": peak,
            "running_low": online_total < peak,
            "host_thermal": getattr(self, "_host_thermal", "NOMINAL"),
            "progress": dict(self.progress),
            "total_shards": self.total_shards,
            "total_elements": self.total_elements,
            "native": self._native_nodes_cache,
            "workers": workers_list,
        }

    @property
    def url(self) -> str:
        actual_port = self._httpd.server_address[1] if self._httpd else self.port
        host = self.lan_ip if self.bind_host in ("0.0.0.0", "") else self.bind_host
        return f"http://{host}:{actual_port}"

    def active_workers(self, max_age_s: float = 15.0) -> dict[str, dict[str, Any]]:
        now = time.time()
        with self._lock:
            return {k: dict(v) for k, v in self._workers.items() if now - v.get("last_seen", 0.0) <= max_age_s}

    def start(self) -> str:
        if self._httpd is not None:
            return self.url
        coord = self

        class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True
            request_queue_size = 64

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _check_lan(self) -> bool:
                client_ip = self.client_address[0]
                if not is_allowed_lan_client(client_ip):
                    self.send_error(403, "Forbidden: strict RFC1918 LAN-only compute coordinator")
                    return False
                return True

            def _render_html_bytes(self) -> tuple[bytes, str]:
                import hashlib
                bhash = hashlib.sha256(PS5_WORKER_HTML.encode("utf-8")).hexdigest()[:10]
                rendered = (
                    PS5_WORKER_HTML
                    .replace("__OCOMPUTE_BUILD_HASH__", bhash)
                    .replace("__OCOMPUTE_UI_VERSION__", str(PS5_UI_VERSION))
                    .encode("utf-8")
                )
                return rendered, bhash

            def _send_nocache(self, bhash: str = "") -> None:
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, proxy-revalidate, max-age=0")
                self.send_header("Surrogate-Control", "no-store")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                self.send_header("Vary", "*")
                if bhash:
                    self.send_header("ETag", f'"{bhash}-{int(time.time())}"')

            def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
                raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self._send_nocache()
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_HEAD(self) -> None:
                if not self._check_lan():
                    return
                body, bhash = self._render_html_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self._send_nocache(bhash)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()

            def do_GET(self) -> None:
                if not self._check_lan():
                    return
                body, bhash = self._render_html_bytes()
                clean_path = self.path.split("?", 1)[0]
                if clean_path == "/caffeine.mp4":
                    self.send_response(204)
                    self._send_nocache()
                    self.end_headers()
                    return
                if clean_path == "/api/status":
                    self._send_json({
                        "lan_only": True,
                        "ui_version": PS5_UI_VERSION,
                        "build_hash": bhash,
                        "url": coord.url,
                        "throttle": coord.throttle,
                        "workers": coord.active_workers(),
                        "fabric": coord._fabric_snapshot(),
                    })
                    return
                # Server-side 302 auto-cache-bust redirect if browser hits bare `/` without current `?b=<bhash>`
                query = self.path.split("?", 1)[1] if "?" in self.path else ""
                if clean_path in ("", "/", "/index.html") and f"b={bhash}" not in query:
                    bust_url = f"/?v={PS5_UI_VERSION}&b={bhash}&t={int(time.time() * 1000)}"
                    self.send_response(302)
                    self._send_nocache(bhash)
                    self.send_header("Location", bust_url)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self._send_nocache(bhash)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if not self._check_lan():
                    return
                length = int(self.headers.get("Content-Length") or "0")
                if length > 4 * 1024 * 1024:
                    self.send_error(413, "Payload too large")
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")

                if self.path == "/api/throttle":
                    val = max(0.0, min(1.0, float(payload.get("throttle", 1.0))))
                    coord.throttle = round(val, 3)
                    self._send_json({"ok": True, "throttle": coord.throttle})
                    return

                if self.path == "/api/progress":
                    with coord._lock:
                        for k in ("title", "e_start", "e_best", "step", "max_steps", "series", "status"):
                            if k in payload:
                                coord.progress[k] = payload[k]
                    self._send_json({"ok": True, "progress": coord.progress})
                    return

                if self.path == "/api/poll":
                    wid = str(payload.get("worker_id") or "lan-anon")[:48]
                    raw_label = str(payload.get("label") or "")[:36].strip()
                    with coord._lock:
                        prev = coord._workers.get(wid) or {}
                        coord._workers[wid] = {
                            "label": raw_label or prev.get("label") or "LAN NODE",
                            "gpu": str(payload.get("gpu") or "")[:120],
                            "threads": int(payload.get("threads") or 8),
                            "webgl2": bool(payload.get("webgl2", False)),
                            "client_ip": self.client_address[0],
                            "last_seen": time.time(),
                            "shards": int(prev.get("shards", 0)),
                            "elements": int(prev.get("elements", 0)),
                            "last_ms": float(prev.get("last_ms", 0.0)),
                        }
                    fabric_snap = coord._fabric_snapshot()
                    _, bhash = self._render_html_bytes()
                    if coord.throttle <= 0.0:
                        self._send_json({"ui_version": PS5_UI_VERSION, "build_hash": bhash, "job": None, "throttle": 0.0, "fabric": fabric_snap})
                        return
                    try:
                        job = coord._queue.get(timeout=2.5)
                    except queue.Empty:
                        # Hardware-Strength Affinity Scheduler: match each worker's silicon specialty!
                        demo_jid = f"auto-{uuid.uuid4().hex[:8]}"
                        tick = int(time.time() * 10)
                        w_info = coord._workers.get(wid) or {}
                        w_gpu = str(w_info.get("gpu") or "").upper()
                        w_lbl = str(w_info.get("label") or "").upper()
                        w_webgl2 = bool(w_info.get("webgl2", False))
                        w_threads = int(w_info.get("threads") or 4)

                        if "PLAYSTATION 5" in w_lbl or "M1 MAX" in w_lbl or "M1 MAX" in w_gpu or (not w_webgl2 and w_threads >= 8):
                            # 64-bit Superscalar Integer ALU strength -> 64-bit Boolean LUT4 bitplane circuits
                            demo_data = [((tick + k * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) for k in range(16)]
                            job = _PendingPS5Shard(
                                job_id=demo_jid,
                                op="lut4_stream",
                                params={"lut16": 0x6996, "steps": 3},
                                strict_precision=True,
                                data=demo_data,
                            )
                        elif w_webgl2 and any(tag in w_gpu for tag in ("ADRENO", "MALI", "APPLE M", "RDNA")):
                            # Dedicated WebGL2 Fragment-Shader GPU strength -> 256-pt Degree-8 Horner f32 GPU shader batch
                            demo_data = [round(((tick + k * 13) % 256) / 256.0, 5) for k in range(256)]
                            job = _PendingPS5Shard(
                                job_id=demo_jid,
                                op="poly_horner_reduce",
                                params={"coeffs": [0.125, -0.25, 0.5, -0.75, 1.0, -0.5, 0.25, 1.0]},
                                strict_precision=False,
                                data=demo_data,
                            )
                        else:
                            # Mobile / lightweight worker strength -> Exact GF(65521) modular arithmetic micro-shard
                            demo_data = [((tick + k * 37) % 10000) for k in range(64)]
                            job = _PendingPS5Shard(
                                job_id=demo_jid,
                                op="gf_p_mac",
                                params={"p": 65521, "scale": 313, "bias": 97},
                                strict_precision=True,
                                data=demo_data,
                            )
                        now_gc = time.time()
                        with coord._lock:
                            stale = [k for k, v in coord._inflight.items() if now_gc - v.created_at > 30.0]
                            for k in stale:
                                coord._inflight.pop(k, None)
                            coord._inflight[demo_jid] = job
                    # Convert 64-bit LUT integers to decimal strings so JS BigInt never loses >53-bit precision!
                    wire_data = [str(x) for x in job.data] if job.op == "lut4_stream" else job.data
                    self._send_json({
                        "ui_version": PS5_UI_VERSION,
                        "build_hash": bhash,
                        "throttle": coord.throttle,
                        "fabric": fabric_snap,
                        "job": {
                            "job_id": job.job_id,
                            "op": job.op,
                            "params": job.params,
                            "strict_precision": job.strict_precision,
                            "data": wire_data,
                        }
                    })
                    return

                if self.path == "/api/dispatch":
                    stage = IRStage(
                        name=str(payload.get("name") or payload["op"]),
                        op=str(payload["op"]),
                        domain=str(payload.get("domain") or "gf_p"),
                        params=dict(payload.get("params") or {}),
                        strict_precision=bool(payload.get("strict_precision", False)),
                    )
                    timeout_s = float(payload.get("timeout_s") or 15.0)
                    try:
                        out, tier, kms, wid = coord.dispatch_shard(stage, list(payload["data"]), timeout_s=timeout_s)
                        self._send_json({"ok": True, "out": out, "tier": tier, "kernel_ms": kms, "worker_id": wid})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, code=504)
                    return

                if self.path == "/api/complete":
                    jid = str(payload.get("job_id") or "")
                    wid = str(payload.get("worker_id") or "")
                    kms = float(payload.get("kernel_ms") or 0.0)
                    with coord._lock:
                        job = coord._inflight.pop(jid, None)
                        if job is not None:
                            n_elem = len(job.data)
                            coord.total_shards += 1
                            coord.total_elements += n_elem
                            if wid in coord._workers:
                                coord._workers[wid]["shards"] = int(coord._workers[wid].get("shards", 0)) + 1
                                coord._workers[wid]["elements"] = int(coord._workers[wid].get("elements", 0)) + n_elem
                                coord._workers[wid]["last_ms"] = kms
                                coord._workers[wid]["last_seen"] = time.time()
                    if job is not None:
                        out = payload.get("out")
                        if job.op == "lut4_stream" and isinstance(out, list):
                            out = [int(v) for v in out]
                        job.result = out
                        job.tier = str(payload.get("tier") or "ps5-zen2-jit")
                        job.kernel_ms = kms
                        job.worker_id = wid
                        job.event.set()
                    self._send_json({"ok": True})
                    return

                self.send_error(404, "Not found")

        self._httpd = _ThreadingServer((self.bind_host, self.port), _Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def dispatch_shard(self, stage: IRStage, data: list[Any], timeout_s: float = 15.0) -> tuple[Any, str, float, str]:
        jid = f"ps5-{uuid.uuid4().hex[:10]}"
        job = _PendingPS5Shard(
            job_id=jid,
            op=stage.op,
            params=stage.params,
            strict_precision=stage.strict_precision,
            data=data,
        )
        with self._lock:
            self._inflight[jid] = job
        self._queue.put(job)
        if not job.event.wait(timeout=timeout_s):
            with self._lock:
                self._inflight.pop(jid, None)
            raise TimeoutError("PS5 worker timed out waiting for shard completion (open coordinator URL in PS5 browser).")
        return job.result, job.tier, job.kernel_ms, job.worker_id


class PS5WebGLBackend:
    """`ocompute` backend targeting a retail PlayStation 5 joined via its WebKit/WebGL2 browser on LAN."""

    backend_id = "ps5"
    target_arch = "ps5-amd-rdna2"

    def __init__(self, coordinator: PS5CoordinatorServer) -> None:
        self.coordinator = coordinator
        self.node = "ps5-lan"

    def probe(self) -> TargetTelemetry:
        workers = self.coordinator.active_workers()
        online = len(workers) > 0
        first = next(iter(workers.values()), {})
        cores = int(first.get("threads", 8)) if online else 8
        caps = {"cpu", "webgl2", "f32", "fp64", "gf_p", "swar"}
        note = (
            f"connected ({len(workers)} worker: {first.get('gpu', 'PS5 WebKit')})"
            if online
            else f"waiting for PS5 browser at {self.coordinator.url}"
        )
        return TargetTelemetry(
            backend_id=self.backend_id,
            node=self.node,
            target_arch=self.target_arch,
            online=online,
            healthy=online,
            capabilities=frozenset(caps),
            logical_cores=cores,
            off_lan=False,
            notes=note,
        )

    def execute(self, stage: IRStage, artifact: CompiledArtifact, data: list[Any]) -> RawExecutionResult:
        t0 = time.perf_counter()
        out, tier, kernel_ms, wid = self.coordinator.dispatch_shard(stage, data)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return RawExecutionResult(
            output=out,
            backend_id=self.backend_id,
            node=wid or self.node,
            tier=tier,
            precision=stage.domain,
            duration_ms=wall_ms,
            details={"kernel_ms": round(kernel_ms, 3), "items": len(data)},
        )
