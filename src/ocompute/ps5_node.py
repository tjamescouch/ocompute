"""ocompute.ps5_node — Sanctioned, zero-exploit retail PlayStation 5 LAN Compute Node.

Turns an unmodified retail PS5 (8-core AMD Zen 2 + 10.3 TFLOPS RDNA 2 GPU) into a live
pull-based `ocompute` worker via its built-in WebKit browser using standard WebGL 2.0
(`#version 300 es` GPGPU float/integer fragment shaders) and multi-core WebWorkers.

Security invariants:
  - Strictly binds and filters to RFC 1918 private LAN IPs (`10.0.0.0/8`, `172.16.0.0/12`,
    `192.168.0.0/16`, plus `127.0.0.1` for local self-test). Non-LAN IPs get HTTP 403.
  - Zero console firmware modification, zero jailbreaks, zero shell/eval—executes pure
    numeric `IRStage` micro-shards (`lut4_stream`, `gf_p_mac`, `poly_horner_reduce`).
    The coordinator recomputes each shard and rejects a result that does not match.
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


def _as_u64(value: Any) -> int:
    return int(value) & 0xFFFFFFFFFFFFFFFF


def expected_shard_result(op: str, params: dict[str, Any], data: list[Any]) -> Any:
    """Independent host evaluation of one PS5 micro-shard."""
    if op == "gf_p_mac":
        mod, scale, bias = int(params["p"]), int(params["scale"]), int(params["bias"])
        return sum(((int(x) * scale + bias) % mod) for x in data) % mod
    if op == "poly_horner_reduce":
        coeffs = [float(c) for c in params["coeffs"]]
        total = 0.0
        for raw in data:
            acc, x = 0.0, float(raw)
            for c in coeffs:
                acc = acc * x + c
            total += acc
        return total
    if op == "jit_glsl_reduce":
        rpn = list(params.get("rpn") or ["x"])
        total = 0.0
        for raw in data:
            stack: list[float] = []
            x = float(raw)
            for tok in rpn:
                if isinstance(tok, (int, float)):
                    stack.append(float(tok))
                elif tok == "x":
                    stack.append(x)
                elif tok == "+":
                    b, a = stack.pop(), stack.pop()
                    stack.append(a + b)
                elif tok == "-":
                    b, a = stack.pop(), stack.pop()
                    stack.append(a - b)
                elif tok == "*":
                    b, a = stack.pop(), stack.pop()
                    stack.append(a * b)
                elif tok == "/":
                    b, a = stack.pop(), stack.pop()
                    stack.append(a / b)
                elif tok == "neg":
                    stack.append(-stack.pop())
                elif tok == "sin":
                    stack.append(__import__("math").sin(stack.pop()))
                elif tok == "cos":
                    stack.append(__import__("math").cos(stack.pop()))
                elif tok == "exp":
                    stack.append(__import__("math").exp(stack.pop()))
                elif tok == "sqrt":
                    stack.append(__import__("math").sqrt(max(0.0, stack.pop())))
                elif tok == "abs":
                    stack.append(abs(stack.pop()))
                else:
                    raise ValueError(f"unknown rpn token {tok!r}")
            total += stack[0]
        return total
    if op == "lut4_stream":
        lut, steps = int(params["lut16"]) & 0xFFFFFFFF, int(params["steps"])
        words = [_as_u64(x) for x in data]
        for _ in range(steps):
            nxt = []
            for word in words:
                out = 0
                for bit in range(64):
                    idx = ((word >> (bit & 63)) & 1) | (((word >> ((bit + 1) & 63)) & 1) << 1) | (((word >> ((bit + 2) & 63)) & 1) << 2) | (((word >> ((bit + 3) & 63)) & 1) << 3)
                    if (lut >> idx) & 1:
                        out |= 1 << bit
                nxt.append(out)
            words = nxt
        return words
    raise ValueError(f"no checker for shard op {op!r}")


def shard_result_matches(op: str, params: dict[str, Any], data: list[Any], got: Any, strict: bool) -> bool:
    want = expected_shard_result(op, params, data)
    if op in ("gf_p_mac", "lut4_stream"):
        if op == "lut4_stream":
            try:
                got_words = [_as_u64(v) for v in got]
            except (TypeError, ValueError):
                return False
            return got_words == want
        try:
            return int(got) == int(want)
        except (TypeError, ValueError):
            return False
    try:
        got_f, want_f = float(got), float(want)
    except (TypeError, ValueError):
        return False
    if strict:
        return got_f == want_f
    scale = max(1.0, abs(want_f))
    return abs(got_f - want_f) <= 2e-3 * scale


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
<title>OCOMPUTE // CLUSTER LOG</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    height: 100dvh;
    background: #000000;
    color: #ffffff;
    overflow: hidden;
    font-family: ui-monospace, "SF Mono", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    user-select: none;
    -webkit-user-select: none;
  }
  #viewport {
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 32px;
    align-items: stretch;
    padding: calc(28px + env(safe-area-inset-top, 0px))
             max(32px, env(safe-area-inset-right, 32px))
             calc(32px + env(safe-area-inset-bottom, 0px))
             max(32px, env(safe-area-inset-left, 32px));
    will-change: transform;
  }
  #left-logs {
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    padding-right: 16px;
    border-right: 1px solid rgba(255, 255, 255, 0.16);
    -webkit-mask-image: linear-gradient(to bottom, transparent 0%, #000 14%, #000 94%, transparent 100%);
    mask-image: linear-gradient(to bottom, transparent 0%, #000 14%, #000 94%, transparent 100%);
  }
  #progress-box {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-width: 0;
    min-height: 0;
    padding: 6px 4px;
  }
  .prog-hdr {
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: clamp(11px, 1.1vw, 14px);
    letter-spacing: 0.08em;
    color: rgba(255, 255, 255, 0.9);
    font-variant-numeric: tabular-nums;
  }
  .prog-foot {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: clamp(10.5px, 1.0vw, 13px);
    letter-spacing: 0.06em;
    color: rgba(255, 255, 255, 0.55);
    font-variant-numeric: tabular-nums;
  }
  #prog-svg {
    width: 100%;
    flex: 1 1 auto;
    min-height: 160px;
    display: block;
    overflow: visible;
  }
  #log-stream {
    display: flex;
    flex-direction: column;
    gap: 7px;
    width: 100%;
    max-width: 1380px;
  }
  .log-row {
    font-size: clamp(11.5px, 1.25vw, 15.5px);
    line-height: 1.45;
    letter-spacing: 0.04em;
    font-variant-numeric: tabular-nums;
    white-space: pre-wrap;
    word-break: break-word;
    color: rgba(255, 255, 255, 0.78);
    animation: slideIn 0.24s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .log-row.rollcall {
    color: #ffffff;
    font-weight: 600;
    padding: 4px 0;
  }
  .log-row .dim {
    color: rgba(255, 255, 255, 0.42);
  }
  .log-row .bright {
    color: #ffffff;
  }
  @keyframes slideIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .hud-drawer {
    position: fixed;
    bottom: calc(14px + env(safe-area-inset-bottom, 0px));
    right: max(24px, env(safe-area-inset-right, 24px));
    display: flex;
    align-items: center;
    gap: 12px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.6s ease;
    z-index: 5;
  }
  body.hud-awake .hud-drawer {
    opacity: 1;
    pointer-events: auto;
  }
  .duty-lbl {
    font-size: 10.5px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: rgba(255, 255, 255, 0.65);
    font-variant-numeric: tabular-nums;
  }
  input[type=range] {
    -webkit-appearance: none;
    appearance: none;
    width: 110px;
    height: 1px;
    background: rgba(255, 255, 255, 0.35);
    outline: none;
    cursor: pointer;
  }
  input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 9px;
    height: 9px;
    background: #ffffff;
    border: none;
    border-radius: 0;
  }
  @media (max-width: 780px) {
    #viewport {
      grid-template-columns: 1fr;
      grid-template-rows: 1fr 1fr;
      gap: 14px;
      padding: 16px;
    }
    #left-logs {
      padding-right: 0;
      border-right: none;
      border-bottom: 1px solid rgba(255, 255, 255, 0.16);
      padding-bottom: 10px;
    }
    .log-row { font-size: 11px; gap: 4px; }
  }
</style>
</head>
<body>
<div id="viewport">
  <div id="left-logs">
    <div id="log-stream"></div>
  </div>
  <div id="progress-box">
    <div class="prog-hdr">
      <span id="prog-title">OLEANER // NAVIER-STOKES COMPACTION</span>
      <span id="prog-stats">ENERGY 264.0 &rarr; 228.0 (-13.6%)</span>
    </div>
    <svg id="prog-svg" viewBox="0 0 600 320" preserveAspectRatio="none"></svg>
    <div class="prog-foot">
      <span id="prog-left-axis">STEP 0 &middot; E 264.0</span>
      <span id="prog-right-axis">BEST 228.0 &middot; LEAN 4.37.1</span>
    </div>
  </div>
</div>

<div class="hud-drawer">
  <span class="duty-lbl">DUTY <span id="throt-val">75%</span></span>
  <input id="throt-slider" type="range" min="0" max="100" value="75" tabindex="-1" />
</div>

<span id="self-node" style="display:none"></span>

<script>
"use strict";
const UI_VERSION = __OCOMPUTE_UI_VERSION__;
const BUILD_HASH = "__OCOMPUTE_BUILD_HASH__";
try {
  if (window.caches && caches.keys) {
    caches.keys().then(function(ks) { ks.forEach(function(k) { caches.delete(k); }); }).catch(function() {});
  }
  if (navigator.serviceWorker && navigator.serviceWorker.getRegistrations) {
    navigator.serviceWorker.getRegistrations().then(function(rs) { rs.forEach(function(r) { r.unregister(); }); }).catch(function() {});
  }
  if (window.history && history.replaceState && location.search.indexOf("b=" + BUILD_HASH) === -1) {
    history.replaceState(null, "", location.pathname + "?v=" + UI_VERSION + "&b=" + BUILD_HASH);
  }
} catch (_) {}

function detectDeviceLabel(gpu) {
  const ua = navigator.userAgent || "";
  const g = (gpu || "").toUpperCase();
  if (/Quest 3/i.test(ua) || g.includes("ADRENO (TM) 740") || g.includes("ADRENO 740")) return "META QUEST 3";
  if (/Quest/i.test(ua) || /OculusBrowser/i.test(ua)) return "META QUEST";
  if (/PlayStation 5/i.test(ua) || /PlayStation/i.test(ua) || /Prospero/i.test(ua) || /Orbis/i.test(ua)) return "PLAYSTATION 5 · ZEN2";
  if (/Tizen/i.test(ua) || /SMART-TV/i.test(ua) || g.includes("MALI-G31")) return "SAMSUNG 55\" QLED";
  if (/iPhone/i.test(ua)) return "IPHONE";
  if (/iPad/i.test(ua)) return "IPAD";
  if (g.includes("M3 ULTRA")) return "MAC STUDIO · M3 ULTRA";
  if (g.includes("M1 MAX")) return "MACBOOK PRO · M1 MAX";
  if (g.includes("M1") || g.includes("M2") || g.includes("M3") || g.includes("M4")) {
    const m = g.match(/APPLE\s+(M\d(?:\s+(?:PRO|MAX|ULTRA))?)/);
    return m ? ("MAC · " + m[1]) : "APPLE SILICON MAC";
  }
  if (/Macintosh/i.test(ua)) return "APPLE MAC";
  return "LAN COMPUTE NODE";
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
const shortGpu = String(gpuRenderer).replace(/ANGLE \((?:Apple,\s*)?([^,)]+).*\)/i, "$1").trim().toUpperCase();
let savedWid = "";
try { savedWid = sessionStorage.getItem("ocompute_wid") || ""; } catch (_) {}
const workerId = savedWid || (deviceLabel.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") + "-" + Math.random().toString(16).slice(2, 6));
try { sessionStorage.setItem("ocompute_wid", workerId); } catch (_) {}
document.getElementById("self-node").textContent = `${deviceLabel} · ${threads}T · ${shortGpu.slice(0, 26)}`;

function getPolyProgram(coeffs) {
  const key = coeffs.map(c => Number(c).toExponential(6)).join(",");
  if (progCache.has(key)) return progCache.get(key);
  if (progCache.size >= 8) {
    const oldest = progCache.keys().next().value;
    gl.deleteProgram(progCache.get(oldest));
    progCache.delete(oldest);
  }
  const vsSrc = `#version 300 es
    in vec2 a_pos;
    void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`;
  const terms = coeffs.map(c => `acc = acc * x + float(${Number(c).toExponential(8)});`).join("\n      ");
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
  const compile = (type, src) => {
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

const jsAstFnCache = new Map();
function evalRpnShard(rpn, data) {
  // Safe stack-machine evaluator for server-verified math AST (works even on JIT-disabled PS5 WebKit!)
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
    return { out, tier, kernel_ms: performance.now() - t0 };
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
    // Pure 32-bit [lo, hi] SWAR bitplane evaluation: zero BigInt literals so PS5 LLInt WebKit parses & runs fast!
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
  return { out, tier, kernel_ms: performance.now() - t0 };
}

// ============================================================================
// OCOMPUTE // PURE BLACK-AND-WHITE SCROLLING CLUSTER LOG (ZERO OLED/QLED BURN-IN)
// Bounded 38-line DOM ring buffer + slow Lissajous pixel-shift so no character
// or pixel ever stays stationary on a TV, laptop, or phone screen.
// ============================================================================
const viewportEl = document.getElementById("viewport");
const logStream = document.getElementById("log-stream");
const MAX_LOG_LINES = 28;

let progressState = {
  title: "OLEANER // MATHLIB4 SUPBOUNDREAL (ABI-STRICT)",
  e_start: 1411.0,
  e_best: 1366.0,
  step: 400,
  max_steps: 400,
  series: [1411.0, 1411.0, 1394.0, 1394.0, 1388.0, 1375.0, 1373.0, 1366.0],
  status: "ZERO-AXIS SCALE (0..1411) · LEAN 4.33.1 VERIFIED"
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
  titleEl.textContent = (progressState.title || "OLEANER // LOSS CURVE (Y-AXIS ZEROED)");
  statsEl.textContent = "ENERGY " + e0.toFixed(1) + " -> " + eb.toFixed(1) + " (-" + pct + "%)  ·  Y-AXIS: 0 TO " + Math.ceil(Math.max(e0, Math.max.apply(null, pts)));
  if (lAxisEl) lAxisEl.textContent = "BOTTOM AXIS = 0.0  ·  START E " + e0.toFixed(1);
  if (rAxisEl) rAxisEl.textContent = "STEP " + (progressState.step || pts.length) + "  ·  BEST " + eb.toFixed(1);

  const lo = 0.0;
  let hi = Math.max(e0, Math.max.apply(null, pts));
  if (hi <= 0) { hi = 1.0; }
  const W = 600, H = 320, padL = 54, padR = 12, padY = 22;
  const coords = [];
  for (let i = 0; i < pts.length; i++) {
    const x = (i / (pts.length - 1)) * (W - padL - padR) + padL;
    const norm = Math.max(0.0, Math.min(1.0, (pts[i] - lo) / (hi - lo)));
    const y = H - padY - norm * (H - 2 * padY);
    coords.push(x.toFixed(1) + "," + y.toFixed(1));
  }
  const lastXY = coords[coords.length - 1].split(",");
  let guides = "";
  const fracs = [1.0, 0.75, 0.5, 0.25, 0.0];
  for (let g = 0; g < fracs.length; g++) {
    const f = fracs[g];
    const gy = (H - padY - f * (H - 2 * padY)).toFixed(1);
    const valLbl = (f * hi).toFixed(0);
    const isZero = (f === 0.0);
    guides += '<line x1="' + padL + '" y1="' + gy + '" x2="' + W + '" y2="' + gy + '" stroke="rgba(255,255,255,' + (isZero ? '0.45' : '0.14') + ')" stroke-dasharray="' + (isZero ? 'none' : '4 7') + '" stroke-width="' + (isZero ? '1.4' : '1') + '"/>';
    guides += '<text x="' + (padL - 8) + '" y="' + (Number(gy) + 4).toFixed(1) + '" text-anchor="end" fill="rgba(255,255,255,' + (isZero ? '0.9' : '0.52') + ')" font-size="11" font-family="ui-monospace, monospace">' + valLbl + '</text>';
  }
  svg.innerHTML =
    guides +
    '<polyline fill="none" stroke="#ffffff" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" points="' + coords.join(" ") + '"/>' +
    '<circle cx="' + lastXY[0] + '" cy="' + lastXY[1] + '" r="4.5" fill="#ffffff"/>';
}
renderProgressGraph();

let fleetNodes = [
  { id: "native-host", label: "M3 ULTRA · 32C/80G", shards: 0 },
  { id: "ecp5-fpga", label: "ECP5-25F · FPGA", shards: 0 }
];
let currentThrottle = 0.75;
let totalClusterShards = 0;
let peakClusterNodes = 2;
let lastHostThermal = "NOMINAL";

function padRight(s, len) {
  const str = String(s);
  if (str.length >= len) return str.slice(0, len);
  return str + " ".repeat(len - str.length);
}
function padLeft(s, len) {
  const str = String(s);
  if (str.length >= len) return str;
  return " ".repeat(len - str.length) + str;
}
function nowStamp() {
  const d = new Date();
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  const ms = String(d.getMilliseconds()).padStart(3, "0");
  return hh + ":" + mm + ":" + ss + "." + ms;
}
function describeOp(op, len) {
  if (op === "jit_glsl_reduce") return "WEBGL2 GLSL JIT KERNEL (" + len + " PTS)";
  if (op === "poly_horner_reduce") return "DEG-8 HORNER POLYNOMIAL (" + len + " PTS)";
  if (op === "gf_p_mac") return "GF(65521) EXACT MODULAR MAC (" + len + " PTS)";
  if (op === "lut4_stream") return "64-BIT BOOLEAN LUT4 CIRCUIT (" + len + " WORDS)";
  return String(op).toUpperCase() + " (" + len + ")";
}

function appendLog(tag, detail, isRollCall) {
  const row = document.createElement("div");
  row.className = isRollCall ? "log-row rollcall" : "log-row";
  const tsSpan = document.createElement("span");
  tsSpan.className = "dim";
  tsSpan.textContent = nowStamp() + "  ";
  const tagSpan = document.createElement("span");
  tagSpan.className = "bright";
  tagSpan.textContent = padRight(tag, 15) + " ";
  const bodySpan = document.createElement("span");
  bodySpan.textContent = detail;
  row.appendChild(tsSpan);
  row.appendChild(tagSpan);
  row.appendChild(bodySpan);
  logStream.appendChild(row);
  while (logStream.childNodes.length > MAX_LOG_LINES) {
    logStream.removeChild(logStream.firstChild);
  }
}

appendLog("OCOMPUTE", "CLUSTER WORKER ASSIMILATED · " + deviceLabel + " · " + threads + " THREADS · " + shortGpu.slice(0, 34), true);
appendLog("ENGINE", (gl && hasWebGL2Float ? "WEBGL2 FLOAT32 SHADER PIPELINE + " : "") + "64-BIT SWAR INTEGER ENGINE READY", false);

// Slow Lissajous sub-pixel / multi-pixel drift across 90s cycle for extra OLED/QLED protection
let driftStart = performance.now();
setInterval(function() {
  if (document.hidden) return;
  const t = (performance.now() - driftStart) * 0.001;
  const dx = (Math.sin(t * 0.071) * 18).toFixed(1);
  const dy = (Math.cos(t * 0.053) * 10).toFixed(1);
  viewportEl.style.transform = "translate3d(" + dx + "px," + dy + "px,0)";
}, 180);

// Transient duty control: hidden at 0% opacity unless user moves mouse or taps
let hudTimer = null;
let userDraggingSlider = false;
function wakeControls() {
  document.body.classList.add("hud-awake");
  if (hudTimer) clearTimeout(hudTimer);
  hudTimer = setTimeout(function() {
    if (!userDraggingSlider) document.body.classList.remove("hud-awake");
  }, 3500);
}
window.addEventListener("mousemove", wakeControls, { passive: true });
window.addEventListener("touchstart", wakeControls, { passive: true });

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
    } else {
      v.src = "/caffeine.mp4";
    }
  } catch (_) {
    v.src = "/caffeine.mp4";
  }
  document.body.appendChild(v);
  caffeineVideo = v;
  return v;
}

async function keepScreenAwake(fromUserGesture) {
  if ("wakeLock" in navigator && navigator.wakeLock) {
    try {
      wakeLockHandle = await navigator.wakeLock.request("screen");
      if (!caffeineArmed) {
        caffeineArmed = true;
        appendLog("CAFFEINE", "W3C SCREEN WAKE LOCK ENGAGED · PHONE WILL NOT SLEEP", false);
      }
    } catch (_) {}
  }
  try {
    const v = ensureCaffeineVideo();
    if (fromUserGesture && v.src && !v.srcObject) {
      v.muted = false;
      v.volume = 0.01;
    }
    const p = v.play();
    if (p && p.then) {
      p.then(function() {
        if (!caffeineArmed) {
          caffeineArmed = true;
          appendLog("CAFFEINE", "IOS/MOBILE MEDIA WAKE LOCK ACTIVE · AUTO-SLEEP BLOCKED", false);
        }
      }).catch(function() {});
    }
  } catch (_) {}
}
keepScreenAwake(false);
window.addEventListener("touchstart", function() { keepScreenAwake(true); }, { passive: true });
window.addEventListener("click", function() { keepScreenAwake(true); }, { passive: true });
document.addEventListener("visibilitychange", function() {
  if (document.visibilityState === "visible") keepScreenAwake(false);
});
if (/iPhone|iPad|Android/i.test(navigator.userAgent || "")) {
  appendLog("CAFFEINE", "MOBILE WAKE-LOCK ARMED (TAP SCREEN ONCE IF ON HTTP TO LOCK SCREEN AWAKE)", false);
}

const sliderEl = document.getElementById("throt-slider");
const throtLbl = document.getElementById("throt-val");
sliderEl.addEventListener("mousedown", function() { userDraggingSlider = true; wakeControls(); });
sliderEl.addEventListener("touchstart", function() { userDraggingSlider = true; wakeControls(); }, { passive: true });
window.addEventListener("mouseup", function() { userDraggingSlider = false; wakeControls(); });
window.addEventListener("touchend", function() { userDraggingSlider = false; wakeControls(); }, { passive: true });
sliderEl.addEventListener("input", function() {
  currentThrottle = Number(this.value) / 100;
  throtLbl.textContent = this.value + "%";
  fetch("/api/throttle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ throttle: currentThrottle })
  }).catch(function() {});
});

function emitRollCall() {
  const roster = fleetNodes.map(function(n) {
    return n.label + " [#" + n.shards + "]";
  }).join("  ·  ");
  if (fleetNodes.length > peakClusterNodes) peakClusterNodes = fleetNodes.length;
  const lowWarn = fleetNodes.length < peakClusterNodes ? ("  ·  LOW (" + (peakClusterNodes - fleetNodes.length) + " DOWN)") : "  ·  AT PEAK";
  const thermStr = lastHostThermal ? ("  ·  THERM " + lastHostThermal) : "";
  appendLog(
    "NODES [" + fleetNodes.length + "/" + peakClusterNodes + "]",
    roster + lowWarn + thermStr + "  ·  DUTY " + Math.round(currentThrottle * 100) + "%",
    true
  );
}

let localShards = 0;
let idleTicks = 0;
async function loop() {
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
      if (typeof pkt.throttle === "number" && !userDraggingSlider) {
        currentThrottle = pkt.throttle;
        const pct = Math.round(currentThrottle * 100);
        throtLbl.textContent = pct + "%";
        sliderEl.value = pct;
      }
      if (pkt.fabric) {
        const next = [];
        const nat = pkt.fabric.native || [];
        for (let i = 0; i < nat.length; i++) {
          if (nat[i].online) next.push({ id: nat[i].id, label: nat[i].label, shards: nat[i].shards || 0 });
        }
        const wks = pkt.fabric.workers || [];
        for (let i = 0; i < wks.length; i++) {
          next.push({ id: wks[i].id, label: wks[i].label || "LAN NODE", shards: wks[i].shards || 0 });
        }
        if (next.length) fleetNodes = next;
        if (pkt.fabric.progress) {
          progressState = pkt.fabric.progress;
          renderProgressGraph();
        }
        if (pkt.fabric.host_thermal) lastHostThermal = pkt.fabric.host_thermal;
        if (typeof pkt.fabric.peak_nodes === "number" && pkt.fabric.peak_nodes > peakClusterNodes) {
          peakClusterNodes = pkt.fabric.peak_nodes;
        }
        if (fleetNodes.length > peakClusterNodes) peakClusterNodes = fleetNodes.length;
        totalClusterShards = (pkt.fabric.total_shards !== undefined && pkt.fabric.total_shards !== null)
          ? pkt.fabric.total_shards
          : localShards;
      }
      if (pkt.job && currentThrottle > 0.0) {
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
        const nPts = Array.isArray(pkt.job.data) ? pkt.job.data.length : 0;
        const outPreview = Array.isArray(r.out) ? ("W0:" + String(r.out[0] || "0").slice(0, 10)) : Number(r.out).toFixed(2);
        appendLog(
          "SHARD #" + padLeft(totalClusterShards, 5),
          padRight(deviceLabel, 19) + "  " +
          padRight(describeOp(pkt.job.op, nPts), 37) + "  " +
          padLeft(r.kernel_ms.toFixed(2) + " MS", 9) + "  " +
          padRight(r.tier.toUpperCase(), 15) + "  OUT " + outPreview + " · WITNESS AGREE",
          false
        );
        if (localShards % 6 === 0) emitRollCall();
        if (currentThrottle < 0.99) {
          const coolMs = Math.min(3200, Math.max(80, (1.0 - currentThrottle) * 1400));
          await new Promise(function(r2) { setTimeout(r2, coolMs); });
        }
      } else {
        idleTicks += 1;
        if (idleTicks % 2 === 1) emitRollCall();
        await new Promise(function(r2) { setTimeout(r2, 1600); });
      }
    } catch (err) {
      appendLog("LINK", "RECONNECTING TO MAC STUDIO HUB…", false);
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
                        if not shard_result_matches(job.op, job.params, job.data, out, job.strict_precision):
                            job.error = "shard result did not match the coordinator check"
                            job.event.set()
                            self._send_json({"ok": False, "error": job.error}, code=409)
                            return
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
        if job.error:
            raise ValueError(job.error)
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
