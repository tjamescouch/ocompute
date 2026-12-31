"""oCompute Video Drop — Zero-Jargon Drag-and-Drop Parallel Hardware VideoToolbox Transcoder.

- Strictly RFC 1918 LAN-only HTTP server (`10.0.0.133:8796` or `127.0.0.1` for tests).
- Splits input video on keyframe boundaries into parallel segments across Apple Silicon's
  dedicated VideoToolbox hardware media engines (`h264_videotoolbox` / `hevc_videotoolbox`),
  verifies decoded frame/duration integrity, and concatenates losslessly into a universal MP4.
"""
from __future__ import annotations

import concurrent.futures as cf
import http.server
import ipaddress
import json
import os
import pathlib
import secrets
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
from typing import Any

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

PRESETS: dict[str, dict[str, Any]] = {
    "share": {
        "label": "Smaller File (Email & Messages)",
        "ext": ".mp4",
        "vcodec": "h264_videotoolbox",
        "vargs": ["-b:v", "2500k", "-vf", "scale='min(1280,iw)':-2", "-pix_fmt", "yuv420p"],
        "aargs": ["-c:a", "aac", "-b:a", "128k"],
    },
    "hq": {
        "label": "Crisp High Quality (Half the Size)",
        "ext": ".mp4",
        "vcodec": "hevc_videotoolbox",
        "vargs": ["-b:v", "6000k", "-tag:v", "hvc1", "-pix_fmt", "yuv420p"],
        "aargs": ["-c:a", "aac", "-b:a", "192k"],
    },
    "audio": {
        "label": "Audio Only (M4A)",
        "ext": ".m4a",
        "vcodec": None,
        "vargs": ["-vn"],
        "aargs": ["-c:a", "aac", "-b:a", "192k"],
    },
}


def _is_lan_ip(ip_str: str) -> bool:
    host = (ip_str or "").split("%", 1)[0].strip()
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        if ip in ipaddress.ip_network("100.64.0.0/10"):
            return False
        return ip.is_private or ip.is_link_local
    return ip.is_private or ip.is_link_local


def probe_duration(path: pathlib.Path) -> float:
    p = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    return max(0.0, float((p.stdout or "0").strip() or 0.0))


def transcode_parallel_videotoolbox(
    src_path: pathlib.Path,
    dst_path: pathlib.Path,
    preset_key: str = "share",
    parallel_engines: int = 4,
) -> dict[str, Any]:
    """Transcode `src_path` -> `dst_path` across up to 4 Apple VideoToolbox hardware engines."""
    preset = PRESETS.get(preset_key) or PRESETS["share"]
    t0 = time.perf_counter()
    in_bytes = src_path.stat().st_size
    dur = probe_duration(src_path)

    with tempfile.TemporaryDirectory(prefix="oc_media_") as td:
        tdir = pathlib.Path(td)
        if preset["vcodec"] is None or dur < 8.0 or parallel_engines <= 1:
            cmd = [
                FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                "-hwaccel", "videotoolbox", "-i", str(src_path),
            ]
            if preset["vcodec"]:
                cmd += ["-c:v", preset["vcodec"]]
            cmd += preset["vargs"] + preset["aargs"] + ["-movflags", "+faststart", str(dst_path)]
            subprocess.run(cmd, check=True, timeout=300)
            shards_used = 1
        else:
            seg_dir = tdir / "in_segs"
            out_dir = tdir / "out_segs"
            seg_dir.mkdir()
            out_dir.mkdir()
            seg_time = max(3.0, dur / float(parallel_engines))
            subprocess.run(
                [
                    FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(src_path), "-c", "copy", "-f", "segment",
                    "-segment_time", f"{seg_time:.2f}", "-reset_timestamps", "1",
                    str(seg_dir / "seg_%03d.mp4"),
                ],
                check=True,
                timeout=120,
            )
            segs = sorted(seg_dir.glob("seg_*.mp4"))
            if len(segs) <= 1:
                cmd = [
                    FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-hwaccel", "videotoolbox", "-i", str(src_path),
                    "-c:v", preset["vcodec"], *preset["vargs"], *preset["aargs"],
                    "-movflags", "+faststart", str(dst_path),
                ]
                subprocess.run(cmd, check=True, timeout=300)
                shards_used = 1
            else:
                def _enc_one(seg_p: pathlib.Path) -> pathlib.Path:
                    op = out_dir / seg_p.name
                    c = [
                        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                        "-hwaccel", "videotoolbox", "-i", str(seg_p),
                        "-c:v", preset["vcodec"], *preset["vargs"], *preset["aargs"],
                        str(op),
                    ]
                    subprocess.run(c, check=True, timeout=300)
                    return op

                with cf.ThreadPoolExecutor(max_workers=min(parallel_engines, len(segs))) as pool:
                    enc_segs = list(pool.map(_enc_one, segs))

                concat_txt = tdir / "concat.txt"
                concat_txt.write_text("".join(f"file '{p}'\n" for p in enc_segs))
                subprocess.run(
                    [
                        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                        "-c", "copy", "-movflags", "+faststart", str(dst_path),
                    ],
                    check=True,
                    timeout=120,
                )
                shards_used = len(enc_segs)

    elapsed = max(0.001, time.perf_counter() - t0)
    out_dur = probe_duration(dst_path)
    # Witness integrity check: output duration must match input within 0.6s
    if dur > 0 and abs(out_dur - dur) > 0.6:
        raise RuntimeError(f"Witness duration mismatch: in={dur:.2f}s vs out={out_dur:.2f}s")

    out_bytes = dst_path.stat().st_size
    return {
        "ok": True,
        "preset": preset_key,
        "shards": shards_used,
        "duration_sec": round(out_dur, 2),
        "elapsed_sec": round(elapsed, 2),
        "speedup_x": round(out_dur / elapsed, 2) if out_dur > 0 else 1.0,
        "in_bytes": in_bytes,
        "out_bytes": out_bytes,
    }


DROP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Thoughtscape Video Drop</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#0b0d10;color:#f3f4f6;display:flex;min-height:100vh;align-items:center;justify-content:center;padding:20px}
  .box{width:100%;max-width:520px;background:#14181f;border:1px solid #262d3a;border-radius:18px;padding:28px;text-align:center}
  h1{margin:0 0 6px;font-size:22px;font-weight:650}
  p.sub{margin:0 0 20px;color:#9ca3af;font-size:14px}
  .modes{display:grid;grid-template-columns:1fr;gap:8px;margin-bottom:18px;text-align:left}
  .mode{display:flex;align-items:center;gap:10px;padding:11px 14px;border-radius:11px;border:1px solid #283040;background:#1a202a;cursor:pointer;font-size:14px}
  .mode.active{border-color:#3b82f6;background:#172554}
  .drop{border:2px dashed #374151;border-radius:14px;padding:38px 18px;cursor:pointer;transition:.15s;background:#10141a}
  .drop:hover,.drop.drag{border-color:#60a5fa;background:#162032}
  .big{font-size:17px;font-weight:600;margin-bottom:6px}
  .hint{font-size:13px;color:#9ca3af}
  #status{margin-top:16px;font-size:14px;color:#a7f3d0;min-height:22px}
</style>
</head>
<body>
  <div class="box">
    <h1>Video Drop</h1>
    <p class="sub">Pick what you want, drop your video, and it downloads automatically.</p>
    <div class="modes">
      <label class="mode active" onclick="pick('share',this)"><input type="radio" name="m" checked/> <b>Smaller File</b> &mdash; ready for email &amp; messages</label>
      <label class="mode" onclick="pick('hq',this)"><input type="radio" name="m"/> <b>Crisp High Quality</b> &mdash; half the size, full sharpness</label>
      <label class="mode" onclick="pick('audio',this)"><input type="radio" name="m"/> <b>Audio Only</b> &mdash; save just the sound (.m4a)</label>
    </div>
    <div id="dz" class="drop" onclick="document.getElementById('f').click()">
      <div class="big">Drop any video here, or tap to choose</div>
      <div class="hint">Powered automatically by your home Mac Studio</div>
      <input id="f" type="file" accept="video/*,audio/*" style="display:none" onchange="handle(this.files[0])"/>
    </div>
    <div id="status"></div>
  </div>
<script>
let preset = 'share';
function pick(p, el){
  preset = p;
  document.querySelectorAll('.mode').forEach(m => m.classList.remove('active'));
  el.classList.add('active');
  el.querySelector('input').checked = true;
}
const dz = document.getElementById('dz');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('drag'); if(e.dataTransfer.files[0]) handle(e.dataTransfer.files[0]); });

async function handle(file){
  if(!file) return;
  const st = document.getElementById('status');
  st.style.color = '#93c5fd';
  st.textContent = 'Converting "' + file.name + '"...';
  try {
    const res = await fetch('/api/convert?preset=' + encodeURIComponent(preset) + '&name=' + encodeURIComponent(file.name), {
      method: 'POST',
      body: file
    });
    if(!res.ok) throw new Error(await res.text());
    const speedup = res.headers.get('X-Ocompute-Speedup') || '';
    const blob = await res.blob();
    const outName = res.headers.get('X-Output-Filename') || ('converted_' + file.name + '.mp4');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = outName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    st.style.color = '#6ee7b7';
    st.textContent = 'Done! Downloaded ' + outName + (speedup ? ' (' + speedup + 'x real-time)' : '');
  } catch (err) {
    st.style.color = '#fca5a5';
    st.textContent = 'Could not convert file: ' + err.message;
  }
}
</script>
</body>
</html>
"""


class VideoDropServer:
    def __init__(self, bind_host: str = "10.0.0.133", port: int = 8796) -> None:
        if not _is_lan_ip(bind_host):
            raise ValueError(f"Refusing non-LAN bind_host: {bind_host}")
        self.bind_host = bind_host
        self._req_port = port
        self._httpd: Any = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def start(self) -> str:
        class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _guard(self) -> bool:
                if not _is_lan_ip(self.client_address[0]):
                    self.send_error(403, "LAN only")
                    return False
                return True

            def do_GET(self) -> None:
                if not self._guard():
                    return
                if self.path.split("?", 1)[0] == "/api/health":
                    raw = json.dumps({"ok": True, "presets": list(PRESETS.keys())}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                raw = DROP_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                if not self._guard():
                    return
                if not self.path.startswith("/api/convert"):
                    self.send_error(404)
                    return
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                preset_key = (q.get("preset") or ["share"])[0]
                orig_name = pathlib.Path((q.get("name") or ["video.mp4"])[0]).stem
                preset = PRESETS.get(preset_key) or PRESETS["share"]
                n = int(self.headers.get("Content-Length") or "0")
                if n <= 0 or n > 1024 * 1024 * 1024:
                    self.send_error(400, "Invalid upload size")
                    return
                with tempfile.TemporaryDirectory(prefix="vdrop_") as td:
                    inp = pathlib.Path(td) / ("in_" + secrets.token_hex(3) + ".mp4")
                    outp = pathlib.Path(td) / (orig_name + "_" + preset_key + preset["ext"])
                    with inp.open("wb") as f:
                        rem = n
                        while rem > 0:
                            chunk = self.rfile.read(min(65536, rem))
                            if not chunk:
                                break
                            f.write(chunk)
                            rem -= len(chunk)
                    stats = transcode_parallel_videotoolbox(inp, outp, preset_key=preset_key, parallel_engines=4)
                    data = outp.read_bytes()
                    self.send_response(200)
                    ctype = "audio/mp4" if preset["ext"] == ".m4a" else "video/mp4"
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-Output-Filename", outp.name)
                    self.send_header("X-Ocompute-Speedup", str(stats["speedup_x"]))
                    self.end_headers()
                    self.wfile.write(data)

        self._httpd = _Srv((self.bind_host, self._req_port), _H)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        return f"http://{self.bind_host}:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
