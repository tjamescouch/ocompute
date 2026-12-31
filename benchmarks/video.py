"""Noise removal on a real clip: ocompute against ffmpeg's filters, file to file.

    python benchmarks/video.py clip.mp4 --via "(metal, strict=true)" --threads 4

Speed is measured with noise added to the clip, from decoding to the encoded
file, and again with no filter at all, which is the floor. Quality compares a
lossless copy of each result with the clip before the noise. The settings of the
other filters are the best of a few tried for this much noise.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

from ocompute import video


def ff(*cmd):
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-y", *cmd], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-1500:])
    return r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--via", default="auto")
    ap.add_argument("--threads", type=int, default=4, help="for ffmpeg: decoder, filter and x264 each")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--slow-frames", type=int, default=20, help="for ffmpeg's slow filters")
    ap.add_argument("--size", default="", help="scale the clip first, as in 1920:1080")
    ap.add_argument("--noise", type=int, default=20)
    ap.add_argument("--strength", type=float, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--encoder", default="libx264 -preset veryfast -crf 18", help="or h264_videotoolbox -q:v 65")
    ap.add_argument("--filter", action="append", default=[], help="another ffmpeg filter to include")
    ap.add_argument("--json")
    a = ap.parse_args()
    t = ["-threads", str(a.threads)]
    enc = ["-c:v", *a.encoder.split(), "-pix_fmt", "yuv420p", *(t if "264 " in a.encoder and "videotoolbox" not in a.encoder else [])]
    lossless = ["-c:v", "ffv1", "-pix_fmt", "yuv420p"]
    d = tempfile.mkdtemp(prefix="oc-video-")
    try:
        clean, noisy = f"{d}/clean.mkv", f"{d}/noisy.mp4"
        ff("-stream_loop", "20", "-i", a.clip, "-an", "-frames:v", str(a.frames), "-vf", (f"scale={a.size}," if a.size else "") + "format=yuv420p", *lossless, clean)
        ff("-i", clean, "-vf", f"noise=alls={a.noise}:allf=t:all_seed=7", "-c:v", "libx264", "-preset", "veryfast", "-crf", "8", "-pix_fmt", "yuv420p", noisy)

        def filt(name, n):
            return lambda out, e: ff(*t, "-filter_threads", str(a.threads), "-i", noisy, "-an", "-frames:v", str(n), *(["-vf", name] if name else []), *e, out)

        def ours(out, e):
            return video.denoise(noisy, out, a.via, strength=a.strength, encode=e, decode=t, overwrite=True)

        jobs = [("no filter", filt("", a.frames), a.frames), ("ocompute", ours, a.frames), ("ffmpeg hqdn3d", filt("hqdn3d=30", a.frames), a.frames),
                ("ffmpeg fftdnoiz", filt("fftdnoiz=sigma=20:prev=1:next=1", a.slow_frames), a.slow_frames),
                ("ffmpeg nlmeans", filt(f"nlmeans=s={a.strength}", a.slow_frames), a.slow_frames)]
        jobs += [(f"ffmpeg {f}", filt(f, a.frames), a.frames) for f in a.filter]
        rows = {}
        for name, job, n in jobs:
            rep = job(f"{d}/q.mkv", lossless)
            first = {"compile_s": rep.compile_s} if name == "ocompute" else {}
            log = ff("-i", f"{d}/q.mkv", "-i", clean, "-frames:v", str(n), "-lavfi", "[0:v]split[a][b];[1:v]split[c][d];[a][c]psnr=shortest=1;[b][d]ssim=shortest=1", "-f", "null", "-")
            rows[name] = {"frames": n, "psnr": float(re.search(r"PSNR.*average:([\d.]+)", log)[1]), "ssim": float(re.search(r"SSIM.*All:([\d.]+)", log)[1]), "fps": [], **first}
        for _ in range(a.rounds):  # taken in turn, so that a busy moment does not fall on one of them
            for name, job, n in jobs:
                t0 = time.perf_counter()
                rep = job(f"{d}/s.mp4", enc)
                rows[name]["fps"].append(n / (time.perf_counter() - t0))
                if name == "ocompute":
                    rows[name].update(ms_a_frame=1e3 * rep.compute_s / n, device_ms=1e3 * rep.kernel_s / n,
                                      decode_wait_s=rep.decode_wait_s, encode_wait_s=rep.encode_wait_s, targets=rep.targets)
        for name, r in rows.items():
            f = sorted(r["fps"])
            print(f"{name:34} {f[len(f) // 2]:8.1f} fps  ({f[0]:.1f} to {f[-1]:.1f})  PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.4f}")
        print({k: v for k, v in rows["ocompute"].items() if k not in ("fps", "psnr", "ssim")})
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"args": vars(a), "load": os.getloadavg(), "rows": rows}, f, indent=1)
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    main()
