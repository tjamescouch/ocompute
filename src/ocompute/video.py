"""Heavy per-frame work on a video file: ffmpeg decodes and encodes, ocompute computes.

    python -m ocompute.video noisy.mp4 clean.mp4 --strength 6

A codec's own steps stay with ffmpeg, which hands them to the machine's media
hardware where it can: they are sequential, and nothing here would help. What
fits is arithmetic over whole frames. `denoise` is the one built in; `apply`
runs any function of a frame's planes.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .ir import Graph, IRError, Node, binary, broadcast, cast, concat, const, dtype_of, f32, i32, iterate, reshape, stack, take, trace, u32, unary, where
from .runtime import Runtime, runtime


class VideoError(RuntimeError):
    """A video could not be read, computed or written."""


# ---------------------------------------------------------------- frames as words

# A frame crosses to the device as it came from the decoder, four bytes to a
# u32, so no carrier for bytes is needed and nothing is copied that is not used.


@dataclass(frozen=True)
class Format:
    """Planes of 8-bit samples, or of 10-bit ones in two bytes each."""

    shapes: tuple[tuple[int, int], ...]  # (height, width) of each plane
    depth: int = 8

    @property
    def samples(self) -> int:
        return sum(h * w for h, w in self.shapes)

    @property
    def nbytes(self) -> int:
        return self.samples * (1 if self.depth == 8 else 2)

    @property
    def words(self) -> int:
        return -(-self.nbytes // 4)


def _unpack(words: Node, fmt: Format) -> list[Node]:
    """The planes as f32, on the 0 to 255 scale at any depth."""
    bits = 8 if fmt.depth == 8 else 16
    each = stack([(words >> s) & (2**bits - 1) for s in range(0, 32, bits)], -1)
    flat = cast(reshape(each, -1), f32) * (1 / 2 ** (fmt.depth - 8))
    out, at = [], 0
    for h, w in fmt.shapes:
        out.append(reshape(flat[at:at + h * w], (h, w)))
        at += h * w
    return out


def _pack(planes: Sequence[Node], depth: int) -> tuple[Node, Format]:
    for p in planes:
        if p.dtype != f32 or p.ndim != 2:
            raise IRError(f"a plane must be f32 with two axes, got {p.dtype}{p.shape}")
    fmt = Format(tuple(p.shape for p in planes), depth)
    bits = 8 if depth == 8 else 16
    k, top = 32 // bits, float(2**depth - 1)
    x = concat([reshape(p, -1) for p in planes])
    x = binary("max", binary("min", x * float(2 ** (depth - 8)) + 0.5, top), 0.0)
    q = cast(x, u32)
    if pad := fmt.words * k - q.size:
        q = concat([q, const(np.zeros(pad, np.uint32))])
    q = reshape(q, (fmt.words, k))
    out = q[:, 0]
    for i in range(1, k):
        out = out | (q[:, i] << (i * bits))
    return out, fmt


def frame_graph(fn: Callable, fmt: Format) -> tuple[Graph, Format]:
    """`fn`, from planes to planes, as a program from one packed frame to another."""
    made = []

    def whole(words):
        out = fn(*_unpack(words, fmt))
        packed, f = _pack(out if isinstance(out, (tuple, list)) else [out], fmt.depth)
        made.append(f)
        return packed

    g, _ = trace(whole, [(u32, (fmt.words,))])
    return g, made[0]


# ---------------------------------------------------------------- non-local means


def nlmeans(strength: float = 6.0, patch: int = 7, research: int = 15, batch: int = 8) -> Callable:
    """Remove noise by averaging each pixel with those whose surroundings look alike.

    The same sum as ffmpeg's `nlmeans=s=strength:p=patch:r=research`: every
    pixel in a `research`-wide square is weighted by exp(-D / (10 strength)^2),
    D the squared difference of the two `patch`-wide squares.
    """
    if patch < 1 or research < 3 or not (patch & 1 and research & 1):
        raise ValueError("patch and research must be odd, and research at least 3")
    if not 0 < strength <= 30:
        raise ValueError("strength must be above 0 and at most 30")
    p, r = patch // 2, research // 2
    # The weight of x and x + o is also that of x + o and x, so half the offsets do.
    half = [(y, x) for y in range(r + 1) for x in range(-r, r + 1) if (y, x) > (0, 0)]
    # Tried `batch` at a time: fewer passes over the running sums.
    turns = -(-len(half) // batch)
    h2 = (10.0 * strength) ** 2
    limit = float(max(1, int(math.log(255) * h2)))  # ffmpeg gives patches further apart no weight

    def plane(a: Node) -> Node:
        H, W = a.shape
        e = r + p
        P = a
        for ax, n in ((0, H), (1, W)):  # edges repeat outward
            P = take(P, const(np.clip(np.arange(-e, n + e), 0, n - 1).astype(np.int32)), ax)
        S = W + 2 * e
        flat = reshape(P, -1)
        off = np.array(half + [(H, 0)] * (turns * batch - len(half)), np.int32).reshape(turns, batch, 2)  # (H, 0) is never inside
        oy, ox = const(off[..., 0]), const(off[..., 1])
        step = const(np.where(off[..., 0] < H, off[..., 0] * S + off[..., 1], 0).astype(np.int32))

        def grid(top, left, h, w, stride):
            ys, xs = const(((np.arange(h) + top) * stride).astype(np.int32)[:, None]), const((np.arange(w) + left).astype(np.int32)[None])
            return broadcast(ys, (h, w)) + broadcast(xs, (h, w))

        here = grid(e - p, e - p, H + 2 * p, W + 2 * p, S)  # patches reach p beyond the frame
        middle, own = grid(e, e, H, W, S), grid(0, 0, H, W, W)
        row, col = const(np.arange(H, dtype=np.int32)[:, None]), const(np.arange(W, dtype=np.int32)[None])
        near = P[e - p:e + p + H, e - p:e + p + W]

        def inside(dy, dx):
            y, x = broadcast(row, (H, W)) + dy, broadcast(col, (H, W)) + dx
            return (y >= 0) & (y < H) & (x >= 0) & (x < W)

        def turn(t, total, weight):
            for j in range(batch):
                s, dy, dx = (reshape(take(v[:, j], reshape(t, (1,))), ()) for v in (step, oy, ox))
                d = near - take(flat, here + s)
                d = d * d
                tall = d[0:H]
                for k in range(1, patch):
                    tall = tall + d[k:k + H]
                D = tall[:, 0:W]
                for k in range(1, patch):
                    D = D + tall[:, k:k + W]
                w = where((D < limit) & inside(dy, dx), unary("exp", D * (-1 / h2)), 0.0)
                back = where(inside(-dy, -dx), take(reshape(w, -1), own - (dy * W + dx)), 0.0)
                total = total + w * take(flat, middle + s) + back * take(flat, middle - s)
                weight = weight + w + back
            return total, weight

        zero = broadcast(const(0.0, f32), (H, W))
        total, weight = iterate(turn, (zero, zero), turns)
        return (total + a) / (weight + 1.0)

    return lambda *planes: tuple(plane(a) for a in planes)


# ---------------------------------------------------------------- files

# Between the programs a video travels as YUV4MPEG: a text header, then for each
# frame a line and its planes. ffmpeg has by then applied any rotation and made
# the frame rate constant, so the header is true of the frames that follow.

_CHROMA = {"420": (2, 2), "422": (2, 1), "444": (1, 1), "mono": None}  # how much smaller, across and down


def _y4m(line: bytes) -> tuple[Format, dict[str, str]]:
    if not line.startswith(b"YUV4MPEG2 "):
        raise VideoError("ffmpeg produced no video frames")
    tags: dict[str, str] = {}
    for t in line.decode("ascii", "replace").split()[1:]:
        tags.setdefault(t[0], t[1:])  # the X tags repeat; the first is not used
    w, h, c = int(tags["W"]), int(tags["H"]), tags.get("C", "420")
    base = next((k for k in _CHROMA if c.startswith(k)), None)
    if base is None:
        raise VideoError(f"cannot read the pixel layout {c!r}")
    depth = 10 if c in ("420p10", "422p10", "444p10", "mono10") else 8
    sub = _CHROMA[base]
    chroma = () if sub is None else ((-(-h // sub[1]), -(-w // sub[0])),) * 2
    return Format(((h, w), *chroma), depth), tags


def _header(fmt: Format, tags: dict[str, str]) -> bytes:
    (h, w), chroma = fmt.shapes[0], fmt.shapes[1:]
    kind = "mono" if not chroma else next((k for k, s in _CHROMA.items() if s and chroma == ((-(-h // s[1]), -(-w // s[0])),) * 2), None)
    if kind is None:
        raise VideoError(f"no video has planes of the shapes {fmt.shapes}")
    if fmt.depth == 10:
        kind += "10" if kind == "mono" else "p10"
    elif kind == tags.get("C", "")[:3]:
        kind = tags["C"]  # it may also say where the chroma samples sit
    keep = [t + tags[t] for t in "FIA" if t in tags]
    return " ".join(["YUV4MPEG2", f"W{w}", f"H{h}", *keep, f"C{kind}", f"XYSCSS={kind.upper()}"]).encode() + b"\n"


def _tool(name: str) -> str:
    if not (path := shutil.which(name)):
        raise VideoError(f"{name} is not installed; it reads and writes the video files")
    return path


def _probe(src: str) -> dict:
    r = subprocess.run([_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", _file(src)], capture_output=True, text=True)
    streams = json.loads(r.stdout or "{}").get("streams") or []
    if r.returncode or not streams:
        raise VideoError(f"{src} has no video that ffmpeg can read{': ' + r.stderr.strip()[-300:] if r.stderr.strip() else ''}")
    return streams[0]


def _file(path: str) -> str:
    return "file:" + os.path.abspath(path)  # never an option or a network address


def _layout(pix_fmt: str) -> str:
    """The layout to work in: as the file has it, unless that has no equal here."""
    deep = any(x in pix_fmt for x in ("p10", "p010", "p210", "p410", "p12", "p16", "p012", "p016", "10le", "12le", "16le", "10be", "12be", "16be"))
    if pix_fmt.startswith("gray"):
        return "gray10le" if deep else "gray"
    c = "444" if any(x in pix_fmt for x in ("444", "rgb", "bgr", "gbr", "p410", "nv24")) else "422" if any(x in pix_fmt for x in ("422", "p210", "nv16", "yuyv", "uyvy")) else "420"
    return f"yuv{c}p" + ("10le" if deep else "")


def _encoder(fmt: Format) -> list[str]:
    have = subprocess.run([_tool("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    deep, plain = fmt.depth == 10, len(fmt.shapes) == 3 and fmt.shapes[1][0] == -(-fmt.shapes[0][0] // 2) and fmt.shapes[1][1] == -(-fmt.shapes[0][1] // 2)
    hw = "hevc_videotoolbox" if deep else "h264_videotoolbox"
    if plain and f" {hw} " in have and sys.platform == "darwin":  # the Mac's own media hardware
        return ["-c:v", hw, "-q:v", "65", *(["-profile:v", "main10", "-tag:v", "hvc1"] if deep else [])]
    if deep and " libx265 " in have:
        return ["-c:v", "libx265", "-crf", "18", "-preset", "fast", "-tag:v", "hvc1", "-x265-params", "log-level=error"]
    return ["-c:v", "libx264", "-crf", "17", "-preset", "fast"] if " libx264 " in have else []


@dataclass
class Report:
    """What a run did, and where its time went."""

    frames: int = 0
    seconds: float = 0.0  # start to finish, with decoding and encoding
    compute_s: float = 0.0  # inside ocompute, with the copies to and from the device
    kernel_s: float = 0.0  # as the target reports it
    compile_s: float = 0.0
    decode_wait_s: float = 0.0  # ocompute idle: no decoded frame yet
    encode_wait_s: float = 0.0  # ocompute idle: the encoder is behind
    targets: dict[str, int] = field(default_factory=dict)  # frames each did
    size: tuple[int, int] = (0, 0)
    notes: list[str] = field(default_factory=list)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0

    def __str__(self) -> str:
        where_ = ", ".join(f"{n} on {t}" for t, n in self.targets.items())
        per = 1e3 * self.compute_s / max(self.frames, 1)
        return "\n".join([f"{self.frames} frames of {self.size[0]}x{self.size[1]} in {self.seconds:.1f} s ({self.fps:.1f} a second): {where_}",
                          f"computing {per:.1f} ms a frame, {self.compile_s:.1f} s compiling, "
                          f"{self.decode_wait_s:.1f} s waiting for the decoder, {self.encode_wait_s:.1f} s for the encoder", *self.notes])


_END = object()


class _Pipe:
    """One ffmpeg and the thread that feeds or drains it."""

    def __init__(self, cmd: list[str], stop: threading.Event, **k):
        self.err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stderr=self.err, **k)
        self.q: queue.Queue = queue.Queue(4)
        self.stop, self.error = stop, None

    def start(self, work: Callable):
        def run():
            try:
                work()
            except BaseException as e:  # handed to the caller by `get` or `put`
                self.error = e
            finally:
                self.done.set()
        self.done = threading.Event()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def put(self, x):
        while not self.stop.is_set():
            if self.error:
                raise self.error
            with contextlib.suppress(queue.Full):
                return self.q.put(x, timeout=0.2)
        raise VideoError("stopped")

    def get(self):
        while not self.stop.is_set():
            with contextlib.suppress(queue.Empty):
                return self.q.get(timeout=0.2)
            if self.error:
                raise self.error
        raise VideoError("stopped")

    def complaint(self) -> str:
        self.err.seek(0)
        return self.err.read().decode("utf-8", "replace").strip()[-600:]

    def finish(self, what: str):
        if self.proc.wait():
            raise VideoError(f"ffmpeg could not {what}: {self.complaint()}")

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        if hasattr(self, "thread"):
            self.thread.join()
        for f in (self.proc.stdin, self.proc.stdout, self.err):
            if f:
                with contextlib.suppress(OSError):
                    f.close()


def apply(fn: Callable, src: str, dst: str, via: str = "auto", *, encode: Sequence[str] | None = None, decode: Sequence[str] = (),
          frames: int | None = None, overwrite: bool = False, rt: Runtime | None = None) -> Report:
    """Write `dst`: the video `src` with `fn` applied to every frame.

    `fn` takes a frame's planes, brightness first and then the two of color,
    each f32 with axes (row, column) and values from 0 to 255, and returns as
    many. They may be of another size. Sound is copied as it is. `encode` and
    `decode` are ffmpeg options for the output and the input video.
    """
    src, dst = os.fspath(src), os.fspath(dst)
    if not os.path.isfile(src):
        raise VideoError(f"{src}: no such file")
    if os.path.exists(dst):
        if os.path.samefile(src, dst):
            raise VideoError("the output would replace the input")
        if not overwrite:
            raise VideoError(f"{dst} exists already")
    rt, ff, info, rep = rt or runtime(), _tool("ffmpeg"), _probe(src), Report()
    quiet = [ff, "-nostdin", "-hide_banner", "-v", "error"]
    layout = _layout(info.get("pix_fmt", ""))
    if info.get("color_transfer") == "smpte2084":
        rep.notes.append("this is HDR10 video: its colors are kept, but not its mastering or Dolby Vision data")
    stem, ext = os.path.splitext(dst)
    part, stop, t0 = f"{stem}.part-{os.getpid()}{ext}", threading.Event(), time.perf_counter()
    limit = ["-frames:v", str(frames)] if frames else []
    down = up = None
    try:
        down = _Pipe([*quiet, *decode, "-i", _file(src), "-map", "0:v:0", *limit, "-pix_fmt", layout, "-strict", "-1", "-f", "yuv4mpegpipe", "-"], stop, stdout=subprocess.PIPE)
        first = down.proc.stdout.readline(1000)
        if not first:
            down.finish(f"decode {src}")
        fmt, tags = _y4m(first)
        g, made = frame_graph(fn, fmt)

        def read():
            while line := down.proc.stdout.readline(1000):
                if not line.startswith(b"FRAME"):
                    raise VideoError("the decoder's output is out of step")
                buf = np.zeros(fmt.words, np.uint32)
                if down.proc.stdout.readinto(memoryview(buf).cast("B")[:fmt.nbytes]) != fmt.nbytes:
                    raise VideoError(f"{src} ends in the middle of a frame")
                down.put(buf)
            down.finish(f"decode {src}")
            down.put(_END)

        colors = [x for flag, key in (("-color_range", "color_range"), ("-color_primaries", "color_primaries"), ("-color_trc", "color_transfer"), ("-colorspace", "color_space"))
                  if (v := info.get(key)) and v not in ("unknown", "reserved") for x in (flag, v)]
        same = os.path.splitext(src)[1].lower() == ext.lower()  # other containers may not hold these subtitles
        up = _Pipe([*quiet, "-y", *colors[:2], "-f", "yuv4mpegpipe", "-i", "-", "-i", _file(src), "-map", "0:v:0", "-map", "1:a?", *(["-map", "1:s?"] if same else []),
                    "-map_metadata", "1", "-c", "copy", *(_encoder(made) if encode is None else encode), *colors, *(["-shortest"] if frames else []), _file(part)],
                   stop, stdin=subprocess.PIPE)

        def write():
            try:
                up.proc.stdin.write(_header(made, tags))
                while (x := up.get()) is not _END:
                    up.proc.stdin.write(b"FRAME\n")
                    up.proc.stdin.write(memoryview(x).cast("B")[:made.nbytes])
                up.proc.stdin.close()
            except BrokenPipeError:
                up.proc.wait()
                raise VideoError(f"ffmpeg could not write {dst}: {up.complaint()}") from None
            up.finish(f"write {dst}")

        down.start(read)
        up.start(write)
        rep.size = made.shapes[0][::-1]
        while True:
            t = time.perf_counter()
            x = down.get()
            rep.decode_wait_s += time.perf_counter() - t
            if x is _END:
                break
            t = time.perf_counter()
            w = rt.run(g, [x], via)
            y = np.ascontiguousarray(w.value)
            for r in w.provenance:
                rep.targets[r.target] = rep.targets.get(r.target, 0) + 1
                rep.kernel_s, rep.compile_s = rep.kernel_s + r.kernel_s, rep.compile_s + r.compile_s
                rep.notes += [n for n in r.notes if n not in rep.notes]
            rep.frames += 1
            t1 = time.perf_counter()
            rep.compute_s += t1 - t - sum(r.compile_s for r in w.provenance)
            up.put(y)
            rep.encode_wait_s += time.perf_counter() - t1
        up.put(_END)
        while not up.done.wait(0.2):
            pass
        if up.error:
            raise up.error
        if not rep.frames:
            raise VideoError(f"{src} has no frames")
        os.replace(part, dst)
    finally:
        stop.set()
        for p in (down, up):
            if p:
                p.close()
        with contextlib.suppress(OSError):
            os.unlink(part)
    rep.seconds = time.perf_counter() - t0
    return rep


def denoise(src: str, dst: str, via: str = "auto", *, strength: float = 6.0, patch: int = 7, research: int = 15, **k) -> Report:
    """Write `dst`: the video `src` with its noise or grain removed. See `nlmeans` and `apply`."""
    return apply(nlmeans(strength, patch, research), src, dst, via, **k)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, extra = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, None)
    ap = argparse.ArgumentParser(prog="python -m ocompute.video", description="Remove noise or grain from a video file.",
                                 epilog="Options after -- go to ffmpeg for the output video, as in: -- -c:v libx264 -crf 20")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--strength", type=float, default=6.0, help="higher removes more; 3 is light, 10 is heavy (default 6)")
    ap.add_argument("--patch", type=int, default=7, help="width of the squares compared (default 7)")
    ap.add_argument("--research", type=int, default=15, help="width of the area searched (default 15)")
    ap.add_argument("--via", default="auto", help="where to compute, as in f.on(...) (default auto)")
    ap.add_argument("--frames", type=int, help="stop after this many")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    try:
        print(denoise(a.input, a.output, a.via, strength=a.strength, patch=a.patch, research=a.research, frames=a.frames, overwrite=a.overwrite, encode=extra))
    except (VideoError, ValueError, RuntimeError, IRError) as e:
        print(f"ocompute.video: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
