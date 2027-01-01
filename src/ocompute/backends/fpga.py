"""FPGA overlay: Tier 1 loads LUT4 frames into a pre-flashed fabric; Tier 2 is
a dedicated Verilog module for one hot graph.

Two transports carry the same bytes: `sim` runs the overlay's own Verilog in
Icarus, and `serial:<port>` talks to a board that holds it. A simulated run
always says so in its device name.
"""
from __future__ import annotations

import contextlib
import fcntl
import glob
import os
import pathlib
import select
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np

from .. import bitblast as bb
from ..codegen import Unsupported
from ..ir import DType, Graph
from .base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry

RTL = pathlib.Path(__file__).resolve().parent.parent / "rtl"
LANES = 64
MAX_PROOF_LUTS = 1500


@contextlib.contextmanager
def device_lock(device: str, timeout: float = 30.0):
    """One holder per physical device, across processes. The kernel drops the
    lock if the holder dies, so it cannot go stale."""
    root = pathlib.Path(os.environ.get("OCOMPUTE_STATE", pathlib.Path.home() / ".cache" / "ocompute")) / "locks"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(root / (device.replace("/", "_") + ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        end = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > end:
                    raise BackendError(f"{device} is locked by another process", retryable=True) from None
                time.sleep(0.02)
        yield
    finally:
        os.close(fd)


class SimTransport:
    """The overlay in Icarus Verilog, kept running like a flashed board."""

    clock_hz = 0

    def __init__(self, sources=(RTL / "overlay.v", RTL / "overlay_sim.v")):
        self.sources = [str(p) for p in sources]
        self.name, self.dir, self.proc = "sim", tempfile.TemporaryDirectory(prefix="ocompute-rtl-"), None

    def missing(self):
        gone = [t for t in ("iverilog", "vvp") if not shutil.which(t)]
        return f"{', '.join(gone)} not installed" if gone else None

    def open(self):
        if self.proc and self.proc.poll() is None:
            return
        out = os.path.join(self.dir.name, "overlay.vvp")
        if not os.path.exists(out):
            subprocess.run(["iverilog", "-g2005", "-o", out, *self.sources], check=True)
        self.proc = subprocess.Popen(["vvp", "-n", out], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def exchange(self, data: bytes, expect: int, timeout: float = 120.0) -> bytes:
        self.open()
        self.proc.stdin.write(struct.pack("<II", len(data), expect) + data)
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            self.close()
            raise BackendError("fpga simulation did not answer", retryable=True)
        got = bytes.fromhex(self.proc.stdout.readline().decode().strip())
        if len(got) != expect:
            self.close()
            raise BackendError(f"fpga simulation returned {len(got)} of {expect} bytes", retryable=True)
        return got

    def close(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None


class SerialTransport:
    """A board running rtl/overlay.v behind boards/icesugar-pro's UART, 115200 8N1."""

    clock_hz = 25_000_000

    def __init__(self, port: str = ""):
        self.port = port or next(iter(sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))), "")
        self.name, self.fd = self.port or "serial", None

    def missing(self):
        return None if self.port and os.path.exists(self.port) else "no serial FPGA board found"

    def open(self):
        if self.fd is not None:
            return
        import termios

        fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY)
        a = termios.tcgetattr(fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B115200
        a[6][termios.VMIN], a[6][termios.VTIME] = 0, 20
        termios.tcsetattr(fd, termios.TCSANOW, a)
        time.sleep(0.2)  # configuring the FPGA can leave a stray byte
        termios.tcflush(fd, termios.TCIFLUSH)
        self.fd = fd
        got = self.exchange(b"\x05", 6)
        if got[:4] != b"OCv1" or got[4] != LANES or 1 << got[5] != bb.DEPTH:
            self.close()
            raise BackendError(f"{self.port} does not hold this overlay; flash boards/icesugar-pro first")

    def exchange(self, data: bytes, expect: int) -> bytes:
        self.open()
        view = memoryview(data)
        while view:
            view = view[os.write(self.fd, view):]
        got = b""
        while len(got) < expect:
            part = os.read(self.fd, expect - len(got))
            if not part:
                self.close()
                raise BackendError(f"{self.port} stopped answering after {len(got)} of {expect} bytes", retryable=True)
            got += part
        return got

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


# ---------------------------------------------------------------- bits on lanes


def to_bits(a: np.ndarray, k: int) -> np.ndarray:
    """[items, elements] -> [items, elements * k] of 0/1, low bit first."""
    v = a.astype(np.int64, copy=False).view(np.uint64) if a.dtype.kind == "i" else a.astype(np.uint64)
    return ((v[..., None] >> np.arange(k, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8).reshape(len(a), -1)


def from_bits(b: np.ndarray, k: int, d: DType) -> np.ndarray:
    w = b.reshape(len(b), -1, k).astype(np.uint64)
    v = (w << np.arange(k, dtype=np.uint64)).sum(-1, dtype=np.uint64)
    if d.kind in ("int", "fixed"):
        v = (v << np.uint64(64 - k)).view(np.int64) >> (64 - k)
    return v.astype(d.storage)


class FpgaBackend(Backend):
    capabilities = frozenset({"fpga", "exact"})
    latency_s, ops_per_s, bytes_per_s = 2e-3, 1e9, 1e4

    def __init__(self, transport: str = "sim"):
        super().__init__()
        self.sim = transport == "sim"
        self.link = SimTransport() if self.sim else SerialTransport(transport.partition(":")[2])
        self.name = "fpga" if self.sim else "fpga-board"
        self.auto = not self.sim  # a simulator must never win automatic placement
        self.device = "oc_overlay in Icarus Verilog (simulated)" if self.sim else f"oc_overlay on {self.link.name}"
        self.loaded: str | None = None

    def probe(self) -> Telemetry:
        gone = self.link.missing()
        return Telemetry(not gone, gone or "", self.device, **host_telemetry())

    def refuses(self, g: Graph):
        bad = sorted(d.name for d in g.dtypes if d.kind == "float")
        return f"the overlay has no {', '.join(bad)}; use a fixed-point carrier" if bad else None

    # -- compile

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        t0 = time.perf_counter()
        item = bb.per_item(g)
        circuit, wi, wo = bb.blast(item or g)
        batch = g.inputs[0][1][0] if item else 1
        meta = (g, batch, wi, wo)
        if tier == 1:
            prog = bb.schedule(circuit)
            return Artifact(self.name, g.hash, 1, "fpga-overlay-tier1", ("overlay", meta, prog, prog.words(), circuit),
                            compile_s=time.perf_counter() - t0)
        if not self.sim:
            raise Unsupported("fpga: Tier 2 needs place and route for the board, which is not automated")
        src = bb.gates_verilog(circuit, "oc_hot")
        d = tempfile.TemporaryDirectory(prefix="ocompute-hot-")
        path = pathlib.Path(d.name)
        (path / "hot.v").write_text(src)
        (path / "tb.v").write_text(_HOT_TB.format(ni=len(circuit.net.inputs), no=len(circuit.outs)))
        r = subprocess.run(["iverilog", "-g2005", "-o", str(path / "hot.vvp"), str(path / "hot.v"), str(path / "tb.v")],
                           capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise BackendError(f"fpga: Icarus refused the Tier 2 module: {r.stderr[:1000]}")
        return Artifact(self.name, g.hash, 2, "fpga-rtl-tier2", ("rtl", meta, d), src, time.perf_counter() - t0)

    # -- execute

    def execute(self, art: Artifact, inputs) -> RawResult:
        kind, (g, batch, wi, wo), *rest = art.payload
        cols = [to_bits(a.reshape(batch, -1), k) for a, k in zip(inputs, wi)]
        bits = np.concatenate(cols, axis=1) if cols else np.zeros((1, 0), np.uint8)
        t0 = time.perf_counter()
        out, counters = (self._overlay if kind == "overlay" else self._rtl)(art, bits, *rest)
        dt = time.perf_counter() - t0
        res, at = [], 0
        for o, k in zip(g.outputs, wo):
            n = o.size // batch * k
            res.append(from_bits(out[:, at:at + n], k, o.dtype).reshape(o.shape))
            at += n
        device = self.device if kind == "overlay" else "dedicated Tier 2 module in Icarus Verilog (simulated)"
        return RawResult(res, dt, device, "exact", counters)

    def _overlay(self, art, bits, prog: bb.Overlay, words: bytes, circuit):
        batch = len(bits)
        out = np.zeros((batch, len(prog.outs)), np.uint8)
        cycles = 0
        with self.lock, device_lock(f"fpga-{self.link.name}" + (f"-{os.getpid()}" if self.sim else "")):
            self.link.open()
            if self.loaded != art.ir_hash:
                self.loaded = None
                self.link.exchange(b"\x01" + struct.pack("<H", len(prog.frames)) + words, 0)
            for at in range(0, batch, LANES):
                part = bits[at:at + LANES]
                lanes = np.zeros((LANES, bits.shape[1]), np.uint8)
                lanes[: len(part)] = part
                data = b""
                if bits.shape[1]:
                    data = b"\x02" + struct.pack("<HH", 0, bits.shape[1]) + np.packbits(lanes.T, axis=1, bitorder="little").tobytes()
                read = b"\x04" + struct.pack("<HH", prog.out_base, prog.out_count) if prog.out_count else b""
                head = self.link.exchange(data + b"\x03", 5)
                if head[0] != 0x52:
                    self.link.close()
                    raise BackendError("fpga: lost step with the overlay's protocol", retryable=True)
                cycles += struct.unpack("<I", head[1:])[0]
                back = self.link.exchange(read, prog.out_count * LANES // 8) if read else b""
                regs = np.unpackbits(np.frombuffer(back, np.uint8).reshape(-1, LANES // 8), axis=1, bitorder="little")
                for j, (kind, v, inv) in enumerate(prog.outs):
                    col = np.full(LANES, v, np.uint8) if kind == "const" else (lanes[:, v] if kind == "in" else regs[v]) ^ inv
                    out[at:at + len(part), j] = col[: len(part)]
            self.loaded = art.ir_hash
        c = {"cycles": cycles, "luts": len(circuit.luts), "frames": len(prog.frames), "config_bytes": len(words)}
        if self.link.clock_hz:
            c["fabric_s"] = cycles / self.link.clock_hz
        return out, c

    def _rtl(self, art, bits, d):
        path = pathlib.Path(d.name)
        with self.lock:
            (path / "in.txt").write_text("\n".join("".join(map(str, row[::-1])) for row in bits.tolist()) + "\n")
            r = subprocess.run(["vvp", "-n", "hot.vvp"], cwd=path, capture_output=True, text=True, timeout=300)
        rows = r.stdout.split()
        if len(rows) != len(bits) or any(set(x) - {"0", "1"} for x in rows):
            raise BackendError("fpga: the Tier 2 module gave no clean answer")
        out = np.array([[int(ch) for ch in x[::-1]] for x in rows], np.uint8)
        return out, {"cycles": len(bits)}

    # -- evidence

    def prove(self, art: Artifact, timeout: float = 60.0) -> str:
        """Prove that scheduling lost nothing: the overlay program equals the gates
        it was made from, for every input. Whether those gates are the graph, and
        whether `overlay.v` runs the program as written, is tested, not proved.
        Returns "proved", or why it was not attempted or decided."""
        if art.payload[0] != "overlay":
            return "not a Tier 1 artifact"
        prog, circuit = art.payload[2], art.payload[4]
        if not shutil.which("yosys"):
            return "not checked: yosys is not installed"
        if len(circuit.luts) > MAX_PROOF_LUTS:
            return f"not checked: more than {MAX_PROOF_LUTS} LUTs"
        if not circuit.net.inputs:
            return "not checked: the graph has no inputs"
        with tempfile.TemporaryDirectory(prefix="ocompute-prove-") as d:
            path = pathlib.Path(d) / "eq.v"
            path.write_text(bb.gates_verilog(circuit, "gold", False) + bb.overlay_verilog(prog, "gate"))
            script = (f"read_verilog {path}; proc; flatten; opt; miter -equiv -make_outputs gold gate m; "
                      "hierarchy -top m; flatten m; opt; sat -verify -prove trigger 0 -set-def-inputs m")
            try:
                r = subprocess.run(["yosys", "-q", "-p", script], capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return f"not decided in {timeout:g} s"
        if r.returncode:
            raise BackendError(f"fpga: the overlay program is NOT the gates it was made from: {(r.stderr or r.stdout)[-500:]}")
        return "proved"

    def close(self):
        self.link.close()


_HOT_TB = """module tb;
  reg clk = 0; reg [{ni}-1:0] i; wire [{no}-1:0] o;
  integer f, r;
  oc_hot dut(.clk(clk), .i(i), .o(o));
  initial begin
    f = $fopen("in.txt", "r");
    r = $fscanf(f, "%b\\n", i);
    while (r == 1) begin
      #1 clk = 1; #1 clk = 0;
      $display("%b", o);
      r = $fscanf(f, "%b\\n", i);
    end
    $finish(0);
  end
endmodule
"""
