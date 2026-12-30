"""The bridge to Selection Calculus.

Outward, `emit` writes a real-valued IR graph as a `.sel` program, so sel2metal
can compile it: a second compiler, written separately from this one. Inward,
`run` takes a `.sel` program and a `via`, and gives back a Witness. `compare`
runs one program on several targets, and `build_rtl` hands it to sel2rtl.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from .backends.base import Artifact, Backend, BackendError, RawResult, Telemetry, host_telemetry
from .codegen import Unsupported
from .ir import ELEMENTWISE, SEMIRINGS, UNARY_REAL, Graph, IRError, f64, unroll
from .witness import Evidence, Record, Witness

TARGETS = ("cpu", "metal-df64", "metal-f32", "cuda-f64", "cuda-df64", "cuda-f32", "webgpu-f32")
_FOLD = {"add": "+", "mul": "*", "min": "_", "max": "^"}


def find_sel2metal() -> str | None:
    """$SEL2METAL, then PATH, then a checkout beside this one or the working directory."""
    if os.environ.get("SEL2METAL"):
        return os.environ["SEL2METAL"]
    if found := shutil.which("sel2metal"):
        return found
    here = pathlib.Path(__file__).resolve()
    for root in (*here.parents[2:4], pathlib.Path.cwd(), pathlib.Path.cwd().parent):
        for build in ("build", "build-cuda", "build-portable"):
            p = root / "sel2metal" / build / "sel2metal"
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return None


# ---------------------------------------------------------------- IR -> .sel


def emit(g: Graph) -> tuple[str, dict[str, np.ndarray], list[str]]:
    """A `.sel` program for `g`, its constant data, and the names of its outputs."""
    for d in g.dtypes:
        if d.kind not in ("float", "bool"):
            raise Unsupported(f"sel computes on reals; the graph uses {d}")
    try:
        g = unroll(g)
    except IRError as e:
        raise Unsupported(f"sel: {e}") from None
    names: dict[str, str] = {}
    data: dict[str, np.ndarray] = {}
    lines = ["-- written by ocompute from graph " + g.hash[:16]]

    def at(n, idx) -> str:
        if n.op == "const" and n.size == 1:
            return f"({float(n.data.reshape(-1)[0])!r})"
        return names[n.hash] + (f"[{', '.join(map(str, idx))}]" if idx else "")

    for k, n in enumerate(g.nodes):
        if n.op == "input":
            names[n.hash] = f"a{n.attr('index')}"
            continue
        if n.op == "const":
            if n.size > 1 or not np.isfinite(n.data).all():
                names[n.hash] = f"c{k}"
                data[f"c{k}"] = n.data.astype(np.float64)
            continue
        names[n.hash] = name = f"n{k}"
        ix = [f"i{j}" for j in range(n.ndim)]
        a, op = n.args, n.op
        if op in ELEMENTWISE:
            e = _scalar(op, n, [at(x, ix) for x in a])
        elif op == "broadcast":
            e = at(a[0], [0 if s == 1 else i for i, s in zip(ix[n.ndim - a[0].ndim:], a[0].shape)])
        elif op == "transpose":
            src = [""] * n.ndim
            for i, p in zip(ix, n.attr("perm")):
                src[p] = i
            e = at(a[0], src)
        elif op == "roll":
            ax, m = n.attr("axis"), n.shape[n.attr("axis")]
            e = at(a[0], [f"mod({i} + {m - n.attr('shift')}, {m})" if j == ax else i for j, i in enumerate(ix)])
        elif op == "slice":
            e = at(a[0], [f"{i} * {st} + {s}" for i, s, st in zip(ix, n.attr("starts"), n.attr("steps"))])
        elif op == "reshape" and n.ndim and a[0].ndim:
            lines.append(f"{name} = reshape({at(a[0], [])}, [{', '.join(map(str, n.shape))}])")
            continue
        elif op == "reshape":  # to or from a single number
            e = at(a[0], [0] * a[0].ndim)
        elif op == "reduce":
            axes, it = n.attr("axes"), iter(ix)
            full = [f"r{j}" if j in axes else next(it) for j in range(a[0].ndim)]
            if n.attr("reducer") not in _FOLD:
                raise Unsupported(f"sel has no {n.attr('reducer')} reduction")
            bound = ", ".join(f"r{j}: 0..{a[0].shape[j] - 1}" for j in axes)
            e = _fold(n.attr("reducer"), bound, at(a[0], full))
        elif op == "contract":
            plus, times = SEMIRINGS[n.attr("semiring")]
            if plus not in _FOLD:
                raise Unsupported(f"sel has no {n.attr('semiring')} product")
            x, y = at(a[0], [ix[0], "k"]), at(a[1], ["k", ix[1]])
            e = _fold(plus, f"k: 0..{a[0].shape[1] - 1}", f"({_scalar(times, n, [x, y])})")
        else:
            raise Unsupported(f"no .sel form for {op}")
        head = name + (f"[{', '.join(f'{i}: 0..{s - 1}' for i, s in zip(ix, n.shape))}]" if ix else "")
        lines.append(f"{head} = {e}")
    outs = []
    for j, o in enumerate(g.outputs):
        lines.append(f"out{j} = {at(o, [])} * 1")
        outs.append(f"out{j}")
    return "\n".join(lines) + "\n", data, outs


def _fold(op, bound, x) -> str:
    e = f"{_FOLD[op]}[{bound}] {x}"
    if op not in ("min", "max"):
        return e
    # sel's own min and max may pass over a NaN; a sum never does.
    return f"select((+[{bound}] (1 - ({x} <= {x}))) > 0.5, (+[{bound}] {x}), ({e}))"


def _scalar(op, n, a) -> str:
    if op in ("add", "sub", "mul", "div"):
        return f"{a[0]} {dict(add='+', sub='-', mul='*', div='/')[op]} {a[1]}"
    if op in ("min", "max"):
        return f"select(({a[0]} <= {a[1]}) + ({a[1]} < {a[0]}) > 0.5, {op}({a[0]}, {a[1]}), {a[0]} + {a[1]})"
    if op in UNARY_REAL or op == "abs":
        return f"{op}({a[0]})"
    if op == "neg":
        return f"0 - {a[0]}"
    if op == "select":
        return f"select({a[0]} > 0.5, {a[1]}, {a[2]})"
    if op == "cast":
        if n.dtype.kind == "bool" and n.args[0].dtype.kind != "bool":
            return f"1 - (abs({a[0]}) <= 0)"
        return a[0]
    if op == "lt":
        return f"({a[0]} < {a[1]})"
    if op == "eq":
        return f"({a[0]} <= {a[1]}) * ({a[1]} <= {a[0]})"
    return {"and": lambda: f"{a[0]} * {a[1]}", "or": lambda: f"max({a[0]}, {a[1]})",
            "xor": lambda: f"abs({a[0]} - {a[1]})", "not": lambda: f"1 - {a[0]}"}[op]()


# ---------------------------------------------------------------- running sel2metal


def _data(arrays: dict) -> dict:
    return {k: np.asarray(v, np.float64) for k, v in arrays.items()}


def _sel2metal(source: str, data: dict, backend: str, targets=(), timeout: float = 600.0):
    exe = find_sel2metal()
    if not exe:
        raise BackendError("sel2metal is not installed; build it, or set SEL2METAL")
    with tempfile.TemporaryDirectory(prefix="ocompute-sel-") as d:
        p = pathlib.Path(d)
        (p / "p.sel").write_text(source)
        cmd = [exe, "run", "p.sel", *targets, "--backend", backend, "--out", "o.npz"]
        if data:
            np.savez(p / "d.npz", **_data(data))
            cmd += ["--data", "d.npz"]
        t0 = time.perf_counter()
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise BackendError(f"sel2metal did not finish in {timeout:g} s", retryable=True) from None
        dt = time.perf_counter() - t0
        said = (r.stderr + r.stdout).strip()
        if r.returncode or not (p / "o.npz").exists():
            err = Unsupported if "refused" in said else BackendError
            raise err(f"sel2metal {backend}: {said[:1500] or f'exit {r.returncode}'}")
        with np.load(p / "o.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}, r.stdout, dt


class SelBackend(Backend):
    """Real-valued IR through sel2metal, on one of its backends."""

    auto = False
    latency_s, ops_per_s, bytes_per_s = 0.1, 1e10, 1e9

    def __init__(self, backend: str):
        super().__init__()
        self.backend = backend
        self.name = backend if backend != "cpu" else "sel2metal-cpu"
        self.label = f"sel2metal-{backend}"
        self.native = backend.rpartition("-")[2] if backend != "cpu" else "f64"
        self.capabilities = frozenset({backend.partition("-")[0]} | ({"fp64"} if self.native == "f64" else set()))
        self._seen: Telemetry | None = None

    def probe(self) -> Telemetry:
        if self._seen is None:
            exe = find_sel2metal()
            if not exe:
                self._seen = Telemetry(False, "sel2metal is not installed; build it, or set SEL2METAL")
            else:
                info = subprocess.run([exe, "info"], capture_output=True, text=True, timeout=30).stdout
                kind = self.backend.partition("-")[0]
                line = next((x for x in info.splitlines() if x.lower().startswith(f"{kind} gpu available")), "yes")
                ok = kind == "cpu" or (kind != "webgpu" and re.search(r":\s*yes", line) is not None)
                self._seen = Telemetry(ok, "" if ok else f"this sel2metal build cannot run {self.backend}", f"sel2metal {self.backend}")
        s = self._seen
        return Telemetry(s.available, s.reason, s.device, **host_telemetry())

    def refuses(self, g: Graph):
        if self.native == "f32" and f64 in g.dtypes:
            return f"{self.name} computes in f32"
        try:
            emit(g)
        except Unsupported as e:
            return str(e)
        return None

    def compile(self, g: Graph, tier: int = 1) -> Artifact:
        t0 = time.perf_counter()
        src, data, outs = emit(g)
        return Artifact(self.name, g.hash, tier, self.label, (g, data, outs), src, time.perf_counter() - t0)

    def execute(self, art: Artifact, inputs) -> RawResult:
        g, data, outs = art.payload
        got, said, dt = _sel2metal(art.source, {**data, **{f"a{i}": x for i, x in enumerate(inputs)}}, self.backend, outs)
        m = re.search(r"backend: \"?([^,}\"]+)", said)
        res = [np.asarray(got[k]).reshape(o.shape).astype(o.dtype.storage) for k, o in zip(outs, g.outputs)]
        notes = ["f64 was computed as df64 (about 48 bits of mantissa)"] if self.native == "df64" and f64 in g.dtypes else []
        return RawResult(res, dt, m[1].strip() if m else self.backend, self.native, {}, notes)


# ---------------------------------------------------------------- .sel -> Witness

_GOOD = {"evaluated", "stationary", "optimal", "converged", "certified", "kkt", "a root"}


def _witness_fields(said: str) -> dict[str, dict]:
    """The `witness: {...}` lines sel2metal prints, by the name above each."""
    out, name = {}, "?"
    for line in said.splitlines():
        if m := re.match(r"(\w+)\s*(?:\(|=)", line):
            name = m[1]
        if m := re.match(r"\s+witness: \{(.*)\}\s*$", line):
            parts = re.findall(r'([^:,{}]+): ("[^"]*"|\([^)]*\)|[^,]+)', m[1])
            out[name] = {k.strip(): v.strip().strip('"') for k, v in parts}
            name = "?"
    return out


def run(source: str, data: dict | None = None, target: str | None = None, via: str = "auto") -> Witness:
    """Run a `.sel` program. The value is a dict of its answers by name."""
    names = {"auto": "metal-df64", "metal": "metal-df64", "cuda": "cuda-f64", "browser": "webgpu-f32"}
    via = via.removeprefix("via ").strip()
    want = names.get(via, "cpu" if via == "sel2metal-cpu" else via)
    if want not in TARGETS:
        raise IRError(f"via {via}: not a sel target; have {', '.join(TARGETS)}")
    notes = []
    try:
        got, said, dt = _sel2metal(source, data or {}, want, [target] if target else [])
    except BackendError as e:
        if via != "auto":
            raise
        notes.append(f"{want} failed, ran on cpu: {str(e)[:200]}")
        want = "cpu"
        got, said, dt = _sel2metal(source, data or {}, want, [target] if target else [])
    fields = _witness_fields(said)
    dev = next((f["backend"] for f in fields.values() if "backend" in f), want)
    rec = Record.new(stage="sel:" + _digest(source), target=want, label=f"sel2metal-{want}", device=dev,
                     precision="f64" if want == "cpu" else want.rpartition("-")[2], wall_s=dt, kernel_s=dt, notes=tuple(notes))
    ev = []
    for name, f in fields.items():
        status = f.get("status", "")
        if status == "evaluated":
            continue
        ok = status.split(";")[0].strip().lower() in _GOOD
        ev.append(Evidence("solver", "CONVERGED" if ok else "NOT-CONVERGED", {"name": name, **f}, ()))
    return Witness(got, (rec,), tuple(ev))


def _digest(s: str) -> str:
    import hashlib

    return hashlib.sha256(s.encode()).hexdigest()


def compare(source: str, data: dict | None = None, targets=("cpu", "metal-df64", "metal-f32"), tol: dict | None = None) -> dict:
    """One program, every target, one line each: same / different / refused / not run.

    The first target is the reference. Values are compared, so a program with
    several minima can differ here without either target being wrong.
    """
    tol = {"cpu": 1e-10, "f64": 1e-9, "df64": 1e-7, "f32": 2e-3, **(tol or {})}
    report: dict[str, dict] = {}
    ref = None
    for t in targets:
        if t != "cpu" and not (tel := SelBackend(t).probe()).available:
            report[t] = {"result": "not run", "why": tel.reason}
            continue
        try:
            got = run(source, data, via=t).value
        except Unsupported as e:
            report[t] = {"result": "refused", "why": str(e)}
            continue
        except BackendError as e:
            report[t] = {"result": "not run", "why": str(e)}
            continue
        if ref is None:
            ref, report[t] = got, {"result": "reference"}
            continue
        limit, worst, where = tol[t.rpartition("-")[2]], 0.0, ""
        for k in ref:
            if k not in got or got[k].shape != ref[k].shape:
                worst, where = float("inf"), k
                break
            a, b = got[k], ref[k]
            both = np.isfinite(a) & np.isfinite(b)
            gap = np.where(both, np.abs(np.where(both, a, 0) - np.where(both, b, 0)) / np.maximum(1, np.abs(np.where(both, b, 0))),
                           np.where((a == b) | (np.isnan(a) & np.isnan(b)), 0, np.inf))
            if gap.size and gap.max() > worst:
                worst, where = float(gap.max()), k
        report[t] = {"result": "same" if worst <= limit else "different", "max_err": worst, "tol": limit, **({"at": where} if where else {})}
    return report


def build_rtl(program, sidecar=None, data=None, out="out", prove: bool = True, python: str = sys.executable) -> Witness:
    """Tier 2 for a `.sel` recurrence: checked fixed-point Verilog from sel2rtl.

    The value is the build report; the evidence is what its checks said.
    """
    if python == sys.executable and importlib.util.find_spec("sel2rtl") is None:
        raise BackendError("sel2rtl is not installed (pip install sel2rtl)")
    program = pathlib.Path(program).resolve()
    out = pathlib.Path(out).resolve()
    cmd = [python, "-m", "sel2rtl", "build", str(program), *(["--sidecar", str(pathlib.Path(sidecar).resolve())] if sidecar else []), "--out", str(out)]
    cmd += (["--data", str(pathlib.Path(data).resolve())] if data else []) + (["--prove"] if prove else [])
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode:
        raise BackendError(f"sel2rtl: {(r.stderr or r.stdout).strip()[-1500:]}")
    dt = time.perf_counter() - t0
    report = json.loads(max(out.glob("*_report.json"), key=lambda p: p.stat().st_mtime).read_text())
    rec = Record.new(stage="sel:" + _digest(program.read_text()), target="fpga", label="sel2rtl-tier2", device="Icarus Verilog (simulated)",
                     precision="fixed", wall_s=dt, kernel_s=dt)
    ev = [Evidence("rtl", "CHECKED", {"said": r.stdout.strip()}, (rec.id,))]
    return Witness(report, (rec,), tuple(ev))
