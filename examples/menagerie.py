"""Heterogeneous Menagerie Benchmark: four mathematical regimes across every ocompute backend.

    python3 examples/menagerie.py [menagerie.md] [--quick]

One hardware-neutral `@oc.omnijit` kernel per regime — integer spin-glass physics,
bit-parallel boolean logic, dense floating-point PDE stencils, and exact finite-field
algebra — dispatched across CPU C-JIT (with 64-bit SWAR), Apple Metal GPU, simulated
FPGA LUT4 overlay (`iverilog`/`vvp` + `yosys` SAT equivalence), 4-way data-parallel
sharding (`shard(cpu, k=4)`), and a deliberately faulty `Broken` target audited by
the `Witness` monad.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

import ocompute as oc
from ocompute import swar
from ocompute.backends.base import BackendError
from ocompute.backends.cpu import CpuBackend
from ocompute.codegen import Unsupported
from ocompute.ir import DType, analyze_shards
from ocompute.router import RoutingError
from ocompute.runtime import Runtime

TARGETS: tuple[tuple[str, str], ...] = (
    ("cpu", "(cpu, strict=true)"),
    ("metal", "(metal, strict=true)"),
    ("fpga", "(fpga, strict=true)"),
    ("shard(cpu, k=4)", "shard(cpu, k=4, strict=true)"),
    ("broken", "(broken, strict=true)"),
)


class Broken(CpuBackend):
    """A CPU backend with a single-element hardware fault planted in its output."""

    name = "broken"
    label = "broken-cpu-fault"
    auto = False

    def __init__(self):
        super().__init__()
        self.device += " [planted fault]"

    def execute(self, art, inputs):
        r = super().execute(art, inputs)
        out = np.array(r.outputs[0], copy=True)
        flat = out.reshape(-1)
        mid = flat.size // 2
        if out.dtype == np.uint8:
            flat[mid] ^= np.uint8(1)
        elif out.dtype.kind == "f":
            flat[mid] = flat[mid] + out.dtype.type(0.5)
        elif out.dtype == np.uint32:
            flat[mid] = np.uint32((int(flat[mid]) + 1) % 2147483647)
        else:
            flat[mid] = out.dtype.type(-int(flat[mid]) if int(flat[mid]) != 0 else 1)
        r.outputs[0] = out
        return r


# ==============================================================================
# 1. 2D Ising Spin-Glass Checkerboard Annealer (i32 + u1)
# ==============================================================================
#
# $$
# H(s) = -\sum_{\langle i,j \rangle} J_{ij}\, s_i s_j - \sum_i h_i\, s_i,
# \qquad
# \Delta H_i(s) = 2\, s_i \Bigl(\sum_{j \in \mathcal{N}(i)} J_{ij}\, s_j + h_i\Bigr)
# $$
#
# ```sel
# H(s) = -(+[x: 0..N-1, y: 0..N-1]
#           (Jv[x, y] * s[x, y] * s[mod(x + 1, N), y]
#          + Jh[x, y] * s[x, y] * s[x, mod(y + 1, N)]
#          + h[x, y]  * s[x, y]))
# ground = @[s: {-1, 1}^[N, N]] H(s)
# ```

ISING_TEX = r"""$$
H(s) = -\sum_{\langle i,j \rangle} J_{ij}\, s_i s_j - \sum_i h_i\, s_i,
\qquad
\Delta H_i(s) = 2\, s_i \Bigl(\sum_{j \in \mathcal{N}(i)} J_{ij}\, s_j + h_i\Bigr)
$$"""

ISING_SEL = """```sel
H(s) = -(+[x: 0..N-1, y: 0..N-1]
          (Jv[x, y] * s[x, y] * s[mod(x + 1, N), y]
         + Jh[x, y] * s[x, y] * s[x, mod(y + 1, N)]
         + h[x, y]  * s[x, y]))
ground = @[s: {-1, 1}^[N, N]] H(s)
```"""


def make_ising_workload(rt: Runtime, quick: bool = False):
    R = 8 if quick else 32
    N = 32 if quick else 64
    T = 16 if quick else 40
    rng = np.random.default_rng(42)
    pm = np.array([-1, 1], dtype=np.int32)
    jv_np = rng.choice(pm, (1, N, N))
    jh_np = rng.choice(pm, (1, N, N))
    h_np = rng.choice(np.array([-1, 0, 1], dtype=np.int32), (1, N, N))
    cb_np = ((np.arange(N)[:, None] + np.arange(N)[None, :]) % 2 == 0).reshape(1, N, N)
    spins0 = rng.choice(pm, (R, N, N))
    seeds0 = rng.integers(1, 1 << 30, (R, N, N), dtype=np.int32)

    @oc.omnijit(rt=rt)
    def ising_anneal(spins, seeds):
        jv, jh, h = oc.const(jv_np), oc.const(jh_np), oc.const(h_np)
        jv_up, jh_left = oc.roll(jv, 1, axis=1), oc.roll(jh, 1, axis=2)
        even = oc.const(cb_np, oc.u1)

        def half_sweep(s, r_state, temp, mask):
            field = (
                jv * oc.roll(s, -1, axis=1)
                + jv_up * oc.roll(s, 1, axis=1)
                + jh * oc.roll(s, -1, axis=2)
                + jh_left * oc.roll(s, 1, axis=2)
                + h
            )
            d_energy = 2 * s * field
            nxt = r_state ^ (r_state << 13)
            nxt = nxt ^ (nxt >> 17)
            nxt = nxt ^ (nxt << 5)
            noise = nxt & 15
            flip = mask & ((d_energy <= 0) | (d_energy * (T - temp) < noise * temp))
            return oc.where(flip, -s, s), nxt

        def sweep(t, s, r_state):
            temp = T - 1 - t
            s, r_state = half_sweep(s, r_state, temp, even)
            s, r_state = half_sweep(s, r_state, temp, ~even)
            return s, r_state

        s_final, _ = oc.iterate(sweep, (spins, seeds), T)
        return s_final

    def hamiltonian(s: np.ndarray) -> np.ndarray:
        return -(jv_np * s * np.roll(s, -1, axis=1) + jh_np * s * np.roll(s, -1, axis=2) + h_np * s).sum(axis=(1, 2))

    def note(val: np.ndarray) -> str:
        e0, ef = hamiltonian(spins0), hamiltonian(val)
        return f"R={R} replicas of {N}x{N}, T={T} sweeps: mean H {e0.mean():+.1f} -> {ef.mean():+.1f} (min H = {int(ef.min())})"

    return Workload(
        key="ising",
        title=f"1. 2D Ising Spin-Glass Checkerboard Annealer (`i32`, {R}x{N}x{N}, {T} sweeps)",
        tex=ISING_TEX,
        sel=ISING_SEL,
        fn=ising_anneal,
        args=(spins0, seeds0),
        domain_note=note,
    )


# ==============================================================================
# 2. Bit-Parallel u1/u64 Rule-110 Boolean LUT Circuit
# ==============================================================================
#
# $$
# c_i^{(t+1)} = \bigl(c_i^{(t)} \lor c_{i+1}^{(t)}\bigr) \land \neg\bigl(c_{i-1}^{(t)} \land c_i^{(t)} \land c_{i+1}^{(t)}\bigr)
# = c_i^{(t)} \oplus c_{i+1}^{(t)} \oplus c_i^{(t)} c_{i+1}^{(t)} \oplus c_{i-1}^{(t)} c_i^{(t)} c_{i+1}^{(t)} \in \mathbb{F}_2
# $$
#
# ```sel
# rule110(c)[b: 0..B-1, i: 0..W-1] =
#   max(c[b, i], c[b, mod(i + 1, W)]) * (1 - c[b, mod(i - 1, W)] * c[b, i] * c[b, mod(i + 1, W)])
# ```

RULE110_TEX = r"""$$
c_i^{(t+1)} = \bigl(c_i^{(t)} \lor c_{i+1}^{(t)}\bigr) \land \neg\bigl(c_{i-1}^{(t)} \land c_i^{(t)} \land c_{i+1}^{(t)}\bigr)
= c_i^{(t)} \oplus c_{i+1}^{(t)} \oplus c_i^{(t)} c_{i+1}^{(t)} \oplus c_{i-1}^{(t)} c_i^{(t)} c_i^{(t+1-1+1)} \in \mathbb{F}_2
$$""".replace("c_i^{(t+1-1+1)}", "c_{i+1}^{(t)}")

RULE110_SEL = """```sel
rule110(c)[b: 0..B-1, i: 0..W-1] =
  max(c[b, i], c[b, mod(i + 1, W)]) * (1 - c[b, mod(i - 1, W)] * c[b, i] * c[b, mod(i + 1, W)])
```"""


def make_rule110_workload(rt: Runtime, quick: bool = False):
    B = 256 if quick else 1024
    W = 64
    STEPS = 4 if quick else 6
    rng = np.random.default_rng(110)
    cells0 = rng.integers(0, 2, (B, W)) > 0

    @oc.omnijit(rt=rt)
    def rule110_lut(cells):
        s = cells
        for _ in range(STEPS):
            left = oc.roll(s, 1, axis=1)
            right = oc.roll(s, -1, axis=1)
            s = (s | right) & ~(left & s & right)
        return s

    g = rule110_lut.graph(cells0)

    def note(val: np.ndarray) -> str:
        extra = f"swar.packable={swar.packable(g)}, live={int(val.sum())}/{val.size}"
        fpga = rt.router.backends.get("fpga")
        if fpga and fpga.probe().available:
            art, _ = rt.jit.compile(g, fpga)
            prog, circuit = art.payload[2], art.payload[4]
            proof = fpga.prove(art, timeout=20.0)
            extra += f", overlay={len(circuit.luts)} LUT4s / {len(prog.frames)} frames, yosys SAT={proof}"
        return extra

    return Workload(
        key="rule110",
        title=f"2. Bit-Parallel `u1`/`u64` Rule-110 Boolean LUT Circuit ({B}x{W}, {STEPS} steps)",
        tex=RULE110_TEX,
        sel=RULE110_SEL,
        fn=rule110_lut,
        args=(cells0,),
        domain_note=note,
    )


# ==============================================================================
# 3. 2D Gray-Scott Reaction-Diffusion PDE Stencil (f32)
# ==============================================================================
#
# $$
# \frac{\partial u}{\partial t} = D_u \nabla^2 u - u v^2 + F(1 - u),
# \qquad
# \frac{\partial v}{\partial t} = D_v \nabla^2 v + u v^2 - (F + k)v
# $$
#
# ```sel
# lap(z)[b, x, y] = z[b, mod(x + 1, N), y] + z[b, mod(x - 1, N), y]
#                 + z[b, x, mod(y + 1, N)] + z[b, x, mod(y - 1, N)] - 4 * z[b, x, y]
# u_next[b, x, y] = u[b, x, y] + dt * (Du * lap(u)[b, x, y] - u[b, x, y] * v[b, x, y]^2 + F * (1 - u[b, x, y]))
# v_next[b, x, y] = v[b, x, y] + dt * (Dv * lap(v)[b, x, y] + u[b, x, y] * v[b, x, y]^2 - (F + k) * v[b, x, y])
# ```

PDE_TEX = r"""$$
\frac{\partial u}{\partial t} = D_u \nabla^2 u - u v^2 + F(1 - u),
\qquad
\frac{\partial v}{\partial t} = D_v \nabla^2 v + u v^2 - (F + k)v
$$"""

PDE_SEL = """```sel
lap(z)[b, x, y] = z[b, mod(x + 1, N), y] + z[b, mod(x - 1, N), y]
                + z[b, x, mod(y + 1, N)] + z[b, x, mod(y - 1, N)] - 4 * z[b, x, y]
u_next[b, x, y] = u[b, x, y] + dt * (Du * lap(u)[b, x, y] - u[b, x, y] * v[b, x, y]^2 + F * (1 - u[b, x, y]))
v_next[b, x, y] = v[b, x, y] + dt * (Dv * lap(v)[b, x, y] + u[b, x, y] * v[b, x, y]^2 - (F + k) * v[b, x, y])
```"""


def make_pde_workload(rt: Runtime, quick: bool = False):
    B = 4 if quick else 16
    N = 128 if quick else 256
    STEPS = 16 if quick else 32
    rng = np.random.default_rng(7)
    u0 = np.ones((B, N, N), dtype=np.float32)
    v0 = np.zeros((B, N, N), dtype=np.float32)
    lo, hi = N // 2 - N // 16, N // 2 + N // 16
    u0[:, lo:hi, lo:hi] = np.float32(0.50)
    v0[:, lo:hi, lo:hi] = np.float32(0.25)
    u0 += rng.uniform(-0.02, 0.02, u0.shape).astype(np.float32)

    @oc.omnijit(rt=rt)
    def reaction_diffusion(u, v):
        du, dv = np.float32(0.16), np.float32(0.08)
        feed, kill, dt = np.float32(0.035), np.float32(0.060), np.float32(1.0)
        four, one = np.float32(4.0), np.float32(1.0)

        def step(t, u_cur, v_cur):
            lu = (oc.roll(u_cur, 1, 1) + oc.roll(u_cur, -1, 1) + oc.roll(u_cur, 1, 2) + oc.roll(u_cur, -1, 2)) - four * u_cur
            lv = (oc.roll(v_cur, 1, 1) + oc.roll(v_cur, -1, 1) + oc.roll(v_cur, 1, 2) + oc.roll(v_cur, -1, 2)) - four * v_cur
            uvv = u_cur * v_cur * v_cur
            u_nxt = u_cur + dt * (du * lu - uvv + feed * (one - u_cur))
            v_nxt = v_cur + dt * (dv * lv + uvv - (feed + kill) * v_cur)
            return u_nxt, v_nxt

        u_final, _ = oc.iterate(step, (u, v), STEPS)
        return u_final

    def note(val: np.ndarray) -> str:
        return f"B={B} fields of {N}x{N} f32, {STEPS} steps: u in [{float(val.min()):.4f}, {float(val.max()):.4f}], mean={float(val.mean()):.4f}"

    return Workload(
        key="pde",
        title=f"3. 2D Gray-Scott Reaction-Diffusion PDE Stencil (`f32`, {B}x{N}x{N}, {STEPS} steps)",
        tex=PDE_TEX,
        sel=PDE_SEL,
        fn=reaction_diffusion,
        args=(u0, v0),
        domain_note=note,
    )


# ==============================================================================
# 4. Exact Finite-Field GF(2^31 - 1) Polynomial Matrix Contraction
# ==============================================================================
#
# $$
# C_{i,j} = \sum_{k=0}^{M-1} A_{i,k}\, B_{k,j} \pmod{p},
# \qquad
# y_j = \sum_{i=0}^{M-1} \bigl(C_{i,j}^2 + A_{i,j}\bigr) \pmod{p},
# \qquad p = 2^{31} - 1
# $$
#
# ```sel
# C[i: 0..M-1, j: 0..M-1] = +[k: 0..M-1] (A[i, k] * B[k, j])
# y[j: 0..M-1]            = +[i: 0..M-1] (C[i, j]^2 + A[i, j])
# ```

GF_TEX = r"""$$
C_{i,j} = \sum_{k=0}^{M-1} A_{i,k}\, B_{k,j} \pmod{p},
\qquad
y_j = \sum_{i=0}^{M-1} \bigl(C_{i,j}^2 + A_{i,j}\bigr) \pmod{p},
\qquad p = 2^{31} - 1
$$"""

GF_SEL = """```sel
C[i: 0..M-1, j: 0..M-1] = +[k: 0..M-1] (A[i, k] * B[k, j])
y[j: 0..M-1]            = +[i: 0..M-1] (C[i, j]^2 + A[i, j])
```"""


def make_gf_workload(rt: Runtime, quick: bool = False):
    PRIME = 2147483647
    F_MERS: DType = oc.gf(PRIME)
    M = 128 if quick else 512
    rng = np.random.default_rng(2026)
    a0 = oc.array(rng.integers(0, PRIME, (M, M)), F_MERS)
    b0 = oc.array(rng.integers(0, PRIME, (M, M)), F_MERS)

    @oc.omnijit(rt=rt)
    def gf_poly_contract(a, b):
        c = a @ b
        return (c * c + a).sum(0)

    g = gf_poly_contract.graph(a0, b0)

    def note(val: np.ndarray) -> str:
        deg = g.degree or 0
        bound = (deg / PRIME) ** 2
        return f"GF({PRIME}), {M}x{M} contraction + quadratic fold: degree={deg}, false-agree <= {bound:.2e}, checksum={int(val[:4].astype(np.uint64).sum())}"

    return Workload(
        key="gf",
        title=f"4. Exact Finite-Field `GF(2^31-1)` Polynomial Matrix Contraction ({M}x{M})",
        tex=GF_TEX,
        sel=GF_SEL,
        fn=gf_poly_contract,
        args=(a0, b0),
        domain_note=note,
    )


# ==============================================================================
# Benchmark Harness & Markdown Report
# ==============================================================================


@dataclass
class Workload:
    key: str
    title: str
    tex: str
    sel: str
    fn: Callable
    args: tuple
    domain_note: Callable[[np.ndarray], str]


@dataclass
class CellResult:
    target: str
    status: str  # AGREE | DISAGREE | REFUSED | N/A
    warm_ms: float | None
    compile_ms: float | None
    label: str
    detail: str


def _short_reason(msg: str) -> str:
    s = msg.splitlines()[-1].strip()
    if "fixed-point" in s:
        return "no f32 (fixed-point/int only)"
    if "60000 gates" in s or "configuration frames" in s or "live values" in s or "registers" in s:
        return "exceeds 2048-LUT4 overlay"
    return s[:48]


def measure_cell(rt: Runtime, wl: Workload, target_label: str, policy: str, repeats: int = 3) -> tuple[CellResult, np.ndarray | None]:
    base_name = "cpu" if target_label.startswith("shard(") else target_label
    backend = rt.router.backends.get(base_name)
    if backend is None or not backend.probe().available:
        reason = backend.probe().reason if backend else "not registered"
        return CellResult(target_label, "N/A", None, None, "-", _short_reason(reason)), None

    runner = wl.fn.on(policy)
    try:
        # Cold run: triggers compilation (serialized, no verify yet so `broken` is not quarantined before timing).
        w_cold = runner(*wl.args)
    except (RoutingError, BackendError, Unsupported, oc.IRError) as err:
        return CellResult(target_label, "REFUSED", None, None, "-", _short_reason(str(err))), None

    compile_ms = sum(r.compile_s for r in w_cold.provenance) * 1e3
    samples: list[float] = []
    w_last = w_cold
    for _ in range(repeats):
        t0 = time.perf_counter()
        w_last = runner(*wl.args)
        wall_ms = (time.perf_counter() - t0) * 1e3
        samples.append(max(r.kernel_s for r in w_last.provenance) * 1e3)

    verified = w_last.verify()
    labels = "+".join(dict.fromkeys(r.label for r in verified.provenance))
    ev = verified.evidence[-1].detail if verified.evidence else {}
    if verified.trust == "DISAGREE":
        detail = f"wrong={ev.get('wrong', '?')}, quarantined"
    elif len(verified.provenance) > 1:
        detail = f"{len(verified.provenance)} shards, wall {wall_ms:.2f} ms"
    elif "luts" in dict(verified.provenance[0].counters):
        cnt = dict(verified.provenance[0].counters)
        detail = f"{cnt['luts']} LUTs, {cnt['cycles']} cyc"
    elif "points" in ev:
        detail = f"{ev['points']} random pts"
    else:
        detail = "oracle ok"
    return CellResult(target_label, verified.trust, statistics.median(samples), compile_ms, labels, detail), verified.value


def run_menagerie(quick: bool = False) -> tuple[list[tuple[Workload, dict[str, CellResult], str]], str]:
    rt = Runtime()
    rt.register(Broken())
    repeats = 1 if quick else 3
    try:
        workloads = [
            make_ising_workload(rt, quick=quick),
            make_rule110_workload(rt, quick=quick),
            make_pde_workload(rt, quick=quick),
            make_gf_workload(rt, quick=quick),
        ]
        results: list[tuple[Workload, dict[str, CellResult], str]] = []
        for wl in workloads:
            g = wl.fn.graph(*wl.args)
            spec = analyze_shards(g)
            assert spec is not None, f"{wl.key} must expose an independent shardable axis"
            row: dict[str, CellResult] = {}
            trusted_val: np.ndarray | None = None
            for label, policy in TARGETS:
                cell, val = measure_cell(rt, wl, label, policy, repeats=repeats)
                row[label] = cell
                if cell.status == "AGREE" and trusted_val is None:
                    trusted_val = val
            assert trusted_val is not None, f"no backend produced a verified answer for {wl.key}"
            results.append((wl, row, wl.domain_note(trusted_val)))

        report = format_markdown(rt, results, quick=quick)
        return results, report
    finally:
        rt.close()


def _fmt_cell(c: CellResult) -> str:
    if c.warm_ms is None:
        return f"{c.status} ({c.detail})"
    ms = f"{c.warm_ms:.3f} ms" if c.warm_ms < 1.0 else f"{c.warm_ms:.2f} ms"
    return f"{ms} `{c.status}`"


def format_markdown(rt: Runtime, results: list[tuple[Workload, dict[str, CellResult], str]], quick: bool = False) -> str:
    cpu_dev = rt.router.backends["cpu"].probe().device
    metal_b = rt.router.backends["metal"].probe()
    fpga_b = rt.router.backends["fpga"].probe()

    lines = [
        "# ocompute Heterogeneous Menagerie Benchmark",
        "",
        f"- **CPU:** `{cpu_dev}`",
        f"- **Metal GPU:** `{metal_b.device if metal_b.available else metal_b.reason}`",
        f"- **FPGA Simulator:** `{fpga_b.device if fpga_b.available else fpga_b.reason}`",
        f"- **Mode:** `{'quick' if quick else 'flagship'}` (serialized execution; warm median latency, verified against independent `numpy` oracle)",
        "",
    ]

    for wl, row, note in results:
        lines += [
            f"## {wl.title}",
            "",
            wl.tex,
            "",
            wl.sel,
            "",
            f"- **Invariant & domain check:** {note}",
        ]
        for name, _ in TARGETS:
            c = row[name]
            timing = f"warm `{c.warm_ms:.3f} ms` (compile `{c.compile_ms:.1f} ms`)" if c.warm_ms is not None else "not executed"
            lines.append(f"  - `{name}` (`{c.label}`): **{c.status}** — {timing} [{c.detail}]")
        lines.append("")

    headers = ["Workload", *[t for t, _ in TARGETS]]
    lines += [
        "## Summary Latency & Verification Table (Warm Median)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for wl, row, _ in results:
        short_title = wl.title.split(" (", 1)[0]
        cells = [short_title, *[_fmt_cell(row[t]) for t, _ in TARGETS]]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the ocompute Heterogeneous Menagerie Benchmark.")
    ap.add_argument("out", nargs="?", default="", help="Optional path to write the Markdown report.")
    ap.add_argument("--quick", action="store_true", help="Run smaller problem sizes for fast CI / smoke verification.")
    ns = ap.parse_args(argv)

    _, report = run_menagerie(quick=ns.quick)
    print(report)
    if ns.out:
        with open(ns.out, "w", encoding="utf-8") as f:
            f.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
