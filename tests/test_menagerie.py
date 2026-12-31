"""Tests for the Heterogeneous Menagerie Benchmark, shard(target, k=N), and Metal loop execution."""
from __future__ import annotations

import importlib.util
import pathlib
import re
import shutil

import numpy as np
import pytest

import ocompute as oc
from ocompute import swar
from ocompute.backends.base import BackendError
from ocompute.ir import analyze_shards
from ocompute.router import parse_via
from ocompute.runtime import Runtime

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_menagerie():
    spec = importlib.util.spec_from_file_location("menagerie_example", ROOT / "examples" / "menagerie.py")
    assert spec is not None and spec.loader is not None
    import sys
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_shard_k_repeat_policy_syntax():
    p = parse_via("shard(cpu, k=4, strict=true)")
    assert p.shard and p.strict
    assert p.targets == ("cpu", "cpu", "cpu", "cpu")
    assert p.options == ()

    p2 = parse_via("shard(metal, k=3, axis=0, weights=even)")
    assert p2.shard and p2.targets == ("metal", "metal", "metal")
    assert p2.opt("axis") == 0 and p2.opt("weights") == "even"

    for bad in (
        "shard(cpu, k=1)",
        "shard(cpu, k=0)",
        "shard(cpu, k=-2)",
        "shard(cpu, k=true)",
        "shard(cpu, k=four)",
        "shard(cpu, metal, k=2)",
    ):
        with pytest.raises(oc.IRError):
            parse_via(bad)


def test_tex_formulas_precede_every_sel_and_omnijit_kernel():
    src = (ROOT / "examples" / "menagerie.py").read_text(encoding="utf-8")
    tex_blocks = list(re.finditer(r"\$\$[\s\S]+?\$\$", src))
    sel_blocks = list(re.finditer(r"```sel[\s\S]+?```", src))
    kernels = list(re.finditer(r"^\s*@oc\.omnijit", src, re.M))
    assert len(kernels) == 4
    assert len(tex_blocks) >= 4 and len(sel_blocks) >= 4

    # Every @oc.omnijit kernel has a TeX $$...$$ block followed by a ```sel...``` block above it.
    prev_end = 0
    for k_match in kernels:
        window = src[prev_end:k_match.start()]
        t_m = re.search(r"\$\$[\s\S]+?\$\$", window)
        s_m = re.search(r"```sel[\s\S]+?```", window)
        assert t_m is not None and s_m is not None, f"missing TeX or sel block before kernel at {k_match.start()}"
        assert t_m.start() < s_m.start(), "TeX $$...$$ formula must appear directly above ```sel``` block"
        prev_end = k_match.end()


def test_ising_spin_glass_annealer_lowers_energy_and_shards_replicas():
    mod = _load_menagerie()
    rt = Runtime()
    rt.register(mod.Broken())
    try:
        wl = mod.make_ising_workload(rt, quick=True)
        spins0, seeds0 = wl.args
        g = wl.fn.graph(*wl.args)
        spec = analyze_shards(g)
        assert spec is not None and spec.extent == spins0.shape[0]

        w_cpu = wl.fn.on("(cpu, strict=true)")(*wl.args).verify()
        w_sh = wl.fn.on("shard(cpu, k=4, strict=true)")(*wl.args).verify()
        assert w_cpu.trust == "AGREE" and w_sh.trust == "AGREE"
        assert len(w_sh.provenance) == 4
        np.testing.assert_array_equal(w_cpu.value, w_sh.value)
        assert set(np.unique(w_cpu.value)).issubset({-1, 1})

        if rt.router.backends["metal"].probe().available:
            w_m = wl.fn.on("(metal, strict=true)")(*wl.args).verify()
            assert w_m.trust == "AGREE"
            np.testing.assert_array_equal(w_m.value, w_cpu.value)

        note = wl.domain_note(w_cpu.value)
        m = re.search(r"mean H ([+-]?\d+\.\d+) -> ([+-]?\d+\.\d+)", note)
        assert m is not None
        assert float(m.group(2)) < float(m.group(1)) - 200.0

        w_bad = wl.fn.on("(broken, strict=true)")(*wl.args).verify()
        assert w_bad.trust == "DISAGREE"
        with pytest.raises(BackendError, match="quarantined"):
            wl.fn.on("(broken, strict=true)")(*wl.args)
    finally:
        rt.close()


def test_rule110_swar64_and_fpga_overlay_agree():
    mod = _load_menagerie()
    rt = Runtime()
    rt.register(mod.Broken())
    try:
        wl = mod.make_rule110_workload(rt, quick=True)
        g = wl.fn.graph(*wl.args)
        assert swar.packable(g) is True

        w_cpu = wl.fn.on("(cpu, strict=true)")(*wl.args).verify()
        assert w_cpu.trust == "AGREE"
        assert "swar64" in w_cpu.provenance[0].label

        w_sh = wl.fn.on("shard(cpu, k=4, strict=true)")(*wl.args).verify()
        assert w_sh.trust == "AGREE" and len(w_sh.provenance) == 4
        assert all("swar64" in r.label for r in w_sh.provenance)
        np.testing.assert_array_equal(w_sh.value, w_cpu.value)

        if rt.router.backends["metal"].probe().available:
            w_m = wl.fn.on("(metal, strict=true)")(*wl.args).verify()
            assert w_m.trust == "AGREE" and "swar64" in w_m.provenance[0].label
            np.testing.assert_array_equal(w_m.value, w_cpu.value)

        if shutil.which("iverilog") and rt.router.backends["fpga"].probe().available:
            w_f = wl.fn.on("(fpga, strict=true)")(*wl.args).verify()
            assert w_f.trust == "AGREE"
            np.testing.assert_array_equal(w_f.value, w_cpu.value)
            if shutil.which("yosys"):
                fpga = rt.router.backends["fpga"]
                art, _ = rt.jit.compile(g, fpga)
                assert fpga.prove(art, timeout=20.0) == "proved"

        w_bad = wl.fn.on("(broken, strict=true)")(*wl.args).verify()
        assert w_bad.trust == "DISAGREE"
    finally:
        rt.close()


def test_reaction_diffusion_and_gf_contraction_across_menagerie():
    mod = _load_menagerie()
    rt = Runtime()
    rt.register(mod.Broken())
    try:
        # 3. Gray-Scott PDE (f32)
        pde = mod.make_pde_workload(rt, quick=True)
        w_pde_cpu = pde.fn.on("(cpu, strict=true)")(*pde.args).verify()
        w_pde_sh = pde.fn.on("shard(cpu, k=4, strict=true)")(*pde.args).verify()
        assert w_pde_cpu.trust == "AGREE" and w_pde_sh.trust == "AGREE"
        np.testing.assert_allclose(w_pde_sh.value, w_pde_cpu.value, rtol=1e-5, atol=1e-6)
        if rt.router.backends["metal"].probe().available:
            w_pde_m = pde.fn.on("(metal, strict=true)")(*pde.args).verify()
            assert w_pde_m.trust == "AGREE"
        assert pde.fn.on("(broken, strict=true)")(*pde.args).verify().trust == "DISAGREE"

        # 4. Exact GF(2^31 - 1) polynomial matrix contraction
        gf_wl = mod.make_gf_workload(rt, quick=True)
        w_gf_cpu = gf_wl.fn.on("(cpu, strict=true)")(*gf_wl.args).verify()
        w_gf_sh = gf_wl.fn.on("shard(cpu, k=4, strict=true)")(*gf_wl.args).verify()
        assert w_gf_cpu.trust == "AGREE" and w_gf_sh.trust == "AGREE"
        np.testing.assert_array_equal(w_gf_sh.value, w_gf_cpu.value)
        ev = w_gf_cpu.evidence[-1].detail
        assert ev["degree"] == 4 and ev["points"] == 2 and ev["false_agree_bound"] < 1e-15
        if rt.router.backends["metal"].probe().available:
            w_gf_m = gf_wl.fn.on("(metal, strict=true)")(*gf_wl.args).verify()
            assert w_gf_m.trust == "AGREE"
            np.testing.assert_array_equal(w_gf_m.value, w_gf_cpu.value)
        assert gf_wl.fn.on("(broken, strict=true)")(*gf_wl.args).verify().trust == "DISAGREE"
    finally:
        rt.close()


def test_metal_200_turn_loop_separates_compile_from_fast_kernel_exec():
    rt = Runtime()
    try:
        if not rt.router.backends["metal"].probe().available:
            pytest.skip("Metal is not available")

        @oc.omnijit(rt=rt)
        def life200(cells):
            def turn(t, s):
                n = sum(oc.cast(oc.roll(oc.roll(s, i, 0), j, 1), oc.i32) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
                return (n == 3) | ((n == 2) & s)

            return oc.iterate(turn, cells, 200)

        cells = np.random.default_rng(7).random((192, 192)) < 0.3
        w_cold = life200.on("(metal, strict=true)")(cells)
        w_warm = life200.on("(metal, strict=true)")(cells).verify()
        assert w_warm.trust == "AGREE"
        # Pipeline state compilation happens inside compile(), so even first execute() is fast (< 25 ms, typically ~1.5 ms).
        assert w_cold.provenance[0].compile_s > 0.0
        assert w_cold.provenance[0].kernel_s < 0.025
        assert w_warm.provenance[0].kernel_s < 0.015
    finally:
        rt.close()


def test_menagerie_end_to_end_markdown_report(tmp_path):
    mod = _load_menagerie()
    out_md = tmp_path / "menagerie.md"
    rc = mod.main([str(out_md), "--quick"])
    assert rc == 0
    report = out_md.read_text(encoding="utf-8")
    assert "## Summary Latency & Verification Table (Warm Median)" in report
    rt = Runtime()
    try:
        has_metal = rt.router.backends["metal"].probe().available
        has_fpga = bool(shutil.which("iverilog")) and rt.router.backends["fpga"].probe().available
    finally:
        rt.close()
    expected_agree = 8 + (4 if has_metal else 0) + (1 if has_fpga else 0)
    assert report.count("`AGREE`") >= expected_agree
    assert report.count("`DISAGREE`") == 4
    assert "$$" in report and "```sel" in report
