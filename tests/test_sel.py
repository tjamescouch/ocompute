import importlib.util
import json
import shutil

import numpy as np
import pytest
from fuzz import agree, random_graph

import ocompute as oc
from ocompute import sel
from ocompute.backends.base import BackendError
from ocompute.codegen import Unsupported
from ocompute.interp import evaluate
from ocompute.runtime import Runtime

needs = pytest.mark.skipif(not sel.find_sel2metal(), reason="sel2metal is not installed (set SEL2METAL)")


# From sel2rtl, examples/first/lowpass.sel (MIT).
LOWPASS = """T = 200
a = 0.125

lowpass(x) = y
  where y[t: 0..T] = y[t-1] + a * (x[t-1] - y[t-1])
        y[0] = 0
"""


def test_emit_is_plain_sel():
    g, _ = oc.trace(lambda a, b: (a @ b).sum(), [(oc.f64, (2, 3)), (oc.f64, (3, 2))])
    src, data, outs = sel.emit(g)
    assert "+[k: 0..2]" in src and outs == ["out0"] and not data
    with pytest.raises(Unsupported, match="reals"):
        sel.emit(oc.trace(lambda a: a + 1, [(oc.i32, (2,))])[0])


@needs
def test_nan_follows_the_same_rules():
    b = sel.SelBackend("cpu")
    x, y = np.array([np.nan, 1, np.inf, 2, -np.inf]), np.array([1, np.nan, np.inf, 5, 3])
    rules = lambda x, y: (x <= y, x == y, x != y, oc.binary("min", x, y), oc.binary("max", x, y), x.min(), y.max(), x[2:].min(), oc.cast(x, oc.u1))  # noqa: E731
    g, _ = oc.trace(rules, [(oc.f64, x.shape)] * 2)
    for got, want in zip(b.execute(b.compile(g), [x, y]).outputs, evaluate(g, [x, y])):
        np.testing.assert_array_equal(got, want)


@needs
@pytest.mark.parametrize("backend,seeds", [("cpu", range(40)), ("metal-df64", range(100, 108))])
def test_matches_the_oracle(backend, seeds):
    b, ran = sel.SelBackend(backend), 0
    if not b.probe().available:
        pytest.skip(b.probe().reason)
    for s in seeds:
        g, x = random_graph(s, oc.f64)
        if b.refuses(g):
            continue
        agree(b.execute(b.compile(g), x).outputs, evaluate(g, x))
        ran += 1
    assert ran >= len(seeds) // 2


@needs
@pytest.mark.parametrize("via", ["cpu", "metal-df64"])
def test_a_changed_scalar_gives_a_new_answer(via):
    """sel2metal folds data into the graph it lowers, so nothing here may cache
    its output by source and shape."""
    if not sel.SelBackend(via).probe().available:
        pytest.skip("not on this machine")
    src = "x = argmin[y] (y - 2*c)^2 + c\n"
    for c in (3.0, 5.0, 3.0):
        assert sel.run(src, {"c": np.array(c)}, via=via).value["x"] == pytest.approx(2 * c, abs=1e-6)
    b = sel.SelBackend(via)
    rt = Runtime([b])
    f = oc.omnijit(lambda x, s: x * s, rt=rt).on(b.name)
    for s in (2.0, 7.0, 2.0):
        w = f(np.ones(3), s)
        np.testing.assert_allclose(w.value, s)
    assert w.provenance[0].cached
    rt.close()


@needs
def test_a_solve_carries_its_evidence():
    w = sel.run("x = argmin[y] (y-3)^2 + 1\n", via="cpu")
    assert w.value["x"] == pytest.approx(3, abs=1e-6)
    (e,) = w.evidence
    assert e.status == "CONVERGED" and "solver" in e.detail and w.trust == "UNVERIFIED"
    with pytest.raises(oc.IRError, match="not a sel target"):
        sel.run("x = 1\n", via="toaster")


@needs
def test_compare_says_same_and_not_run():
    r = sel.compare("z = +[i: 0..9] sqrt(i+1)\n", targets=("cpu", "metal-df64", "webgpu-f32"))
    assert r["cpu"]["result"] == "reference" and r["webgpu-f32"]["result"] == "not run"
    assert r["metal-df64"]["result"] in ("same", "not run")


@needs
def test_compare_can_say_different(monkeypatch):
    real = sel._sel2metal

    def bent(src, data, backend, *a, **k):
        got, said, dt = real(src, data, "cpu", *a, **k)
        return ({k: v * 1.01 for k, v in got.items()} if backend != "cpu" else got), said, dt

    monkeypatch.setattr(sel, "_sel2metal", bent)
    monkeypatch.setattr(sel.SelBackend, "probe", lambda self: oc.backends.base.Telemetry(True))
    assert sel.compare("z = 2 + 1\n", targets=("cpu", "metal-df64"))["metal-df64"]["result"] == "different"


def test_a_missing_compiler_is_said_plainly(monkeypatch):
    monkeypatch.setattr(sel, "find_sel2metal", lambda: None)
    assert "SEL2METAL" in sel.SelBackend("cpu").probe().reason
    with pytest.raises(BackendError, match="not installed"):
        sel.run("x = 1\n", via="cpu")


@pytest.mark.skipif(importlib.util.find_spec("sel2rtl") is None or not shutil.which("iverilog"), reason="sel2rtl or Icarus is not installed")
def test_a_recurrence_becomes_checked_rtl(tmp_path):
    (tmp_path / "lp.sel").write_text(LOWPASS)
    (tmp_path / "lp.json").write_text(json.dumps({
        "name": "lp", "function": "lowpass", "streams": ["x"], "data": "lp_data.json", "format": {"width": 16, "fraction": 12},
        "float_check": {"call": "lowpass(x)", "register": "y", "max_error": 0.002}, "formal": {"bounds": {"x": [-1.0, 1.0]}}}))
    (tmp_path / "lp_data.json").write_text(json.dumps({"x": np.sin(np.arange(200) / 5).tolist()}))
    w = sel.build_rtl(tmp_path / "lp.sel", out=tmp_path / "out", prove=False)
    assert w.trust == "AGREE" and list((tmp_path / "out").glob("*.v"))
