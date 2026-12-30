import pathlib
import shutil

import numpy as np
import pytest
from fuzz import agree, random_graph

import ocompute as oc
from ocompute import bitblast as bb
from ocompute.backends.base import BackendError
from ocompute.backends.fpga import RTL, FpgaBackend, SimTransport, device_lock
from ocompute.codegen import Unsupported
from ocompute.interp import evaluate

pytestmark = pytest.mark.skipif(not shutil.which("iverilog"), reason="Icarus Verilog is not installed")
needs_yosys = pytest.mark.skipif(not shutil.which("yosys"), reason="yosys is not installed")
BOARD = pathlib.Path(__file__).parents[1] / "boards" / "icesugar-pro"
SMALL = [oc.u1, oc.gf(2), oc.gf(7), oc.fixed(2, 4), oc.i32]


def small(fn, n=8, d=None):
    return oc.trace(fn, [(d or oc.gf(7), (n,))] * 2)[0]


@pytest.mark.parametrize("tier", [1, 2])
@pytest.mark.parametrize("d", SMALL, ids=str)
def test_matches_the_oracle(d, tier):
    b, ran = FpgaBackend("sim"), 0
    for s in range(8):
        g, x = random_graph(s, d, 6)
        try:
            art = b.compile(g, tier)
        except Unsupported:
            continue  # over capacity
        agree(b.execute(art, x).outputs, evaluate(g, x))
        ran += 1
    b.close()
    assert ran >= 2


@needs_yosys
@pytest.mark.parametrize("fn", [lambda a, b: a * b + a, lambda a, b: a - b], ids=["mul-add", "sub"])
def test_the_overlay_program_is_proved(fn):
    b = FpgaBackend("sim")
    assert b.prove(b.compile(small(fn))) == "proved"


@needs_yosys
def test_a_flipped_configuration_bit_is_disproved_and_seen():
    b = FpgaBackend("sim")
    g = small(lambda a, b: a * b + a)
    art = b.compile(g)
    kind, meta, prog, words, circuit = art.payload
    x = [np.arange(8, dtype=np.uint32) % 7, np.arange(8, dtype=np.uint32)[::-1] % 7]
    want = evaluate(g, x)[0]
    np.testing.assert_array_equal(b.execute(art, x).outputs[0], want)
    f = prog.frames[-1]
    prog.frames[-1] = (type(f)(*[v ^ 1 if i == 0 else v for i, v in enumerate(f)]) if hasattr(f, "_fields") else tuple(v ^ 1 if i == 0 else v for i, v in enumerate(f)))
    with pytest.raises(BackendError, match="NOT the graph"):
        b.prove(art)


def test_the_board_design_over_its_serial_pins():
    b = FpgaBackend("sim")
    b.link = SimTransport([RTL / "overlay.v", BOARD / "uart.v", BOARD / "top.v", BOARD / "uart_sim.v"])
    assert b.link.exchange(b"\x05", 6)[:4] == b"OCv1"
    g = small(lambda a, c: a * c + a, 100, oc.gf(251))
    x = [np.random.default_rng(i).integers(0, 251, 100).astype(np.uint32) for i in range(2)]
    r = b.execute(b.compile(g), x)
    np.testing.assert_array_equal(r.outputs[0], evaluate(g, x)[0])
    b.close()


def test_one_holder_per_device():
    with device_lock("tty"):
        with pytest.raises(BackendError, match="locked") as e, device_lock("tty", timeout=0.1):
            pass
        assert e.value.retryable
    with device_lock("tty", timeout=0.1):
        pass


def test_floats_and_big_graphs_are_refused():
    b = FpgaBackend("sim")
    assert "fixed-point" in b.refuses(small(lambda a, c: a + c, 4, oc.f32))
    with pytest.raises(Unsupported):
        b.compile(oc.trace(lambda a, c: a @ c, [(oc.u32, (32, 32))] * 2)[0])
    assert bb.MAX_GATES
