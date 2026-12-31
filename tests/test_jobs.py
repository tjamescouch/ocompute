import base64
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from ocompute import jobs as J
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.ir import f32, gf, iterate, trace
from ocompute.jobs import Caps, JobError, Jobs, parse
from ocompute.runtime import Runtime

SRC = pathlib.Path(__file__).parents[1] / "src"
A = {"dtype": "gf(101)", "shape": [6, 6], "random": 1}
X = {"dtype": "f32", "shape": [4, 8], "random": 2}
KEY = "k" * 32


@pytest.fixture
def box():
    rt = Runtime([CpuBackend(), OracleBackend()])
    j = Jobs(rt)
    yield j
    j.close()
    rt.close()


class Gate(CpuBackend):
    """A CPU that waits to be let go."""

    def __init__(self):
        super().__init__(oracle=True)
        self.go, self.runs = threading.Event(), 0

    def execute(self, art, inputs):
        self.runs += 1
        assert self.go.wait(20)
        return super().execute(art, inputs)


@pytest.fixture
def gated():
    g = Gate()
    rt = Runtime([g, OracleBackend()])
    j = Jobs(rt, max_queued=2, max_history=4)
    yield j, g
    g.go.set()
    j.close()
    rt.close()


def answer(j, **spec):
    i = j.submit(spec)
    s = j.wait(i, 60)
    assert s["state"] == "done", s
    return j.result(i)


# ---------------------------------------------------------------- programs


def test_a_program_gives_numpys_answer(box):
    r = answer(box, program="(a @ b + a).sum(0)", inputs={"a": {"dtype": "i64", "data": [[1, 2], [3, 4]]}, "b": {"dtype": "i64", "data": [[5, 6], [7, 8]]}}, verify=True)
    a, b = np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])
    assert r["outputs"][0]["data"] == (a @ b + a).sum(0).tolist() and r["trust"] == "AGREE"
    assert r["ran_on"][0]["machine"] == "cpu" and r["ran_on"][0]["pieces"] >= 1


@pytest.mark.parametrize("src, want", [
    ("x.sum(axis=1)", lambda x: x.sum(1)), ("x[1:3, 2]", lambda x: x[1:3, 2]), ("x[..., -1]", lambda x: x[..., -1]), ("x.T", lambda x: x.T),
    ("where(x > 0.5, x, 0)", lambda x: np.where(x > 0.5, x, 0)), ("x.max(0) - x.min(0)", lambda x: x.max(0) - x.min(0)),
    ("argmax(x, 1)", lambda x: x.argmax(1)), ("cast(x * 10, 'i32')", lambda x: (x * 10).astype(np.int32)),
    ("y = x * x; z = y + 1; z.reshape(8, 4)", lambda x: (x * x + 1).reshape(8, 4)), ("concat([x, -x], 0)", lambda x: np.concatenate([x, -x])),
    ("iterate(lambda t, s: s * 0.5 + x, x, 3)", lambda x: ((x * .5 + x) * .5 + x) * .5 + x), ("sqrt(abs(x))", lambda x: np.sqrt(x)),
    ("x ** 3 + 2 * 3 - 1", lambda x: x * (x * x) + 5), ("roll(x, 1)", lambda x: np.roll(x, 1, -1)), ("x[iota(2)]", lambda x: x[:2]),
    ("contract(x, x.T, 'min_plus')", lambda x: (x[:, None, :] + x[None]).min(-1)), ("~(x < 0.5) & (x != 0.75)", lambda x: ~(x < .5) & (x != .75)),
    ("maximum(x, 0.5).prod()", lambda x: np.maximum(x, .5).prod()),
])
def test_what_the_language_can_say(box, src, want):
    r = answer(box, program=src, inputs={"x": X})
    x = parse({"program": "x", "inputs": {"x": X}}).inputs[0].make()
    np.testing.assert_allclose(np.array(r["outputs"][0]["data"]), want(x), rtol=1e-5)


def test_several_outputs_and_two_loop_states(box):
    r = answer(box, program="p = x + 1; (p, p.sum())", inputs={"x": {"dtype": "i32", "shape": [3], "iota": True}})
    assert [o["data"] for o in r["outputs"]] == [[1, 2, 3], 6]
    r = answer(box, program="iterate(lambda t, a, b: (b, a + b), (x, x), 10)", inputs={"x": {"dtype": "i32", "data": 1}})
    assert [o["data"] for o in r["outputs"]] == [89, 144]


HOSTILE = [
    "__import__('os').system('id')", "eval('1')", "exec('1')", "open('/etc/passwd')", "a.__class__", "a.__class__.__mro__[1].__subclasses__()", "a.data.tobytes()",
    "a.sum.__globals__", "a.dtype", "a.args", "().__class__", "(lambda: a)()", "lambda t: a", "[i for i in a]", "{a: 1}", "{a}", "f'{a}'", "f'{a.__class__}'", "'x' * 10**9", "b'x'", "'x'",
    "1j * a", "a if a else a", "a and a", "not a", "a < a < a", "a is a", "a in a", "(b := a)", "await a", "yield a", "a.sum(*[0])", "a.sum(**{'axis': 0})", "sum(a, foo=1)",
    "import os", "import os; a", "del a", "a.b = 1; a", "a[0] = 1; a", "a += 1; a", "x = y = a; x", "x: int = a; x", "def f(): pass", "class C: pass", "for i in a: a", "while 1: a",
    "sum = a; sum", "iterate = a; a", "getattr(a, 'sum')", "vars(a)", "globals()", "print(a)", "sum", "nothing", "1 + 1", "'a'", "...", "()", "", "   ", "a +", "a\x00", "a b", "(" * 300 + "a" + ")" * 300,
    "2 ** 99999999999", "9**9**9**9", "1 << 10**10", "a ** 10**9", "a ** -1", "a ** a", "a ** 2.5", "a << 99", "a << a", "1 // 0", "1 / 0 * a", "1e999 * a", "10**100 * a", "9" * 3000 + " * a",
    "a * (2, 3)", "(1, 2) * 10**9", "[a] * 10**9", "a + 'x'", "a[None]", "a['x']", "a[1.5]", "a[::-1]", "a[a]", "a[99]", "a[0:10**30:0]", "a[(0, 1)][(0,)]", "(a, a)[0]",
    "iota(10**12)", "iota(-1)", "iota(0)", "iota(a)", "iota(1.5)", "iota(True)", "+a", "a.reshape(-1, -1)", "a.reshape(0)", "a.reshape(10**30)", "a.reshape('x')", "a.reshape(a)", "a.sum(99)", "a.sum('x')", "a.sum(a)",
    "a.transpose(5)", "a.T.T.T.foo", "a.sum()()", "a.sum()(a)", "sum(1)", "where(a, 1, 2)", "where(1, 2, 3)", "cast(a, 'f999')", "cast(a, 'gf(4)')", "cast(a, 'gf(x)')", "cast(a, 'gf(' )", "cast(a, a)", "cast(a, 'q(')",
    "contract(a, a, 'nope')", "contract(1, 2)", "contract('a', 'b')", "concat([], 0)", "concat(a, 0)", "concat([1, 2], 0)", "concat(['a'], 0)", "stack(1)", "minimum(1, 2)", "minimum('a', 'b')", "roll(a, a)", "take(a, 1.5)",
    "iterate(a, a, 1)", "iterate(lambda t, s: s, a, 10**12)", "iterate(lambda t, s: s, a, -1)", "iterate(lambda t, s: s, a, a)", "iterate(lambda t, s: s, a, 2.0)", "iterate(lambda s: s, a, 2)", "iterate(lambda *s: s, a, 2)",
    "iterate(lambda t, s=a: s, a, 2)", "iterate(lambda t, t: t, a, 2)", "iterate(lambda t, sum: sum, a, 2)", "iterate(lambda t, s: s.__class__, a, 2)", "iterate(lambda t, s: s[0], a, 2)", "iterate(lambda t, s: 'x', a, 2)",
    "iterate(lambda t, s: s, 'x', 2)", "iterate(lambda t, s: iterate(lambda u, r: r + 1, s, 90000), a, 90000)", "iterate(lambda t, s: s + 1, a, 99999); " * 2 + "a", "broadcast(a, (10**6, 10**6, 6, 6)) + a", "broadcast(a, (10**30, 6, 6))",
    "; ".join(["a = concat([a, a], 0)"] * 60 + ["a"]), "; ".join(["a = concat([a, a], 0)"] * 26 + ["a + 1"]), "-" * 200 + "a", "a" + "+a" * 1900, "a" + ".T" * 500, "a" + "[0:6]" * 500, "~" * 3990 + "a",
]


@pytest.mark.parametrize("src", HOSTILE, ids=lambda s: s[:40].encode("unicode_escape").decode())
def test_anything_else_is_refused_quickly_and_politely(src):
    t0 = time.perf_counter()
    with pytest.raises(JobError) as e:
        parse({"program": src, "inputs": {"a": A}})
    assert time.perf_counter() - t0 < 2 and len(str(e.value)) < 1500


def test_random_syntax_never_escapes():
    """Only an answer or a JobError, whatever is thrown at the walker."""
    r = np.random.default_rng(0)
    bits = ["a", "x", "1", "2.5", "0", "-1", "'f32'", "'min_plus'", "(", ")", "[", "]", ",", ":", ".", ".T", ".sum", ".reshape", ";", "=", "==", "<", "+", "-", "*", "**", "@", "/", "%", "&", "|", "~", "<<", "lambda t, s:",
            "iterate(", "where(", "cast(", "concat(", "iota(", "take(", "roll(", "__class__", "...", "None", "True", " if ", " else ", "axis=0", "keepdims=True"]
    ok = 0
    for _ in range(4000):
        src = "".join(r.choice(bits, r.integers(1, 9)))
        try:
            parse({"program": src, "inputs": {"a": A, "x": X}})
            ok += 1
        except JobError:
            pass
    assert ok > 5  # some of it is a program, so the walker is reached


def test_nothing_is_ever_evaluated(monkeypatch):
    import builtins

    def bang(*a, **k):
        raise AssertionError("evaluated")

    monkeypatch.setattr(builtins, "eval", bang)
    monkeypatch.setattr(builtins, "exec", bang)
    parse({"program": "(a @ a).sum()", "inputs": {"a": A}})


# ---------------------------------------------------------------- graphs, inputs and caps


def test_a_graph_with_its_hash(box):
    g, _ = trace(lambda a: iterate(lambda t, s: s * s + a, a, 4), [(gf(101), (3,))])
    ins = [{"dtype": "gf(101)", "data": [1, 2, 3]}]
    r = answer(box, graph=json.loads(g.to_json()), hash=g.hash, inputs=ins, verify=True)
    assert r["trust"] == "AGREE"
    for bad in ({"hash": "0" * 64}, {"hash": None}, {"inputs": []}, {"inputs": [{"dtype": "f32", "data": [1, 2, 3]}]}, {"graph": {"nodes": 1}}, {"graph": "[" * 100000}, {"graph": 7}):
        with pytest.raises(JobError):
            parse({"graph": g.to_json(), "hash": g.hash, "inputs": ins, **bad})


def test_a_graph_cannot_hide_a_long_loop():
    g, _ = trace(lambda a: iterate(lambda t, s: iterate(lambda u, r: r.T, s, 50000), a, 50000), [(f32, (3, 3))])
    with pytest.raises(JobError, match="loop steps"):  # its body does no arithmetic, so counting operations would miss it
        parse({"graph": g.to_json(), "hash": g.hash, "inputs": [{"dtype": "f32", "shape": [3, 3], "zeros": True}]})


@pytest.mark.parametrize("dtype", ["f16", "f32", "f64", "i32", "i64", "u32", "u64", "u1", "gf(2)", "gf(2147483647)", "q(16,16)", "q(4,4)"])
def test_every_carrier_goes_in_and_comes_out(box, dtype):
    d = J.dtype_of(dtype)
    p = parse({"program": "x", "inputs": {"x": {"dtype": dtype, "shape": [50], "random": 3}}})
    a = p.inputs[0].make()
    assert a.dtype == d.storage and a.shape == (50,) and d.holds(a) and len(np.unique(a)) > 1
    r = answer(box, program="x.reshape(5, 10)", inputs={"x": {"dtype": dtype, "shape": [50], "base64": base64.b64encode(a.tobytes()).decode()}})
    assert r["outputs"][0]["dtype"] == d.name
    np.testing.assert_array_equal(np.array(r["outputs"][0]["data"]), d.decode(a).reshape(5, 10))


@pytest.mark.parametrize("bad", [
    None, [1, 2], {}, {"dtype": "f32"}, {"dtype": "f32", "shape": [3]}, {"dtype": "f32", "data": [1], "zeros": True}, {"dtype": "f99", "data": [1]}, {"dtype": 7, "data": [1]}, {"dtype": "f32", "data": [[1], [1, 2]]},
    {"dtype": "f32", "data": ["x"]}, {"dtype": "f32", "data": []}, {"dtype": "f32", "data": None}, {"dtype": "f32", "data": {"a": 1}}, {"dtype": "i32", "data": [1.5]}, {"dtype": "i32", "data": [2**40]}, {"dtype": "u64", "data": [2**70]},
    {"dtype": "u1", "data": [2]}, {"dtype": "f32", "shape": [2], "data": [1, 2, 3]}, {"dtype": "f32", "shape": [2], "base64": "AAAA"}, {"dtype": "f32", "shape": [1], "base64": "!!!!"}, {"dtype": "gf(5)", "shape": [1], "base64": "//////8="},
    {"dtype": "gf(5)", "shape": [1], "base64": "/////w=="}, {"dtype": "f32", "shape": [-1], "zeros": True}, {"dtype": "f32", "shape": [0], "zeros": True}, {"dtype": "f32", "shape": [1.0], "zeros": True}, {"dtype": "f32", "shape": [True], "zeros": True},
    {"dtype": "f32", "shape": 5, "zeros": True}, {"dtype": "f32", "shape": [1] * 9, "zeros": True}, {"dtype": "f32", "shape": [2], "zeros": False}, {"dtype": "f32", "shape": [2], "random": "x"}, {"dtype": "f32", "shape": [2], "random": -1},
    {"dtype": "f32", "shape": [2], "random": {"low": 2, "high": 1}}, {"dtype": "f32", "shape": [2], "random": {"high": 1e300}}, {"dtype": "f32", "shape": [2], "random": {"high": float("nan")}}, {"dtype": "u1", "shape": [2], "random": {"high": 5}},
    {"dtype": "i32", "shape": [2], "random": {"low": 0.5}}, {"dtype": "q(16,16)", "shape": [2], "random": {"low": 0.1, "high": 0.1000001}}, {"dtype": "u1", "shape": [5], "iota": True}, {"dtype": "f16", "shape": [5000], "iota": True}, {"dtype": "f32", "shape": [2], "zeros": True, "via": "cpu"},
], ids=str)
def test_bad_inputs_are_refused(bad):
    with pytest.raises(JobError):
        parse({"program": "x + x" if not (isinstance(bad, dict) and str(bad.get("dtype")).startswith("u1")) else "x & x", "inputs": {"x": bad}})


def test_size_is_checked_before_anything_is_made(monkeypatch):
    monkeypatch.setattr(np, "zeros", lambda *a, **k: pytest.fail("allocated"))
    monkeypatch.setattr(J, "_random", lambda *a, **k: pytest.fail("allocated"))
    big = {"dtype": "f64", "shape": [1 << 20, 1 << 20], "zeros": True}
    half = {"dtype": "f64", "shape": [75_000_000], "random": 0}
    for ins in ({"x": big}, {"x": half, "y": half}):
        with pytest.raises(JobError) as e:
            parse({"program": "x", "inputs": ins})
        assert e.value.status == 413
    for src, cap in (("x.reshape(4096, 1) @ x.reshape(1, 4096)", Caps(memory=1 << 20)), ("x @ x", Caps(ops=100))):
        with pytest.raises(JobError) as e:
            parse({"program": src, "inputs": {"x": {"dtype": "f32", "shape": [4096], "random": 0}}}, cap)
        assert e.value.status == 413
    parse({"program": "x", "inputs": {"x": half}})  # checked, and still not made


@pytest.mark.parametrize("extra", [{"via": "metal"}, {"target": "cpu"}, {"machine": "studio"}, {"nonsense": 1}, {"verify": "cpu"}, {"verify": 1}, {"fresh": "yes"}, {"graph": {}}])
def test_a_job_cannot_name_hardware_or_anything_unknown(extra):
    with pytest.raises(JobError, match="does not name hardware" if set(extra) & {"via", "target", "machine"} else None):
        parse({"program": "a", "inputs": {"a": A}, **extra})


@pytest.mark.parametrize("name", ["sum", "iota", "__class__", "1x", "a b", "", "x" * 40, "_x"])
def test_input_names(name):
    with pytest.raises(JobError):
        parse({"program": "a", "inputs": {"a": A, name: A}})


# ---------------------------------------------------------------- the queue


def test_the_same_job_is_the_same_id(gated):
    j, g = gated
    g.go.set()
    one = j.submit({"program": "a + b", "inputs": {"a": A, "b": A}})
    j.wait(one, 20)
    assert j.add({"inputs": {"b": A, "a": A}, "program": " a   +  b "}) == (one, True)  # spelling does not count
    assert g.runs == 1
    others = [{"program": "a + b", "inputs": {"a": A, "b": A}, "verify": True}, {"program": "a - b", "inputs": {"a": A, "b": A}}, {"program": "a + b", "inputs": {"a": A, "b": {**A, "random": 9}}},
              {"program": "a + b", "inputs": {"a": A, "b": A}, "fresh": True}, {"program": "a + b", "inputs": {"a": A, "b": A}, "fresh": True}]
    ids = {one}
    for spec in others:
        ids.add(i := j.submit(spec))
        assert j.wait(i, 20)["state"] == "done"
    assert len(ids) == 6


def test_queue_cancel_and_bounds(gated):
    j, g = gated
    job = lambda n: {"program": "a", "inputs": {"a": {**A, "random": n}}}  # noqa: E731
    first = j.submit({"program": "a + a", "inputs": {"a": A}})
    while j.status(first)["state"] == "queued":
        time.sleep(0.01)
    with pytest.raises(JobError, match="running; only a queued job"):
        j.cancel(first)
    with pytest.raises(JobError) as e:
        j.result(first)
    assert e.value.status == 409
    second, third = j.submit(job(1)), j.submit(job(2))
    assert j.status(third)["ahead"] == 1
    with pytest.raises(JobError) as e:
        j.submit(job(3))
    assert e.value.status == 429
    assert j.cancel(second)["state"] == "cancelled"
    with pytest.raises(JobError):
        j.cancel(second)
    assert j.submit(job(1)) == second and j.status(second)["state"] == "queued"  # a cancelled job may be sent again
    g.go.set()
    assert j.wait(second, 20)["state"] == j.wait(third, 20)["state"] == "done"
    for n in range(10, 16):
        assert j.wait(j.submit(job(n)), 20)["state"] == "done"
    assert len(j.jobs) <= 4
    with pytest.raises(JobError) as e:
        j.status(first)
    assert e.value.status == 404


def test_a_failure_is_told_and_the_queue_goes_on(box, monkeypatch):
    spec = {"program": "a", "inputs": {"a": A}}
    run = box.runtime.run
    monkeypatch.setattr(box.runtime, "run", lambda *a, **k: 1 / 0)
    i = box.submit(spec)
    s = box.wait(i, 10)
    assert s["state"] == "failed" and "ZeroDivisionError" in s["error"] and "Traceback" not in s["error"]
    monkeypatch.setattr(box.runtime, "run", run)
    assert box.submit(spec) == i and box.wait(i, 20)["state"] == "done"  # and it may be tried again


def test_held_bytes_are_bounded(gated):
    j, _ = gated
    j.max_held = 3000
    data = lambda v: {"program": "a", "inputs": {"a": {"dtype": "f64", "data": [v] * 250}}}  # noqa: E731
    j.submit(data(1.0))
    with pytest.raises(JobError) as e:
        j.submit(data(2.0))
    assert e.value.status == 429


def test_slices_and_words_for_what_json_lacks(box):
    i = box.submit({"program": "(x / 0, x)", "inputs": {"x": {"dtype": "f64", "data": [[0, 1, -1], [2, 3, 4]]}}})
    box.wait(i, 20)
    r = box.result(i)
    assert r["outputs"][0]["data"][0] == ["nan", "inf", "-inf"]
    json.dumps(r, allow_nan=False)
    assert box.result(i, 1, "1, 0:2")["outputs"][0]["data"] == [2, 3]
    assert box.result(i, 1, ":, -1")["outputs"][0]["data"] == [-1, 4]
    small = box.result(i, 1, limit=2)["outputs"][0]
    assert "data" not in small and len(small["sha256"]) == 64 and "slice" in small["summary"]
    for out, part in ((1, "x"), (1, "0:4:2"), (1, "9"), (1, "0,0,0"), (2, None), (-1, None), (None, "0"), (1, "0,,")):
        with pytest.raises(JobError):
            box.result(i, out, part)


# ---------------------------------------------------------------- HTTP


def ask(j, method, path, body=None, key=KEY, **headers):
    raw = body if isinstance(body, bytes) else b"" if body is None else json.dumps(body).encode()
    s, h, b = j.handle(method, path, {"authorization": f"Bearer {key}", **headers}, raw, KEY)
    assert h["Cache-Control"] == "no-store" and not any(k.lower().startswith("access-control") for k in h)
    out = json.loads(b)
    assert "Traceback" not in b.decode() and (s == 401 or out["epoch"] == j.epoch)
    return s, out


def test_a_job_over_http(box):
    spec = {"program": "(a @ a).sum(0)", "inputs": {"a": A}, "verify": True}
    s, r = ask(box, "POST", "/jobs?wait=20", spec)
    assert s == 200 and r["state"] == "done" and r["reused"] is False
    assert ask(box, "POST", "/jobs", spec)[1]["reused"] is True
    path = f"/jobs/{r['id']}"
    assert ask(box, "GET", path)[1]["trust"] == "AGREE"
    s, full = ask(box, "GET", path + "/result")
    a = parse({"program": "a", "inputs": {"a": A}}).inputs[0].make().astype(np.int64)
    assert s == 200 and full["outputs"][0]["data"] == ((a @ a).sum(0) % 101).tolist()
    s, part = ask(box, "GET", path + "/result?output=0&slice=1:3&format=base64")
    assert np.frombuffer(base64.b64decode(part["outputs"][0]["base64"]), np.uint32).tolist() == full["outputs"][0]["data"][1:3]
    assert [x["id"] for x in ask(box, "GET", "/jobs")[1]["jobs"]] == [r["id"]]
    assert ask(box, "DELETE", path)[0] == 409


def test_every_wrong_key_is_401(box):
    for auth in ({}, {"Authorization": ""}, {"Authorization": KEY}, {"Authorization": "Bearer"}, {"Authorization": "Bearer nope"}, {"Authorization": f"Basic {KEY}"}, {"Authorization": f"Bearer {KEY}x"}, {"Authorization": "Bearer \u00e9"}):
        for method, path in (("GET", "/jobs"), ("POST", "/jobs"), ("OPTIONS", "/jobs"), ("GET", "/elsewhere")):
            s, h, b = box.handle(method, path, auth, b"{", KEY)
            assert s == 401 and h["Cache-Control"] == "no-store" and "WWW-Authenticate" in h and box.epoch not in b.decode()
    assert box.handle("GET", "/jobs", {"Authorization": "Bearer "}, b"", "")[0] == 401  # no key set means nobody, not anybody
    assert box.handle("GET", "/jobs", {"AUTHORIZATION": f"bearer {KEY}"}, b"", KEY)[0] == 200


@pytest.mark.parametrize("method, path, body, status", [
    ("GET", "/", None, 404), ("GET", "/jobs/x/y", None, 404), ("GET", "/jobs/a/result/b", None, 404), ("GET", "/jobs/nope", None, 404), ("GET", "/jobs/nope/result", None, 404), ("DELETE", "/jobs/nope", None, 404),
    ("PUT", "/jobs", None, 405), ("OPTIONS", "/jobs", None, 405), ("POST", "/jobs/nope", None, 405), ("DELETE", "/jobs/nope/result", None, 405), ("GET", "/jobs/../../etc/passwd", None, 404),
    ("POST", "/jobs", None, 400), ("POST", "/jobs", b"{", 400), ("POST", "/jobs", b"\xff\xfe", 400), ("POST", "/jobs", b"[" * 200000, 400), ("POST", "/jobs", [], 400), ("POST", "/jobs", {"program": "a"}, 400),
    ("POST", "/jobs", {"program": "a", "inputs": {"a": A}, "via": "cpu"}, 400), ("GET", "/jobs?wait=x", None, 400), ("POST", "/jobs", {"program": "a", "inputs": {"a": {"dtype": "f64", "shape": [10**9], "zeros": True}}}, 413),
])
def test_http_errors(box, method, path, body, status):
    s, r = ask(box, method, path, body)
    assert s == status and r["error"]


def test_a_long_body_and_a_restart(box, monkeypatch):
    monkeypatch.setattr(J, "MAX_BODY", 10)
    assert ask(box, "POST", "/jobs", {"program": "aaaaaaaa"})[0] == 413
    assert Jobs(box.runtime).epoch != box.epoch


# ---------------------------------------------------------------- MCP


class Client:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-m", "ocompute.mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(SRC)})
        self.n = 0

    def raw(self, line: bytes):
        self.p.stdin.write(line + b"\n")
        self.p.stdin.flush()

    def read(self):
        line = self.p.stdout.readline()
        assert line, self.p.stderr.read().decode()
        return json.loads(line)

    def ask(self, method, params=None, modern=True, **meta):
        self.n += 1
        params = dict(params or {})
        if modern:
            params["_meta"] = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}, **meta}
        self.raw(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}).encode())
        r = self.read()
        assert r["id"] == self.n and r["jsonrpc"] == "2.0"
        return r

    def tool(self, name, modern=True, **args):
        r = self.ask("tools/call", {"name": name, "arguments": args}, modern)["result"]
        assert json.loads(r["content"][0]["text"]) == r["structuredContent"]
        return r["isError"], r["structuredContent"]


@pytest.fixture
def mcp():
    c = Client()
    yield c
    c.p.stdin.close()
    assert c.p.wait(20) == 0
    assert c.p.stdout.read() == b""
    c.p.stdout.close()
    c.p.stderr.close()


def test_mcp_today(mcp):
    d = mcp.ask("server/discover")["result"]
    assert d["supportedVersions"] == ["2026-07-28"] and d["resultType"] == "complete" and "tools" in d["capabilities"]
    tools = mcp.ask("tools/list")["result"]
    assert [t["name"] for t in tools["tools"]] == ["submit_job", "job_status", "job_result", "cluster_status"] and tools["cacheScope"] == "public"
    err, r = mcp.tool("submit_job", program="(a @ a).sum(0)", inputs={"a": A}, verify=True)
    assert not err and r["trust"] == "AGREE" and len(r["outputs"][0]["data"]) == 6 and r["ran_on"]
    err, r = mcp.tool("submit_job", program="x * 2", inputs={"x": {"dtype": "i32", "shape": [100, 50], "iota": True}})
    assert not err and "data" not in r["outputs"][0] and r["outputs"][0]["shape"] == [100, 50]
    assert mcp.tool("job_result", id=r["id"], slice="99, 48:")[1]["outputs"][0]["data"] == [9996, 9998]
    assert mcp.tool("job_status", id=r["id"])[1]["state"] == "done" and len(mcp.tool("job_status")[1]["jobs"]) == 2
    assert next(m for m in mcp.tool("cluster_status")[1]["machines"] if m["machine"] == "cpu")["usable"]
    err, r = mcp.tool("submit_job", program="iterate(lambda t, s: s * s + x, x, 500)", inputs={"x": {"dtype": "gf(2147483647)", "shape": [2000, 2000], "random": 0}}, wait_s=0)
    assert not err and r["state"] in ("queued", "running")  # stdin closes while this runs, and the server still leaves at once


def test_mcp_mistakes(mcp):
    for name, args in (("submit_job", {"program": "a.__class__", "inputs": {"a": A}}), ("submit_job", {"program": "a", "inputs": {"a": A}, "via": "metal"}), ("submit_job", {}), ("submit_job", {"program": 7}),
                       ("submit_job", {"program": "a", "inputs": {"a": A}, "wait_s": 1e9}), ("job_status", {"id": "nope"}), ("job_result", {"id": "nope"}), ("job_result", {"id": "x", "output": True})):
        err, r = mcp.tool(name, **args)
        assert err and r["error"]
    assert mcp.ask("tools/call", {"name": "rm"})["error"]["code"] == -32602
    assert mcp.ask("tools/call", {"name": ["x"]})["error"]["code"] == -32602
    assert mcp.ask("nope")["error"]["code"] == -32601
    assert mcp.ask("ping")["error"]["code"] == -32601  # gone from this version
    e = mcp.ask("tools/list", **{"io.modelcontextprotocol/protocolVersion": "1900-01-01"})["error"]
    assert e["code"] == -32022 and e["data"] == {"supported": ["2026-07-28"], "requested": "1900-01-01"}
    assert mcp.ask("tools/list", modern=False)["error"]["code"] == -32602  # neither a version nor a handshake
    for line, code in ((b"{", -32700), (b"[]", -32600), (b"7", -32600), (b'{"jsonrpc":"2.0","id":null,"method":"ping"}', -32600), (b'{"id":1,"method":"ping"}', -32600), (b"[" * 100000, -32700)):
        mcp.raw(line)
        assert mcp.read()["error"]["code"] == code
    mcp.raw(b'{"jsonrpc":"2.0","method":"notifications/anything"}')
    mcp.raw(b"")
    assert mcp.ask("tools/list")["result"]["tools"]


def test_mcp_with_the_old_handshake(mcp):
    assert mcp.ask("ping", modern=False)["result"] == {}
    r = mcp.ask("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}, modern=False)["result"]
    assert r["protocolVersion"] == "2025-06-18" and r["serverInfo"]["name"] == "ocompute"
    mcp.raw(b'{"jsonrpc":"2.0","method":"notifications/initialized"}')
    assert "ttlMs" not in mcp.ask("tools/list", modern=False)["result"]
    assert mcp.tool("submit_job", modern=False, program="a.sum()", inputs={"a": {"dtype": "i32", "data": [1, 2]}})[1]["outputs"][0]["data"] == 3
    assert mcp.ask("initialize", {"protocolVersion": "2031-01-01"}, modern=False)["result"]["protocolVersion"] == "2025-11-25"


def test_mcp_a_cancelled_call_stays_silent(mcp):
    meta = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}
    slow = {"program": "iterate(lambda t, s: s * s + x, x, 300)", "inputs": {"x": {"dtype": "gf(2147483647)", "shape": [1000, 1000], "random": 0}}, "wait_s": 50}
    mcp.raw(json.dumps({"jsonrpc": "2.0", "id": "slow", "method": "tools/call", "params": {"name": "submit_job", "arguments": slow, "_meta": meta}}).encode())
    mcp.raw(b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"slow"}}')
    assert mcp.ask("server/discover")["result"]  # answered while the call is in the air
    assert mcp.tool("job_status", wait_s=0)[1]["epoch"]
    while not (sent := mcp.tool("job_status")[1]["jobs"]):
        time.sleep(0.01)
    jid = sent[0]["id"]
    assert mcp.tool("job_status", id=jid, wait_s=50)[1]["state"] == "done"
    assert mcp.ask("tools/list")["result"]["tools"]  # every read so far matched its own id, so the cancelled one never spoke
