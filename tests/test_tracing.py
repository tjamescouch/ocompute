"""A trace may be left out only when it would give the same graph. Here is every way we know to make it give another."""
import functools
import random
import re
import sys
import threading
import types

import numpy as np
import pytest

import ocompute as oc
from ocompute import ir, tracing
from ocompute.backends.cpu import CpuBackend
from ocompute.backends.oracle import OracleBackend
from ocompute.ir import trace
from ocompute.runtime import Runtime
from ocompute.tracing import Traces, fingerprint

SIG = ((oc.f32, (4,)),)


@pytest.fixture
def count(monkeypatch):
    """How often `Traces` has really traced."""
    n = [0]

    def counted(fn, sig):
        n[0] += 1
        return trace(fn, sig)

    monkeypatch.setattr(tracing, "trace", counted)
    return n


def same(t: Traces, sig=SIG):
    """What `t` says, which must be what tracing says now."""
    (g, single), (h, one) = t(sig), trace(t.fn, sig)
    assert (g.hash, single) == (h.hash, one)
    return g.hash


def program(source: str):
    """A module of its own, so that its globals are real ones."""
    ns = {"oc": oc, "np": np, "functools": functools, "__name__": "user"}
    exec(compile(source, "user.py", "exec"), ns)
    return ns


# ---------------------------------------------------------------- what is noticed

NOTICED = {  # a program, and a change after which `f` is another function
    "global": ("k = 2.0\ndef f(x): return x * k", "k = 3.0"),
    "global to another type": ("k = 1\ndef f(x): return x, oc.const(k)", "k = 1.0"),
    "one to true": ("k = 1\ndef f(x): return x, oc.const(k)", "k = True"),
    "sign of zero": ("k = 0.0\ndef f(x): return x + k", "k = -0.0"),
    "sign of nan": ("k = float('nan')\ndef f(x): return x + k", "k = -k"),
    "number to nan": ("k = 1.0\ndef f(x): return x + k", "k = float('nan')"),
    "nan to number": ("k = float('nan')\ndef f(x): return x + k", "k = 1.0"),
    "complex": ("k = 1 + 2j\ndef f(x): return x * k.imag", "k = 1 + 3j"),
    "numpy scalar to python": ("k = np.float32(2)\ndef f(x): return x, oc.const(k)", "k = 2.0"),
    "numpy scalar": ("k = np.int64(2)\ndef f(x): return oc.roll(x, k)", "k = np.int64(3)"),
    "numpy dtype": ("d = np.dtype('f4')\ndef f(x): return x, oc.const(np.ones(3, d))", "d = np.dtype('f8')"),
    "numpy type": ("d = np.float32\ndef f(x): return x, oc.const(d(1))", "d = np.float64"),
    "carrier": ("d = oc.i32\ndef f(x): return oc.cast(x, d)", "d = oc.i64"),
    "string": ("mode = 'up'\ndef f(x): return x if mode == 'up' else -x", "mode = 'down'"),
    "none": ("k = None\ndef f(x): return x if k is None else x * k", "k = 2.0"),
    "range": ("r = range(1, 3)\ndef f(x): return x * float(sum(r))", "r = range(1, 4)"),
    "slice": ("s = slice(0, 2)\ndef f(x): return x[s]", "s = slice(1, 3)"),
    "closure": ("def make():\n  k = 2.0\n  def f(x): return x * k\n  def put(v):\n    nonlocal k\n    k = v\n  return f, put\nf, put = make()", "put(3.0)"),
    "closure of a nested function": ("def make():\n  k = 2.0\n  def f(x):\n    g = lambda: (lambda: k)()\n    return x * g()\n  def put(v):\n    nonlocal k\n    k = v\n"
                                     "  return f, put\nf, put = make()", "put(3.0)"),
    "list in place": ("ks = [1.0, 2.0]\ndef f(x): return x * ks[1]", "ks[1] = 3.0"),
    "list grown": ("ks = [1.0]\ndef f(x): return x * float(len(ks))", "ks.append(1.0)"),
    "list inside a tuple": ("ks = (1, [2.0])\ndef f(x): return x * ks[1][0]", "ks[1][0] = 3.0"),
    "list that holds itself": ("ks = [2.0]\nks.append(ks)\ndef f(x): return x * ks[1][1][0]", "ks[0] = 3.0"),
    "list to tuple": ("ks = [2.0]\ndef f(x): return x if isinstance(ks, list) else -x", "ks = (2.0,)"),
    "dict in place": ("p = {'k': 2.0}\ndef f(x): return x * p['k']", "p['k'] = 3.0"),
    "order of a dict": ("p = {'a': 2.0, 'b': 3.0}\ndef f(x): return x - next(iter(p.values()))", "p['a'] = p.pop('a')"),
    "array in place": ("a = np.arange(4.0)\ndef f(x): return x * a", "a[2] = 7"),
    "array's type": ("a = np.ones(2, np.int32)\ndef f(x): return x, oc.const(a)", "a = a.view(np.float32)"),
    "array's shape": ("a = np.ones((2, 2))\ndef f(x): return x, oc.const(a)", "a = a.reshape(4, 1)"),
    "array's layout": ("a = np.arange(4.0).reshape(2, 2)\ndef f(x): return x * a.ravel('K')", "a = np.asfortranarray(a)"),
    "default": ("def f(x, k=2.0): return x * k", "f.__defaults__ = (3.0,)"),
    "keyword default": ("def f(x, *, k=2.0): return x * k", "f.__kwdefaults__['k'] = 3.0"),
    "list as default": ("def f(x, ks=[2.0]): return x * ks[0]", "f.__defaults__[0][0] = 3.0"),
    "attribute of a function": ("def f(x): return x * f.k\nf.k = 2.0", "f.k = 3.0"),
    "helper": ("def h(x): return x * 2.0\ndef f(x): return h(x)", "def h(x): return x * 3.0"),
    "helper written again, word for word but one": ("exec('def h(x): return x * 2.0')\ndef f(x): return h(x)", "exec('def h(x): return x * 3.0')"),
    "helper's global": ("k = 2.0\ndef h(x): return x * k\ndef f(x): return h(x)", "k = 3.0"),
    "helper's default": ("def h(x, k=2.0): return x * k\ndef f(x): return h(x)", "h.__defaults__ = (3.0,)"),
    "helper's code": ("def h(x): return x * 2.0\ndef f(x): return h(x)", "h.__code__ = (lambda x: x * 3.0).__code__"),
    "helper in a list": ("hs = [lambda x: x * 2.0]\ndef f(x): return hs[0](x)", "hs[0] = lambda x: x * 3.0"),
    "one code, two closures": ("def make(k): return lambda x: x * k\nh = make(2.0)\ndef f(x): return h(x)", "h = make(3.0)"),
    "global of a nested lambda": ("k = 2.0\ndef f(x): return (lambda v: [w * k for w in [v]][0])(x)", "k = 3.0"),
    "global of a loop's body": ("k = 2.0\ndef f(x): return oc.iterate(lambda t, v: v * k, x, 3)", "k = 3.0"),
    "global read in a generator": ("k = 2.0\ndef f(x): return x * sum(k * i for i in range(3))", "k = 3.0"),
    "partial": ("def h(x, k): return x * k\nh2 = functools.partial(h, k=2.0)\ndef f(x): return h2(x)", "h2.keywords['k'] = 3.0"),
    "partial's function": ("k = 2.0\nh = functools.partial(lambda a, x: x * k, 1)\ndef f(x): return h(x)", "k = 3.0"),
    "recursion": ("n = 3\ndef f(x, i=0): return x if i == n else f(x * 2.0, i + 1)", "n = 4"),
    "recursion by turns": ("n = 3\ndef g(x, i): return f(x * 2.0, i + 1)\ndef f(x, i=0): return x if i == n else g(x, i)", "n = 4"),
    "class attribute": ("class P: k = 2.0\ndef f(x): return x * P.k", "P.k = 3.0"),
    "attribute of a base class": ("class B: k = 2.0\nclass P(B): pass\ndef f(x): return x * P.k", "B.k = 3.0"),
    "method": ("class P:\n  def __init__(s, x): s.x = x\n  def go(s): return s.x * 2.0\ndef f(x): return P(x).go()", "P.go = lambda s: s.x * 3.0"),
    "operator of a class": ("class P:\n  def __init__(s, x): s.x = x\n  def __add__(s, o): return s.x + o\ndef f(x): return P(x) + 1.0", "P.__add__ = lambda s, o: s.x - o"),
    "static method": ("k = 2.0\nclass P:\n  @staticmethod\n  def go(x): return x * k\ndef f(x): return P.go(x)", "k = 3.0"),
    "property": ("k = 2.0\nclass P:\n  __slots__ = ('x',)\n  y = property(lambda s: s.x * k)\ndef f(x):\n  p = P()\n  p.x = x\n  return p.y", "k = 3.0"),
    "builtin under a new meaning": ("def f(x): return x * abs(-2.0)", "abs = lambda v: 5.0"),
    "name that was not there": ("def f(x):\n  try: return x * late\n  except NameError: return x", "late = 4.0"),
    "name that is gone": ("late = 4.0\ndef f(x):\n  try: return x * late\n  except NameError: return x", "del late"),
    "module under a new meaning": ("def f(x): return x * np.pi", "class np: pi = 3.0"),
    "module handed around": ("def h(m, x): return x * m.pi\ndef f(x): return h(np, x)", "class np: pi = 3.0"),
    "module in a list": ("import math\nms = [math]\ndef f(x): return x * ms[0].pi", "ms[0] = functools"),
    "two names for one list": ("a = [1.0]\nb = a\ndef f(x):\n  a[0] = 2.0\n  k = b[0]\n  a[0] = 1.0\n  return x * k", "b = [1.0]"),
    "arrays that share memory": ("a = np.ones(4)\nb = a[:2]\ndef f(x):\n  a[0] = 2.0\n  k = float(b[0])\n  a[0] = 1.0\n  return x * k", "b = np.ones(2)"),
    "which nan": ("n = float('nan')\nns = [n]\ndef f(x): return x if n in ns else -x", "ns = [float('nan')]"),
    "either of two modules": ("import math\nc = True\ndef h(m, x): return x * (m if c else math).inf\ndef f(x): return h(np, x)", "class np: inf = 3.0"),
}
NOTICED["module in a list"] = (NOTICED["module in a list"][0], "class M: pi = 3.0\nms[0] = M")


@pytest.mark.parametrize("name", NOTICED)
def test_a_change_is_noticed(name, count):
    source, change = NOTICED[name]
    ns = program(source)
    t = Traces(ns["f"])
    was = {same(t) for _ in range(4)}
    assert len(was) == 1 and count[0] == 2  # and nothing is traced a third time
    exec(change, ns)
    assert same(t) not in was
    for _ in range(3):
        assert same(t) not in was
    assert count[0] == 4


def test_a_change_undone_finds_the_first_graph_again(count):
    ns = program("k = 2.0\ndef f(x): return x * k")
    t = Traces(ns["f"])
    for k in (2.0, 3.0, 2.0, 3.0, 2.0, 3.0, 2.0):
        ns["k"] = k
        same(t)
    assert count[0] == 4


def test_shapes_carriers_and_arity_are_part_of_it(count):
    t = Traces(lambda *xs: [x + 1 for x in xs] if len(xs) > 1 else xs[0].sum())
    sigs = [((d, s),) * n for d in (oc.f32, oc.i32, oc.gf(7), oc.gf(5), oc.fixed(6, 10)) for s in ((4,), (2, 2)) for n in (1, 2)]
    for _ in range(4):
        assert len({same(t, s) for s in sigs}) == len(sigs)
    assert count[0] == 2 * len(sigs)


# ---------------------------------------------------------------- what cannot be told

TRACED = {  # these are traced each time; the change is one that a fingerprint could miss
    "object": ("class P: pass\np = P()\np.k = 2.0\ndef f(x): return x * p.k", "p.k = 3.0"),
    "object that can be called": ("class P:\n  k = 2.0\n  def __call__(s, x): return x * s.k\nf = P()", "f.k = 3.0"),
    "bound method": ("class P:\n  def go(s, x): return x * s.k\np = P()\np.k = 2.0\nf = p.go", "p.k = 3.0"),
    "namespace": ("import types\np = types.SimpleNamespace(k=2.0)\ndef f(x): return x * p.k", "p.k = 3.0"),
    "module of the caller's": ("import types\nm = types.ModuleType('m')\nm.k = 2.0\ndef f(x): return x * m.k", "m.k = 3.0"),
    "metaclass": ("class M(type):\n  k = 2.0\nclass P(metaclass=M): pass\ndef f(x): return x * P.k", "M.k = 3.0"),
    "environment": ("import os\nos.environ['OC_K'] = '2'\ndef f(x): return x * float(os.environ['OC_K'])", "os.environ['OC_K'] = '3'"),
    "getattr": ("k = 2.0\ndef h(): pass\ndef f(x): return x * getattr(h, '__globals__')['k']", "k = 3.0"),
    "globals()": ("k = 2.0\ndef f(x): return x * globals()['k']", "k = 3.0"),
    "eval": ("k = 2.0\ndef f(x): return x * eval('k')", "k = 3.0"),
    "a function's globals": ("k = 2.0\ndef f(x): return x * f.__globals__['k']", "k = 3.0"),
    "a string that reads globals": ("k = 2.0\ndef f(x): return x * float('{0.__globals__[k]}'.format(f))", "k = 3.0"),
    "a frame": ("k = 2.0\ndef f(x): return x * (i for i in [1]).gi_frame.f_globals['k']", "k = 3.0"),
    "import inside": ("import sys, types\nsys.modules['oc_late'] = types.SimpleNamespace(k=2.0)\ndef f(x):\n  from oc_late import k\n  return x * k", "sys.modules['oc_late'].k = 3.0"),
    "one object or two": ("a = 1000.0\nb = a\ndef f(x): return x if a is b else -x", "b = float('1000')"),
    "either object": ("a = 1000.0\nb = a\nc = True\ndef f(x): return x if a is (b if c else None) else -x", "b = float('1000')"),
    "big array": ("a = np.ones(10000)\ndef f(x): return x * float(a[5000])", "a[5000] = 3"),
    "long list": ("a = [1.0] * 10000\ndef f(x): return x * a[5000]", "a[5000] = 3.0"),
    "array of objects": ("a = np.array([2.0, None], object)\ndef f(x): return x * a[0]", "a[0] = 3.0"),
    "address of an array": ("a = np.ones(3)\ndef f(x): return x * float(a.flags.writeable)", "a.flags.writeable = False"),
    "set": ("s = {1.0}\ndef f(x): return x * max(s)", "s.add(3.0)"),
    "remembered helper": ("k = 2.0\n@functools.lru_cache\ndef h(): return k\ndef f(x): return x * h()", "k = 3.0\nh.cache_clear()"),
    "class made inside": ("k = 2.0\ndef f(x):\n  class P: j = k\n  return x * P.j", "k = 3.0"),
    "numpy function of the caller's": ("k = 2.0\nu = np.frompyfunc(lambda v: v * k, 1, 1)\ndef f(x): return x * float(u(1.0))", "k = 3.0"),
}


@pytest.mark.parametrize("name", TRACED)
def test_what_cannot_be_compared_is_traced(name, count):
    source, change = TRACED[name]
    ns = program(source)
    t = Traces(ns["f"])
    assert fingerprint(t.fn) is None
    was = {same(t) for _ in range(3)}
    exec(change, ns)
    assert len(was) == 1 and same(t) not in was and count[0] == 4


ALIVE = {  # each call gives another graph, and nothing is changed from outside
    "numpy's random": "def f(x): return x * float(np.random.rand())",
    "numpy's random, handed around": "def h(m, x): return x * float(m.random.rand())\ndef f(x): return h(np, x)",
    "random": "import random\ndef f(x): return x * random.random()",
    "a generator of numbers": "rng = np.random.default_rng(0)\ndef f(x): return x * float(rng.random())",
    "clock": "import time\ndef f(x): return x * float(time.perf_counter_ns() % 10**7)",
    "count": "import itertools\nn = itertools.count(1)\ndef f(x): return x * float(next(n))",
    "generator": "n = (float(i) for i in range(1, 99))\ndef f(x): return x * next(n)",
    "iterator": "n = iter(range(1, 99))\ndef f(x): return x * float(next(n))",
    "global counter": "n = 0\ndef f(x):\n  global n\n  n += 1\n  return x * float(n)",
    "closure counter": "def make():\n  n = 0\n  def f(x):\n    nonlocal n\n    n += 1\n    return x * float(n)\n  return f\nf = make()",
    "inner counter": "def make():\n  n = 0\n  def f(x):\n    def up():\n      nonlocal n\n      n += 1\n      return float(n)\n    return x * up()\n  return f\nf = make()",
    "counter in a list": "n = [0.0]\ndef f(x):\n  n[0] += 1\n  return x * n[0]",
    "counter in an array": "n = np.zeros(1)\ndef f(x):\n  np.add(n, 1, out=n)\n  return x * float(n[0])",
    "counter in a default": "def f(x, n=[]):\n  n.append(1)\n  return x * float(len(n))",
    "counter on the function": "def f(x):\n  f.n += 1\n  return x * float(f.n)\nf.n = 0",
    "counter on a class": "class P: n = 0\ndef f(x):\n  P.n += 1\n  return x * float(P.n)",
    "counter in a helper": "n = {}\ndef h():\n  n[len(n)] = 1\n  return float(len(n))\ndef f(x): return x * h()",
}


@pytest.mark.parametrize("name", ALIVE)
def test_a_function_that_never_repeats_is_never_held_to_it(name):
    t = Traces(program(ALIVE[name])["f"])
    assert len({t(SIG)[0].hash for _ in range(8)}) == 8


def test_graphs_in_turn():
    ns = program("turn = [0]\ndef f(x):\n  turn[0] = (turn[0] + 1) % 3\n  return [x, -x, x * x][turn[0]]")
    got = [Traces.__call__(t, SIG)[0].hash for t in [Traces(ns["f"])] for _ in range(12)]
    assert len(set(got[:3])) == 3 and got == got[:3] * 4


def test_a_function_found_out_is_traced_from_then_on(monkeypatch, count):
    """If a fingerprint did miss something, two traces that differ say so."""
    ns = program("import random\ndef f(x): return x * random.random()")
    monkeypatch.setattr(tracing, "fingerprint", lambda fn: ("nothing to see",))
    t = Traces(ns["f"])
    assert len({t(SIG)[0].hash for _ in range(6)}) == 6 and t.fickle and not t.kept


def test_side_effects_still_happen(capsys):
    seen = []

    def f(x):
        seen.append(x.shape)
        return x

    def g(x):
        print("tracing")
        return x

    for fn in (f, g):
        t = Traces(fn)
        for _ in range(5):
            t(SIG)
    assert seen == [(4,)] * 5 and capsys.readouterr().out == "tracing\n" * 5
    memo = {}

    def h(x):  # settles: after the first trace there is nothing left to do
        memo.setdefault("k", 2.0)
        return x * memo["k"]

    t = Traces(h)
    for _ in range(4):
        same(t)
    memo.clear()
    same(t)
    assert memo == {"k": 2.0}


def test_it_looks_again_at_what_it_could_not_tell(count):
    ns = program("class P: pass\np = P()\np.k = 2.0\ndef f(x): return x * getattr(p, 'k', p)\ngetattr = lambda o, k, e: 2.0")
    t = Traces(ns["f"])
    for _ in range(50):
        same(t)
    ns["p"], count[0] = 1.0, 0
    for _ in range(50):
        same(t)
    assert count[0] < 20 and t.unsure == 0


def test_it_does_not_look_into_a_whole_library():
    ns = program("\n".join(f"def f{i}(x): return f{i + 1}(x) + 1" for i in range(1000)) + "\ndef f1000(x): return x")
    assert fingerprint(ns["f0"]) is None and fingerprint(ns["f900"]) is not None


def test_an_error_is_raised_each_time(count):
    t = Traces(lambda x: x if x else x)
    for _ in range(4):
        with pytest.raises(oc.IRError, match="truth value"):
            t(SIG)
    assert count[0] == 4


# ---------------------------------------------------------------- parts put in from outside


@pytest.mark.parametrize("where,name", [(oc, "roll"), (ir, "roll"), (ir, "binary"), (ir, "_lift"), (np, "float32"), (np, "arange")], ids=lambda v: getattr(v, "__name__", v))
def test_a_part_replaced_by_name_is_noticed(monkeypatch, where, name):
    ns = program("from ocompute import ir\ndef f(x): return oc.roll(x, 1) + ir.roll(x, 2) * np.arange(4.0) * np.float32(2)")
    t = Traces(ns["f"])
    for _ in range(3):
        same(t)
    old, calls = getattr(where, name), []

    def mine(*a, **k):
        calls.append(1)
        return old(*a, **k)

    monkeypatch.setattr(where, name, mine)
    for _ in range(3):
        n = len(calls)
        t(SIG)
        assert len(calls) > n


@pytest.mark.parametrize("source", ["def h(m, x): return x * m.pi\ndef f(x): return h(np, x)", "ms = [np]\ndef f(x): return x * ms[0].pi",
                                    "def f(x):\n  m = np\n  return (lambda: x * m.pi)()"])
def test_a_part_of_a_module_that_was_handed_around_is_noticed(monkeypatch, count, source):
    t = Traces(program(source)["f"])
    was = {same(t) for _ in range(3)}
    assert len(was) == 1 and count[0] == 2
    monkeypatch.setattr(np, "pi", 3.0)
    assert same(t) not in was and count[0] == 3


def test_a_part_that_leads_to_another_part(monkeypatch):
    """`first` is found only by reading numpy, and only its code says that `second` is read as well."""
    ns = program("def first(m): return m.second\ndef h(m, x): return x * m.first(m)\ndef f(x): return h(np, x)")
    monkeypatch.setattr(np, "first", ns["first"], raising=False)
    monkeypatch.setattr(np, "second", 2.0, raising=False)
    t = Traces(ns["f"])
    was = {same(t) for _ in range(3)}
    monkeypatch.setattr(np, "second", 3.0)
    assert len(was) == 1 and len(t.kept) == 1 and same(t) not in was


@pytest.mark.parametrize("read", ["m.random.rand()", "m.random.get_state()[2]", "m.lib.NumpyVersion('1.0.0').major", "m.load('k.npy')"])
def test_what_else_a_module_holds_is_not_trusted(read):
    ns = program(f"def h(m, x): return x * float({read})\ndef f(x): return h(np, x)")
    assert fingerprint(ns["f"]) is None


def test_a_method_hung_on_a_traced_value_is_noticed(count):
    t = Traces(program("def f(x): return x.twice() + x")["f"])
    try:
        for k in (2.0, 3.0):
            ir.Node.twice = lambda s, k=k: s * k
            assert len({same(t) for _ in range(4)}) == 1
        assert count[0] == 4 and len(t.kept) == 2
        add, known = ir.Node.__add__, {said[0] for said, _ in t.kept.values()}
        ir.Node.__add__ = lambda a, b: a - b
        try:
            assert same(t) not in known and count[0] == 5
        finally:
            ir.Node.__add__ = add
        same(t)
        assert count[0] == 5
    finally:
        del ir.Node.twice
    with pytest.raises(AttributeError):
        t(SIG)


def test_code_it_does_not_understand_is_traced(monkeypatch):
    monkeypatch.setattr(tracing, "_PLAIN", re.compile("RESUME|LOAD_FAST|LOAD_CONST|RETURN_VALUE"))
    assert fingerprint(eval("lambda x: -x")) is None


def test_every_instruction_is_accounted_for():
    """A Python with new instructions should fail here, not give an old graph."""
    import dis

    reach_out = r"""(LOAD|STORE|DELETE)_(NAME|GLOBAL)|(LOAD|STORE|DELETE)_(DEREF|CLASSDEREF|ATTR|METHOD)|LOAD_(BUILD_CLASS|LOCALS|FROM_DICT_\w+|(ZERO_)?SUPER_\w+)
        |IMPORT_\w+|IS_OP|MATCH_CLASS|CHECK_EG_MATCH|PREP_RERAISE_STAR|PRINT_EXPR|SETUP_(ANNOTATIONS|ASYNC_WITH|CLEANUP)|CALL_INTRINSIC_[12]|BEFORE_ASYNC_WITH
        |(GET|END)_(AITER|ANEXT|AWAITABLE|ASYNC_FOR)|ASYNC_GEN_WRAP|INSTRUMENTED_\w+|INTERPRETER_EXIT|EXIT_INIT_CHECK|ENTER_EXECUTOR|RESERVED|COPY_DICT_WITHOUT_KEYS
        |JUMP_IF_NOT_EXC_MATCH|ANNOTATIONS_PLACEHOLDER"""
    if sys.version_info < (3, 15):
        plain = {n for n in dis.opmap if tracing._PLAIN.fullmatch(n)}
        other = {n for n in dis.opmap if re.fullmatch(re.sub(r"\s", "", reach_out), n)}
        assert plain | other == set(dis.opmap) and plain & other <= {"JUMP_IF_NOT_EXC_MATCH"}


# ---------------------------------------------------------------- many changes at random


def test_a_long_run_of_random_changes():
    ns = program("""
import math
a, b, name, flag, ks, table, deep, d = 1.0, 2, "add", True, [1.0, 2.0], {"k": 1.5, 3: 2}, ([1, [2.0]], {"z": (0.0,)}), oc.f32
arr = np.arange(4, dtype=np.float32)
part = arr[1:3]
class P:
    k = 2.0
    def go(x): return x * P.k * b
def make(j): return lambda x, i=1.0: x * j + i * a
h = make(3.0)
hs = [h, make(4.0), P.go]
bound = functools.partial(h, i=0.5)
def f(x):
    y = h(x) + hs[len(ks) % len(hs)](x) + bound(x) + arr.sum() * part[0]
    for k in ks:
        y = y * k if flag else y - k
    y = oc.iterate(lambda t, v: v + float(b) * P.k, y, 2) + deep[0][1][0] + deep[1]["z"][0]
    return (y if name == "add" else -y), oc.const(table["k"]), oc.cast(x, d), oc.const(b), y * math.pi
""")
    r, t = random.Random(0), Traces(ns["f"])
    numbers = [0.0, -0.0, 1, 1.0, True, 2.0, 3, float("nan"), np.float32(2), np.float64(2)]
    changes = [
        lambda: ns.update(a=r.choice(numbers)), lambda: ns.update(b=r.choice([1, 1.0, True, 2, 3])), lambda: ns.update(name=r.choice(["add", "sub"])),
        lambda: ns.update(flag=r.choice([True, False, 1, 0, None])), lambda: ns["ks"].append(r.choice(numbers)), lambda: len(ns["ks"]) > 1 and ns["ks"].pop(),
        lambda: ns.update(ks=list(ns["ks"])), lambda: ns["table"].update(k=r.choice(numbers)), lambda: ns["deep"][0][1].__setitem__(0, r.choice(numbers)),
        lambda: ns["deep"][1].update(z=(r.choice(numbers),)), lambda: ns["arr"].__setitem__(r.randrange(4), r.randrange(3)), lambda: ns.update(part=np.array(ns["part"])),
        lambda: ns.update(part=ns["arr"][r.randrange(3):]), lambda: setattr(ns["P"], "k", r.choice(numbers)), lambda: ns.update(h=ns["make"](r.choice(numbers))),
        lambda: r.shuffle(ns["hs"]), lambda: getattr(ns["bound"], "keywords", {}).update(i=r.choice(numbers)), lambda: ns.update(d=r.choice([oc.f32, oc.f64, oc.i32, oc.fixed(6, 10)])),
        lambda: setattr(ns["hs"][0], "__defaults__", (r.choice(numbers),)), lambda: ns.update(bound=ns["h"]), lambda: ns.update(bound=functools.partial(ns["h"], i=0.5))]
    for _ in range(1500):
        if r.random() < 0.5:
            r.choice(changes)()
        same(t)
    assert len(t.kept) <= tracing.KEEP and not t.fickle


# ---------------------------------------------------------------- as `omnijit` uses it


@pytest.fixture
def rt():
    rt = Runtime([CpuBackend(), OracleBackend()])
    yield rt
    rt.close()


def test_placing_it_elsewhere_shares_the_traces(rt, count):
    k = 2.0
    f = oc.omnijit(lambda x: x * k, via="cpu", rt=rt)
    x = np.ones(3, np.float32)
    for g in (f, f.on("oracle"), f.on("cpu"), f.on("oracle").on("cpu")):
        np.testing.assert_array_equal(g(x).value, x * 2)
    assert count[0] == 2
    k = 5.0
    for g in (f.on("oracle"), f):
        np.testing.assert_array_equal(g(x).value, x * 5)


def test_graph_gives_a_graph_of_ones_own(rt):
    f = oc.omnijit(lambda x: x + np.arange(3.0), rt=rt, via="oracle")
    x = np.ones(3)
    for _ in range(3):
        f(x)
    g = f.graph(x)
    assert g is not f.graph(x) and g.hash == f.graph(x).hash == trace(lambda x: x + np.arange(3.0), [(oc.f64, (3,))])[0].hash


@pytest.mark.parametrize("via", ["cpu", "oracle"])
def test_an_answer_may_be_written_to(rt, via):
    f = oc.omnijit(lambda x: (x, oc.const(np.arange(3.0)), oc.const(2.5), oc.iterate(lambda t, v: oc.const(np.arange(3.0)), x, 2)), rt=rt, via=via)
    for _ in range(4):
        w = f(np.ones(3))
        assert [v.tolist() for v in w.value] == [[1] * 3, [0, 1, 2], 2.5, [0, 1, 2]]
        for v in w.value:
            v[...] = 99


def test_it_holds_a_bounded_number():
    ns = program("k = 0\ndef f(x): return x * float(k)")
    t = Traces(ns["f"])
    for ns["k"] in range(200):
        t(SIG), t(SIG)
    assert len(t.kept) == tracing.KEEP


def test_heavy_graphs_are_not_held(monkeypatch, count):
    monkeypatch.setattr(tracing, "HEAVY", 1000)
    for n, traced in (10, 2), (1000, 6):
        count[0], t = 0, Traces(lambda x, n=n: (x, oc.iterate(lambda t, v: v + np.arange(float(n)).sum() + oc.const(np.arange(n * 1.0))[0], oc.const(0.0), 2)))
        for _ in range(6):
            t(SIG)
        assert count[0] == traced


def test_threads_that_change_what_it_reads():
    """Each thread has its own variable, and all share one helper and one cache."""
    ns = program("def f(x): return x * ks[i]\nks = [0.0] * 8\ni = 0")
    t, wrong, lock = Traces(ns["f"]), [], threading.Lock()
    want = {k: trace(lambda x, k=k: x * k, SIG)[0].hash for k in map(float, range(20))}

    def work(seed):
        r = random.Random(seed)
        for _ in range(300):
            k = float(r.randrange(20))
            if r.random() < 0.5:
                with lock:  # a change and a call that belong together
                    ns["ks"][0] = k
                    if t(SIG)[0].hash != want[k]:
                        wrong.append(k)
            elif t(SIG)[0].hash not in want.values():  # a call in the middle of the others' changes
                wrong.append("torn")

    ts = [threading.Thread(target=work, args=(s,)) for s in range(6)]
    for th in ts:
        th.start()
    for th in ts:
        th.join()
    assert not wrong


def test_hashes_are_addresses_and_stay_the_same():
    """Peers and saved jobs know a program by these."""
    def all_kinds(a, b, i):
        c = oc.concat([a, a[:, ::2]], 1)
        s = oc.iterate(lambda t, x: oc.roll(x, 1, 0) * 2 + b.T[:4, :4].sum() + t, a, 3)
        return c.T, s @ b, oc.arg_reduce("argmin", a), oc.take(a, i, 0), oc.where(a < 1, a, a << 2), oc.cast(a, oc.f32) * 0.1 - -0.0, a.max(0) * np.arange(4)

    i = oc.i32
    assert trace(all_kinds, [(i, (4, 4)), (i, (4, 5)), (i, (2,))])[0].hash == "b98f0ece0cf6a07e23c37382e53ad766926a1699cb60e0cebed24560ed4cbd28"
    assert trace(lambda a, b: (a @ b + 1, oc.broadcast(oc.const(3, oc.gf(7)), (2, 2))), [(oc.gf(7), (2, 2))] * 2)[0].hash == "690b633cb31ff7412bb2fd3957c113287729a2a6215bfb9d3505ce89d74f8de1"


def test_user_code_is_never_run_by_the_look():
    class Trap:
        def __getattribute__(self, name):
            raise AssertionError("touched")

        __eq__ = __hash__ = __len__ = __iter__ = __bool__ = lambda self, *a: pytest.fail("touched")

    trap = Trap()
    for held in (trap, [trap], {1: trap}, (trap,), types.MappingProxyType({1: trap})):
        assert fingerprint(lambda x: held) is None
