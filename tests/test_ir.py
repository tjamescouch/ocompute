import numpy as np
import pytest
from fuzz import CARRIERS, agree, random_graph, sample

import ocompute as oc
from ocompute.interp import evaluate
from ocompute.ir import Graph, promote, unroll, wire_name

SEEDS = range(12)


@pytest.mark.parametrize("d", CARRIERS, ids=str)
def test_json_round_trip_keeps_hash_and_meaning(d):
    for s in SEEDS:
        g, x = random_graph(s, d)
        h = Graph.from_json(g.to_json(), g.hash)
        assert h.hash == g.hash
        agree(evaluate(h, x), evaluate(g, x))


def test_a_tampered_graph_is_refused():
    g, _ = oc.trace(lambda a: a + 1, [(oc.i32, (4,))])
    h, _ = oc.trace(lambda a: a + 2, [(oc.i32, (4,))])
    with pytest.raises(oc.IRError, match="hashes differ"):
        Graph.from_json(h.to_json(), g.hash)


@pytest.mark.parametrize("d", CARRIERS, ids=str)
@pytest.mark.parametrize("weights", [[1, 1], [3, 1, 2], [1] * 6], ids=str)
def test_partition_is_the_same_program(d, weights):
    for s in SEEDS:
        g, x = random_graph(s, d)
        env = {f"in{i}": v for i, v in enumerate(x)}
        stages = oc.partition(g, weights)
        assert 1 <= len(stages) <= len(weights)
        for a, b in zip(stages, stages[1:]):
            assert set(b.takes) <= set(a.gives)  # a boundary is a whole checkpoint
        for st in stages:
            env = dict(zip(st.gives, evaluate(st.graph, [env[w] for w in st.takes]))) | {k: v for k, v in env.items() if st is stages[0] and k.startswith("in")}
        got = [np.array(o.data) if (w := wire_name(o)) is None else env[w] for o in g.outputs]
        for a, b in zip(got, evaluate(g, x)):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("d", CARRIERS, ids=str)
def test_unroll_and_promote_keep_meaning(d):
    for s in SEEDS:
        g, x = random_graph(s, d)
        agree(evaluate(unroll(g), x), evaluate(g, x))
        if d is oc.f32:
            up = promote(g)
            hi = evaluate(up, [v.astype(t.storage) for v, (t, _) in zip(x, up.inputs)])
            agree([h.astype(l.dtype) for h, l in zip(hi, evaluate(g, x))], evaluate(g, x), 1e-3)


def test_hash_depends_on_meaning_not_on_names():
    f, _ = oc.trace(lambda a, b: a * b + a, [(oc.f32, (3,))] * 2)
    g, _ = oc.trace(lambda x, y: x * y + x, [(oc.f32, (3,))] * 2)
    h, _ = oc.trace(lambda x, y: x * y + y, [(oc.f32, (3,))] * 2)
    assert f.hash == g.hash != h.hash


def test_degree_bounds_a_polynomial():
    F = oc.gf(101)
    sig = [(F, (3, 3)), (F, (3, 3))]
    assert oc.trace(lambda a, b: a @ b + a, sig)[0].degree == 2
    assert oc.trace(lambda a, b: (a @ b) * a + b, sig)[0].degree == 3


@pytest.mark.parametrize("p", [7, 65521, 2147483647])
def test_derivative_over_a_finite_field(p):
    F = oc.gf(p)
    rng = np.random.default_rng(p)
    x, d = (rng.integers(0, p, 50).astype(np.uint32) for _ in "xd")
    g, _ = oc.trace(oc.derivative(lambda a: 3 * a**4 - a * a + 5), [(F, (50,))] * 2)
    y, dy = evaluate(g, [x, d])
    X, D = x.astype(object), d.astype(object)
    np.testing.assert_array_equal(y, ((3 * X**4 - X * X + 5) % p).astype(np.uint32))
    np.testing.assert_array_equal(dy, ((12 * X**3 - 2 * X) * D % p).astype(np.uint32))


def test_derivative_of_a_matrix_product():
    rng = np.random.default_rng(0)
    a, b, da, db = (rng.normal(size=(4, 4)) for _ in range(4))
    g, _ = oc.trace(oc.derivative(lambda x, y: (x @ y).sum()), [(oc.f64, (4, 4))] * 4)
    _, dy = evaluate(g, [a, b, da, db])
    np.testing.assert_allclose(dy, (da @ b + a @ db).sum(), rtol=1e-12)


def test_mixed_carriers_are_refused():
    with pytest.raises(oc.IRError):
        oc.trace(lambda a, b: a + b, [(oc.gf(7), (3,)), (oc.gf(5), (3,))])
    with pytest.raises(oc.IRError, match="truth value"):
        oc.trace(lambda a: a if a else a, [(oc.f32, ())])
    assert sample(np.random.default_rng(0), oc.u1, (4,)).dtype == np.uint8
