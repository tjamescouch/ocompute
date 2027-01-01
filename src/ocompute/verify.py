"""Cross-hardware verification: a second opinion on a Witness."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .backends.base import BackendError
from .bounds import bounds
from .cluster import BLOCKS
from .interp import evaluate
from .ir import Graph, promote, topo
from .jit import vectors
from .router import Placement, RoutingError, parse_via, whole
from .witness import Evidence, Witness

TOL = {"f16": 2e-2, "f32": 1e-4, "f64": 1e-9}
SLACK = {"df64": 256.0}  # a pair of f32 carries about 8 bits less than the f64 it stands for
NOISE = 30  # an error this many times what rounding was seen to do is not rounding


@dataclass
class _Rounding:
    """What rounding does to this graph on these inputs. Worked out only if asked."""

    g: Graph
    inputs: list
    slack: float = 1.0  # how much coarser the target's arithmetic is than its carrier's name

    @cached_property
    def bounds(self):
        return bounds(self.g, self.inputs)

    @cached_property
    def native(self):
        """The interpreter at the graph's own precision."""
        return evaluate(self.g, self.inputs)

    @cached_property
    def nudged(self):
        """The same, with each real input moved by about one rounding."""
        rng, runs = np.random.default_rng(0), [self.native]
        for _ in range(2):
            x = [(v * (1 + np.finfo(v.dtype).eps * rng.uniform(-1, 1, v.shape))).astype(v.dtype) if v.dtype.kind == "f" else v for v in self.inputs]
            runs.append(evaluate(self.g, x))
        return runs


def _alike(a, b):
    """Equal, counting NaN as equal to NaN."""
    return (a == b) | ((a != a) & (b != b))


def _cone_tol(o) -> float:
    """The loosest precision that this output, and no other, depends on."""
    kinds = {d.name for n in topo([o]) for d in ({n.dtype} | (n.body.dtypes if n.body else set())) if d.kind == "float"}
    return max((TOL[k] for k in kinds), default=0.0)


def compare(got, want, j: int, o, tol: float | None, r: _Rounding) -> dict:
    """Count the elements of output `j` that are wrong, and those that rounding
    leaves undecided. `want` may be carried at a higher precision than `got`."""
    if o.dtype.kind != "float":
        same = got == want
        gap = np.where(got > want, got - want, want - got)  # unsigned words must not wrap
        d = {"abs": float(gap.max(initial=0)), "rel": float(not same.all()), "tol": 0.0, "wrong": int((~same).sum()), "undecided": 0}
        if same.all() or not any(x.kind == "float" for x in r.g.dtypes):
            return d
        b = r.bounds[j]
        # The interpreter at the same precision excuses only what rounding could do.
        left = ~same & ~((got == r.native[j]) & (b.e > 0))
        open_ = left & (b.e > 0) & (gap.astype(np.float64) <= b.e)
        return {**d, "wrong": int((left & ~open_).sum()), "undecided": int(open_.sum())}
    with np.errstate(all="ignore"):
        ref = want.astype(o.dtype.storage)  # past the top of its range, f32 says inf
        a, w = got.astype(np.float64), want.astype(np.float64)
        finite = np.isfinite(a) & np.isfinite(ref)
        err = np.where(finite, np.abs(a - w), np.where(_alike(got, ref), 0.0, np.inf))
        size = np.where(np.isfinite(ref), np.abs(w), 0.0)
        scale = float(size.max(initial=0.0))
        limit = _cone_tol(o) if tol is None else tol
        top = float(err.max(initial=0.0))
        d = {"abs": top, "rel": top / scale if scale and top else (float("inf") if top else 0.0), "tol": limit, "wrong": 0, "undecided": 0}
        if tol is not None:
            return {**d, "wrong": int((err > tol * scale).sum())}
        if not top:
            return d
        b = r.bounds[j]
        may = 2 * b.e * r.slack  # the referee rounds too
        # However small, an error that rounding cannot explain is a fault.
        left = (err > limit * size) | (finite & (err > may))
        if not left.any():
            return d
        # Relative error alone condemns a small difference of large numbers.
        native = r.native[j]
        left &= ~(finite & (err <= np.minimum(may, limit * scale)))
        fits = _alike(got, native) | (finite & np.isfinite(native) & (np.abs(a - native) <= limit * np.abs(native)))
        left &= ~(fits & np.where(finite, err <= may, ~np.isfinite(b.e)))
        if not left.any():
            return d
        seen = np.max([np.where(np.isfinite(x), np.abs(x.astype(np.float64) - w), 0.0) for x in (n[j] for n in r.nudged)], axis=0)
        noise = finite & (err <= may) & (b.tipped | (err <= NOISE * seen))
        # On the edge of overflow the two references themselves differ.
        edge = ~finite & ~_alike(ref, native) & ~(np.isfinite(ref) & np.isfinite(native))
        # So may two orders of the same sum: one overflows where another does not.
        order = ~finite & ~np.isfinite(a) & b.tipped & np.isinf(b.e)
        open_ = left & (noise | edge | order)
    return {**d, "wrong": int((left & ~open_).sum()), "undecided": int(open_.sum())}


def verify(w: Witness, via: str | None = None, tol: float | None = None, rounds: int = 2, seed: int = 0,
           on_disagree: str = "keep") -> Witness:
    """Run the same graph on an independent target and record what it said.

    The default referee is the numpy oracle, which shares no code with the
    kernel emitter. Exact carriers must match exactly. Reals are refereed in
    f64 and each element is held to what rounding can do to it; one that
    rounding alone could tip either way makes the check UNDECIDED. With `tol`,
    the error allowed is `tol` times the largest element of that output.

    A polynomial graph over GF(p) is also evaluated at `rounds` random points
    on both targets: were the target computing any other polynomial of no
    greater degree d, all of them would match with probability at most
    (d/p)^rounds. Neither side does this off the LAN, where runs cost money.
    The points come from `seed`, so a second call tries the same ones unless
    told otherwise. `on_disagree="reference"` returns the referee's value when they differ.
    """
    if on_disagree not in ("keep", "reference"):
        raise ValueError("on_disagree is 'keep' or 'reference'")
    if w.call is None:
        raise ValueError("this Witness cannot be re-run: verify the stage that computed it, before map or bind")
    rt, g, inputs, encoded, records, single, policy = w.call
    judge = parse_via(f"({via}, strict=true)" if via and "(" not in via and via != "auto" else via or "(oracle, strict=true)")
    ran_on = {r.target for r in records}
    if set(judge.targets) & ran_on:
        raise ValueError(f"{', '.join(sorted(ran_on))} cannot verify itself; name another target")
    judge = replace(judge, exclude=tuple(sorted(ran_on)), verify=None)
    b = rt.router.backends.get(judge.targets[0]) if judge.targets else None
    up = promote(g)
    real = any(d.kind == "float" for d in g.dtypes)
    use = up if real and b is not None and "fp64" in b.capabilities and b.refuses(up) is None else g
    want, by = rt.run_encoded(use, [x.astype(d.storage) for x, (d, _) in zip(inputs, use.inputs)], judge)
    slack = max((SLACK.get(p, 1.0) for r in (*records, *by) for p in r.precision.split("+")), default=1.0)
    rounding = _Rounding(g, inputs, slack)
    seen = [compare(x, y, j, o, tol, rounding) for j, (x, y, o) in enumerate(zip(encoded, want, g.outputs))]
    wrong, undecided = sum(s["wrong"] for s in seen), sum(s["undecided"] for s in seen)
    detail = {"by": "+".join(dict.fromkeys(r.label for r in by)), "referee_precision": use.precision,
              "max_abs_err": max(s["abs"] for s in seen), "max_rel_err": max(s["rel"] for s in seen), "tol": max(s["tol"] for s in seen)}
    if wrong:
        detail["wrong"] = wrong
    if undecided:
        detail["undecided"] = undecided
    ok, shown = not wrong, inputs
    if ok and not real and all(o.dtype.kind == "gf" for o in g.outputs) and (d := g.degree) and rounds:
        bad = _points(rt, g, d, policy, records, judge, by, rounds, seed, detail)
        ok, shown = bad is None, inputs if bad is None else bad
    status = "DISAGREE" if not ok else "UNDECIDED" if undecided else "AGREE"
    if status == "AGREE" and "cpu-numpy" in {r.label for r in records} & {r.label for r in by}:
        status, detail["note"] = "UNDECIDED", "both answers came from the same numpy interpreter"
    ev = Evidence("cross-check", status, detail, tuple(r.id for r in records))
    value = w.value
    if not ok:
        # Only the oracle can say which of the two is wrong. If several targets
        # shared the work, each is tried alone on its own part.
        guilty = set()
        if {r.target for r in by} == {"oracle"}:
            one = len(ran_on) == 1
            guilty = {(r.stage, r.target) for r in records} if one else _culprits(rt, g, shown, records, policy, tol)
        bad = {t for _, t in guilty}
        said = []
        for r in records:
            if (r.stage, r.target) in guilty or not bad:
                said.append(rt.jit.quarantine(r.stage, r.target, detail["by"], bool(guilty), g.hash))
        detail["quarantine"] = "; ".join(dict.fromkeys(said))
        if on_disagree == "reference":
            outs = [o.dtype.decode(np.asarray(v).astype(o.dtype.storage)) for v, o in zip(want, g.outputs)]
            value, detail["value_from"] = (outs[0] if single else tuple(outs)), "referee"
    return Witness(value, w.provenance, (*w.evidence, ev), w.call)


def _points(rt, g, degree, policy, records, judge, by, rounds, seed, detail) -> list | None:
    """The first random point at which the two targets differ, or None."""
    primes = {o.dtype.param for o in g.outputs}
    shard_targets = tuple(r.target for r in records if dict(r.counters).get("shard"))
    if (len(records) != 1 and not shard_targets and not policy.cluster) or len(primes) != 1:
        return None
    away = [r.target for r in (*records, *by) if (t := rt.router.backends.get(r.target)) and t.off_lan]
    if away:
        detail["points_skipped"] = f"more runs on {away[0]} would go past the budget given for one"
        return None
    if policy.cluster:
        same = replace(policy, targets=tuple(dict.fromkeys(r.target for r in records)), verify=None)
    elif len(shard_targets) >= 2:
        same = replace(policy, targets=shard_targets, strict=True, pipeline=False, shard=True, verify=None)
    else:
        same = replace(policy, targets=(records[0].target,), strict=True, pipeline=False, shard=False, verify=None)
    try:
        for k in range(rounds):
            x = vectors(g, seed + 1 + k)
            a, _ = rt.run_encoded(g, x, same)
            c, _ = rt.run_encoded(g, x, judge)
            if not all(np.array_equal(s, t) for s, t in zip(a, c)):
                detail["wrong_at_point"] = k
                return x
    except (BackendError, RoutingError) as e:
        detail["points_skipped"] = str(e)[:300]
        return None
    detail.update(degree=degree, points=rounds, false_agree_bound=min(1.0, degree / primes.pop()) ** rounds)
    return None


def _pieces(rt, g, inputs, records, policy):
    """(stage graph, its inputs) for every part of the program that `records` ran."""
    if policy.pipeline:
        env = {f"in{i}": x for i, x in enumerate(inputs)}
        for r in records:
            if (st := rt.stages.get(r.stage)) is None or any(w not in env for w in st.takes):
                return
            xs = [env[w] for w in st.takes]
            yield st.graph, xs
            env.update(zip(st.gives, evaluate(st.graph, xs)))  # the next stage starts from the right values
        return
    stages = {r.stage for r in records}
    if g.hash in stages:
        yield g, inputs
    if (spec := rt._spec(g, policy.opt("axis"))) is None:
        return
    if spec.invariant_graph is not None and spec.invariant_graph.hash in stages:
        yield spec.invariant_graph, [inputs[i] for i in spec.invariant_inputs]
    part = lambda a, b: (spec.graph_for(b - a), [bd.slice_array(inputs, a, b) for bd in spec.bindings])  # noqa: E731
    if policy.cluster:
        N, width = spec.extent, rt.cluster.width(spec, policy)
        tail = N - (math.ceil(N / width) - 1) * width
        if spec.graph_for(tail).hash in stages:
            yield part(N - tail, N)
        for w in (n * width for n in BLOCKS):
            if w <= N and spec.graph_for(w).hash in stages:
                for at in range(0, N - w + 1, w):
                    yield part(at, at + w)
    else:
        for r in records:
            if m := re.search(r"\[(\d+):(\d+)\]", str(dict(r.counters).get("shard", ""))):
                yield part(int(m[1]), int(m[2]))


def _culprits(rt, g, inputs, records, policy, tol) -> set[tuple[str, str]]:
    """The (stage, target) pairs that are wrong when run alone beside the oracle.
    A fault that does not show again is not pinned on anyone."""
    ran: dict[str, set[str]] = {}
    for r in records:
        b = rt.router.backends.get(r.target)
        if b is not None and not b.off_lan and r.target != "oracle":  # a rented machine is not run again
            ran.setdefault(r.stage, set()).add(r.target)
    precision = {(r.stage, r.target): r.precision for r in records}
    found: set[tuple[str, str]] = set()
    alone = replace(policy, strict=True, pipeline=False, shard=False, cluster=False, verify=None)
    for sg, xs in _pieces(rt, g, inputs, records, policy):
        todo = [t for t in sorted(ran.get(sg.hash, ())) if (sg.hash, t) not in found]
        if not todo:
            continue
        up = promote(sg) if any(d.kind == "float" for d in sg.dtypes) else sg
        want = evaluate(up, [x.astype(d.storage) for x, (d, _) in zip(xs, up.inputs)])
        for t in todo:
            if (sg.hash, t) in rt.jit.wrong:  # known from an earlier check
                found.add((sg.hash, t))
                continue
            try:
                got, _ = rt._stage(Placement(whole(sg), rt.router.backends[t], []), xs, replace(alone, targets=(t,)), ())
            except (BackendError, RoutingError):
                continue
            slack = max(SLACK.get(p, 1.0) for p in precision[sg.hash, t].split("+"))
            rounding = _Rounding(sg, xs, slack)
            if any(compare(x, y, j, o, tol, rounding)["wrong"] for j, (x, y, o) in enumerate(zip(got, want, sg.outputs))):
                found.add((sg.hash, t))
    return found


__all__ = ["verify", "compare"]
