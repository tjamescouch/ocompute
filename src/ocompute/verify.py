"""Cross-hardware verification: a second opinion on a Witness."""
from __future__ import annotations

import numpy as np

from .ir import f64, promote
from .jit import vectors
from .router import parse_via
from .witness import Evidence, Witness

TOL = {"f16": 2e-2, "f32": 1e-4, "f64": 1e-9}


def discrepancy(got, want) -> tuple[float, float]:
    """Largest absolute error, and largest relative to max(1, |reference|)."""
    a, b = np.asarray(got, np.float64), np.asarray(want, np.float64)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    with np.errstate(all="ignore"):
        err = np.where(same, 0.0, np.abs(a - b))
        err = np.where(np.isnan(err), np.inf, err)
        rel = np.where(same, 0.0, err / np.maximum(1.0, np.abs(b)))
    rel = np.where(np.isnan(rel), np.inf, rel)
    return float(err.max(initial=0.0)), float(rel.max(initial=0.0))


def verify(w: Witness, via: str | None = None, tol: float | None = None, rounds: int = 2, seed: int = 0,
           on_disagree: str = "keep") -> Witness:
    """Run the same graph on an independent target and record what it said.

    The default referee is the numpy oracle, which shares no code with the
    kernel emitter. Real carriers are refereed in f64. A polynomial graph over
    GF(p) is also evaluated at `rounds` random points on both targets: were
    the target computing any other polynomial of no greater degree d, all of
    them would match with probability at most (d/p)^rounds.
    `on_disagree="reference"` returns the referee's value when they differ.
    """
    if on_disagree not in ("keep", "reference"):
        raise ValueError("on_disagree is 'keep' or 'reference'")
    if w.call is None:
        raise ValueError("this Witness cannot be re-run: verify the stage that computed it, before map or bind")
    rt, g, inputs, encoded, records, single = w.call
    ref_policy = parse_via(f"({via}, strict=true)" if via and "(" not in via else via or "(oracle, strict=true)")
    ran_on = {r.target for r in records}
    if set(ref_policy.targets) & ran_on:
        raise ValueError(f"{', '.join(ran_on)} cannot verify itself; name another target")
    b = rt.router.backends.get(ref_policy.targets[0]) if ref_policy.targets else None
    up = promote(g)
    real = any(d.kind == "float" for d in g.dtypes)
    use = up if real and b is not None and "fp64" in b.capabilities and b.refuses(up) is None else g
    enc = lambda xs: [x.astype(d.storage) for x, (d, _) in zip(xs, use.inputs)]  # noqa: E731
    want, ref_records = rt.run_encoded(use, enc(inputs), ref_policy)
    worst = worst_rel = 0.0
    limit = tol if tol is not None else (max(TOL[d.name] for d in g.dtypes if d.kind == "float") if real else 0.0)
    ok = True
    for x, y, o in zip(encoded, want, g.outputs):
        e, r = discrepancy(x, y)
        worst, worst_rel = max(worst, e), max(worst_rel, r)
        ok &= r <= (limit if o.dtype.kind == "float" else 0.0)
    detail = {"by": "+".join(dict.fromkeys(r.label for r in ref_records)), "referee_precision": use.precision,
              "max_abs_err": worst, "max_rel_err": worst_rel, "tol": limit}
    if not real and all(o.dtype.kind == "gf" for o in g.outputs) and (d := g.degree) and rounds:
        primes = {o.dtype.param for o in g.outputs}
        same = parse_via(f"({records[0].target}, strict=true)") if len(ran_on) == 1 else None
        if same and len(primes) == 1:
            p = primes.pop()
            for k in range(rounds):
                x = vectors(g, seed + 1 + k)
                a, _ = rt.run_encoded(g, x, same)
                c, _ = rt.run_encoded(g, x, ref_policy)
                ok &= all(np.array_equal(s, t) for s, t in zip(a, c))
            detail.update(degree=d, points=rounds, false_agree_bound=min(1.0, d / p) ** rounds)
    ev = Evidence("cross-check", "AGREE" if ok else "DISAGREE", detail, tuple(r.id for r in records))
    value = w.value
    if not ok:
        for r in records:
            if (t := rt.router.backends.get(r.target)) and (msg := rt.jit.quarantine(g, t)):
                detail["quarantine"] = msg
        if on_disagree == "reference":
            outs = [o.dtype.decode(np.asarray(v).astype(o.dtype.storage)) for v, o in zip(want, g.outputs)]
            value, detail["value_from"] = (outs[0] if single else tuple(outs)), "referee"
    return Witness(value, w.provenance, (*w.evidence, ev), w.call)


__all__ = ["verify", "discrepancy", "f64"]
