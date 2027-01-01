"""Where each stage runs: `via` policies, admission, and automatic placement."""
from __future__ import annotations

import collections
import re
import time
from dataclasses import dataclass, field, replace

from .backends.base import Backend, Telemetry
from .ir import Graph, IRError, ShardSpec, Stage, analyze_shards, f64, partition


class RoutingError(RuntimeError):
    """No target may run this under the policy. Says what each one lacked."""


class TooHotError(RoutingError):
    """Every machine that could run this is too hot, and stayed so."""

    retryable = True


class OffLanError(RoutingError):
    """The policy would send data off the local network without permission."""


@dataclass(frozen=True)
class Policy:
    targets: tuple[str, ...] = ()  # empty: automatic
    pipeline: bool = False  # split the graph stages across `targets`
    shard: bool = False  # split an independent data/reduction axis across `targets`
    cluster: bool = False  # tiles of that axis, pulled by `targets`, or by every healthy one
    options: tuple = ()
    verify: str | None = None
    strict: bool = False  # never fall back
    downcast: bool = False  # f64 may run at lower precision
    budget: float | None = None  # units, for off-LAN targets
    queue_s: float = 5.0
    exclude: tuple[str, ...] = ()  # never these, not even as a fallback

    def opt(self, k, default=None):
        return dict(self.options).get(k, default)


def _value(s: str):
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return s


def parse_via(text: "str | Policy | None") -> Policy:
    """`auto` | `metal` | `browser-ring(peers=4)` | `colab(budget=2)` |
    `(fpga, verify=metal, strict=true)` | `pipeline(metal, cpu)` | `shard(metal, cpu)` |
    `cluster` | `cluster(metal, lan-studio, tile=64)`"""
    if isinstance(text, Policy):
        return text
    s = (text or "auto").strip().removeprefix("via ").strip()
    m = re.fullmatch(r"([\w.-]*)\s*(?:\(([^()]*)\))?", s)
    if not m or not (m[1] or m[2]):
        raise IRError(f"cannot read the via policy {text!r}")
    head, parts = m[1], [p.strip() for p in (m[2] or "").split(",") if p.strip()]
    names = [p for p in parts if "=" not in p]
    opts = {k.strip(): _value(v.strip()) for k, v in (p.split("=", 1) for p in parts if "=" in p)}
    if head and head not in ("pipeline", "shard", "cluster"):
        if names:
            raise IRError(f"via {head}: options are key=value, got {names[0]!r}")
        names = [head]
    if head == "shard" and "k" in opts:
        k = opts.pop("k")
        if len(names) != 1 or not isinstance(k, int) or isinstance(k, bool) or k < 2:
            raise IRError(f"via shard: k must be an integer >= 2 repeating one target, got {k!r}")
        names = names * k
    if head == "cluster":
        if bad := set(opts) - {"tile", "axis", "verify", "strict", "downcast", "queue", "heat_wait"}:
            raise IRError(f"via cluster: no such option {', '.join(sorted(bad))}")
        t = opts.get("tile", 1)
        if not isinstance(t, int) or isinstance(t, bool) or t < 1:
            raise IRError(f"via cluster: tile must be an integer >= 1, got {t!r}")
        if len(set(names)) != len(names) or "auto" in names:
            raise IRError("via cluster: name each target once, or none to use every healthy one")
    elif not names or (head in ("pipeline", "shard") and len(names) < 2) or (not head and len(names) != 1):
        raise IRError(f"cannot read the via policy {text!r}")
    for flag in ("strict", "downcast"):
        if not isinstance(opts.get(flag, False), bool):
            raise IRError(f"via: {flag} is true or false")
    if not isinstance(opts.get("verify", ""), str):
        raise IRError("via: verify names a target")
    if "weights" in opts and opts["weights"] not in ("even", "speed", "memory"):
        raise IRError(f"via: weights must be even, speed, or memory, got {opts['weights']!r}")
    if "axis" in opts and (not isinstance(opts["axis"], int) or isinstance(opts["axis"], bool)):
        raise IRError(f"via: axis must be an integer, got {opts['axis']!r}")
    if isinstance(h := opts.get("heat_wait", 0), bool) or not isinstance(h, (int, float)) or not h >= 0:
        raise IRError(f"via: heat_wait is a number of seconds, got {h!r}")
    p = Policy(tuple(n for n in names if n != "auto"), head == "pipeline", head == "shard", head == "cluster",
               verify=opts.pop("verify", None), strict=opts.pop("strict", False), downcast=opts.pop("downcast", False),
               budget=opts.pop("budget", None), queue_s=float(opts.pop("queue", 5.0)))
    return replace(p, options=tuple(sorted(opts.items())))


@dataclass
class Placement:
    stage: Stage
    target: Backend
    fallbacks: list[Backend]
    notes: list[str] = field(default_factory=list)


@dataclass
class ShardSlice:
    start: int
    stop: int
    placement: Placement


@dataclass
class ExecutionPlan:
    placements: list[Placement]
    shard_spec: ShardSpec | None = None
    shards: list[ShardSlice] = field(default_factory=list)
    invariant_placement: Placement | None = None


@dataclass
class Limits:
    """Admission thresholds for this machine."""

    max_load: float = 1.5  # run queue per core
    min_free_mem: int = 1 << 30
    min_free_disk: int = 512 << 20


class Router:
    def __init__(self, backends: dict[str, Backend], limits: Limits | None = None):
        self.backends, self.limits = backends, limits or Limits()
        self._specs: collections.OrderedDict[tuple, tuple[ShardSpec | None]] = collections.OrderedDict()

    def spec(self, g: Graph, axis: int | None) -> ShardSpec | None:
        """How `g` splits along an axis, worked out once."""
        got = self._specs.get((g.hash, axis))
        if got is None:
            got = self._specs[g.hash, axis] = (analyze_shards(g, axis=axis),)
            while len(self._specs) > 64:
                self._specs.popitem(last=False)
        return got[0]

    def unhealthy(self, b: Backend, t: Telemetry, g: Graph) -> str | None:
        L = self.limits
        if t.throttled:
            return f"too hot ({t.heat_source})" if t.heat_source else "thermally throttled"
        if t.load > L.max_load:
            return f"load {t.load:.2f} per core is over {L.max_load}"
        if t.mem_free - g.bytes < L.min_free_mem:
            return f"needs {g.bytes >> 20} MiB with {t.mem_free >> 20} MiB free"
        if t.disk_free < L.min_free_disk:
            return f"only {t.disk_free >> 20} MiB of disk free"
        return None

    def forbids(self, b: Backend, g: Graph, p: Policy) -> str | None:
        """Hard rules: capability, precision, and the network boundary."""
        named = b.name in p.targets
        if b.off_lan and not (named and p.budget is not None):
            return "off-LAN: name it in `via` and give a budget"
        if why := b.refuses(g):
            return why
        if f64 in g.dtypes and "fp64" not in b.capabilities and not (p.downcast or named):
            return "no hardware f64 (say downcast=true to accept less)"
        return None

    def candidates(self, g: Graph, p: Policy) -> tuple[list[tuple[Backend, Telemetry]], list[str]]:
        """Named targets in order, then automatic ones by estimated time."""
        why, named = [], []
        for name in p.targets:
            b = self.backends.get(name)
            if b is None:
                raise RoutingError(f"via {name}: no such target; have {', '.join(sorted(self.backends))}")
            if b.off_lan and p.budget is None:
                raise OffLanError(f"via {name} sends data off the local network; give it a cap, as in {name}(budget=1)")
            named.append(b)
        rest = [] if p.strict and named else sorted(
            (b for b in self.backends.values() if b not in named and b.name not in p.exclude and (b.auto or (p.downcast and b.name == "metal-df64")) and not b.off_lan),
            key=lambda b: b.estimate(g))
        out = []
        why += [f"{n}: may not be used here" for n in p.exclude]
        for b in [*named, *rest]:
            if no := self.forbids(b, g, p):
                why.append(f"{b.name}: {no}")
                continue
            t = b.probe()
            if not t.available:
                why.append(f"{b.name}: {t.reason}")
                continue
            out.append((b, t))
        return out, why

    def place(self, stage: Stage, p: Policy) -> Placement:
        g = stage.graph
        start = time.monotonic()
        end, cool_by = start + p.queue_s, start + float(p.opt("heat_wait", 600.0))
        waited, seen_hot = False, set()
        while True:
            can, why = self.candidates(g, p)
            if not can:
                raise RoutingError("no target can run this stage:\n  " + "\n  ".join(why))
            well, busy = [], []
            for b, t in can:
                # Hot is not merely busy: nothing runs there until it is calm again.
                if t.throttled or (b.name in seen_hot and t.heat):
                    seen_hot.add(b.name)
                    why.append(f"{b.name}: {self.unhealthy(b, t, g) if t.throttled else 'still cooling'}")
                    continue
                (busy if (no := self.unhealthy(b, t, g)) else well).append(b)
                if no:
                    why.append(f"{b.name}: {no}")
            now = time.monotonic()
            if well or (busy and now >= end):
                break
            if not busy and now >= cool_by:
                raise TooHotError(f"every target that can run this stage is too hot, and none cooled in {now - start:.3g} s:\n  " + "\n  ".join(why))
            waited = True
            time.sleep(0.25)
        notes = ["waited for a healthy target"] if waited else []
        if not well:
            notes.append("every target was over its limits; ran anyway after queueing: " + "; ".join(why))
        order = well + busy
        first = p.targets[0] if p.targets else None
        if first and order[0].name != first:
            notes.append(f"asked for {first}, ran elsewhere: " + "; ".join(w for w in why if w.startswith(first + ":")))
        return Placement(stage, order[0], order[1:], notes)

    def _named(self, p: Policy) -> list[Backend]:
        targets: list[Backend] = []
        for name in p.targets:
            b = self.backends.get(name)
            if b is None:
                raise RoutingError(f"via {name}: no such target; have {', '.join(sorted(self.backends))}")
            if b.off_lan and p.budget is None:
                raise OffLanError(f"via {name} sends data off the local network; give it a cap, as in {name}(budget=1)")
            targets.append(b)
        return targets

    def cluster_targets(self, p: Policy) -> list[Backend]:
        """Who may take tiles: those named, or every automatic target on this network."""
        if not p.targets:
            found = [b for b in self.backends.values() if b.auto and not b.off_lan and b.name not in p.exclude]
            if any(b.local and "remote" in b.capabilities for b in found):
                found = [b for b in found if b.name != "cpu"]  # workers on this machine already have its cores
            return found
        for name in p.targets:
            if (b := self.backends.get(name)) and b.off_lan:
                raise OffLanError(f"via cluster: {name} is off the local network, and a budget covers one run, not many leases; use {name}(budget=...)")
        return self._named(p)

    def _route_shards(self, g: Graph, p: Policy) -> ExecutionPlan:
        targets = self._named(p)
        spec = self.spec(g, p.opt("axis"))
        if spec is None:
            if p.strict:
                raise IRError("cannot shard this graph: no independent axis of length at least 2")
            pl = self.place(whole(g), replace(p, shard=False))
            pl.notes.insert(0, "no independent axis to shard; ran whole")
            return ExecutionPlan([pl])

        N = spec.extent
        active, unused = targets[:N], targets[N:]
        K = len(active)
        b1 = spec.graph_for(1).bytes
        b2 = spec.graph_for(min(2, N)).bytes
        per_elem = max(0, b2 - b1)
        base_bytes = b1 - per_elem

        tels = [b.probe() for b in active]
        caps: list[int] = []
        for t in tels:
            if not t.available:
                caps.append(0)
            else:
                headroom = max(0, t.mem_free - self.limits.min_free_mem)
                if headroom < base_bytes:
                    caps.append(0)
                elif per_elem == 0:
                    caps.append(N)
                else:
                    caps.append(min(N, (headroom - base_bytes) // per_elem))

        wmode = p.opt("weights", "even")
        if wmode == "speed":
            w = [max(float(b.ops_per_s), 1.0) for b in active]
        elif wmode == "memory":
            w = [float(max((t.mem_free - self.limits.min_free_mem) - base_bytes, 1)) if t.available else 1.0 for t in tels]
        else:
            w = [1.0] * K

        rem = N - K
        total_w = sum(w) or 1.0
        raw = [rem * wi / total_w for wi in w]
        counts = [1 + int(r) for r in raw]
        short = N - sum(counts)
        for idx in sorted(range(K), key=lambda i: (raw[i] - int(raw[i]), w[i]), reverse=True)[:short]:
            counts[idx] += 1

        cap_notes: dict[int, str] = {}
        if per_elem > 0:
            for _ in range(K):
                excess = 0
                for i in range(K):
                    if 1 <= caps[i] < counts[i]:
                        room = sum(max(0, caps[j] - counts[j]) for j in range(K) if j != i and caps[j] >= 1)
                        give = min(counts[i] - caps[i], room)
                        if give > 0:
                            counts[i] -= give
                            excess += give
                            cap_notes[i] = f"capped {active[i].name} shard to {counts[i]}/{N} elements for memory headroom"
                if not excess:
                    break
                receivers = [j for j in range(K) if caps[j] > counts[j]]
                while excess > 0 and receivers:
                    j = max(receivers, key=lambda r: caps[r] - counts[r])
                    counts[j] += 1
                    excess -= 1
                    if counts[j] >= caps[j]:
                        receivers.remove(j)

        shards: list[ShardSlice] = []
        placements: list[Placement] = []
        pos = 0
        for i, (b, cnt) in enumerate(zip(active, counts)):
            start, stop = pos, pos + cnt
            pos = stop
            sg = spec.graph_for(cnt)
            st = Stage(sg, tuple(f"s{i}_in{j}" for j in range(len(sg.inputs))), tuple(f"s{i}_out{j}" for j in range(len(sg.outputs))))
            pl = self.place(st, replace(p, targets=(b.name,), pipeline=False, shard=False))
            if i in cap_notes:
                pl.notes.insert(0, cap_notes[i])
            if i == 0 and unused:
                pl.notes.insert(0, f"axis of length {N} splits into only {N} shard(s); unused: {', '.join(u.name for u in unused)}")
            shards.append(ShardSlice(start, stop, pl))
            placements.append(pl)

        inv_pl: Placement | None = None
        if spec.invariant_graph is not None:
            inv_pl = self.place(whole(spec.invariant_graph), replace(p, targets=(active[0].name,), pipeline=False, shard=False))
            placements.append(inv_pl)
        return ExecutionPlan(placements, shard_spec=spec, shards=shards, invariant_placement=inv_pl)

    def route(self, g: Graph, p: Policy) -> ExecutionPlan:
        if p.shard:
            return self._route_shards(g, p)
        if not p.pipeline:
            return ExecutionPlan([self.place(whole(g), p)])
        targets = self._named(p)
        wmode = p.opt("weights", "even")
        if wmode == "speed":
            weights = [float(b.ops_per_s) for b in targets]
        elif wmode == "memory":
            weights = [float(max(b.probe().mem_free - self.limits.min_free_mem, 1)) for b in targets]
        else:
            # An even split unless told otherwise: the point of naming a pipeline.
            weights = [1.0] * len(targets)
        stages = partition(g, weights)
        plan = ExecutionPlan([self.place(s, replace(p, targets=(t,), pipeline=False)) for s, t in zip(stages, p.targets)])
        if len(stages) < len(p.targets):
            plan.placements[0].notes.append(f"the graph splits into only {len(stages)} stage(s); unused: {', '.join(p.targets[len(stages):])}")
        return plan


def whole(g: Graph) -> Stage:
    return Stage(g, tuple([f"in{i}" for i in range(len(g.inputs))]), tuple([f"out{i}" for i in range(len(g.outputs))]))
