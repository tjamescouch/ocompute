"""Where each stage runs: `via` policies, admission, and automatic placement."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

from .backends.base import Backend, Telemetry
from .ir import Graph, IRError, Stage, f64, partition


class RoutingError(RuntimeError):
    """No target may run this under the policy. Says what each one lacked."""


class OffLanError(RoutingError):
    """The policy would send data off the local network without permission."""


@dataclass(frozen=True)
class Policy:
    targets: tuple[str, ...] = ()  # empty: automatic
    pipeline: bool = False  # split the graph across `targets`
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
    `(fpga, verify=metal, strict=true)` | `pipeline(metal, cpu)`"""
    if isinstance(text, Policy):
        return text
    s = (text or "auto").strip().removeprefix("via ").strip()
    m = re.fullmatch(r"([\w.-]*)\s*(?:\(([^()]*)\))?", s)
    if not m or not (m[1] or m[2]):
        raise IRError(f"cannot read the via policy {text!r}")
    head, parts = m[1], [p.strip() for p in (m[2] or "").split(",") if p.strip()]
    names = [p for p in parts if "=" not in p]
    opts = {k.strip(): _value(v.strip()) for k, v in (p.split("=", 1) for p in parts if "=" in p)}
    if head and head != "pipeline":
        if names:
            raise IRError(f"via {head}: options are key=value, got {names[0]!r}")
        names = [head]
    if not names or (head == "pipeline" and len(names) < 2) or (not head and len(names) != 1):
        raise IRError(f"cannot read the via policy {text!r}")
    for flag in ("strict", "downcast"):
        if not isinstance(opts.get(flag, False), bool):
            raise IRError(f"via: {flag} is true or false")
    if not isinstance(opts.get("verify", ""), str):
        raise IRError("via: verify names a target")
    p = Policy(tuple(n for n in names if n != "auto"), head == "pipeline", verify=opts.pop("verify", None),
               strict=opts.pop("strict", False), downcast=opts.pop("downcast", False),
               budget=opts.pop("budget", None), queue_s=float(opts.pop("queue", 5.0)))
    return replace(p, options=tuple(sorted(opts.items())))


@dataclass
class Placement:
    stage: Stage
    target: Backend
    fallbacks: list[Backend]
    notes: list[str] = field(default_factory=list)


@dataclass
class ExecutionPlan:
    placements: list[Placement]


@dataclass
class Limits:
    """Admission thresholds for this machine."""

    max_load: float = 1.5  # run queue per core
    min_free_mem: int = 1 << 30
    min_free_disk: int = 512 << 20


class Router:
    def __init__(self, backends: dict[str, Backend], limits: Limits | None = None):
        self.backends, self.limits = backends, limits or Limits()

    def unhealthy(self, b: Backend, t: Telemetry, g: Graph) -> str | None:
        L = self.limits
        if t.throttled:
            return "thermally throttled"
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
        end = time.monotonic() + p.queue_s
        waited = False
        while True:
            can, why = self.candidates(g, p)
            if not can:
                raise RoutingError("no target can run this stage:\n  " + "\n  ".join(why))
            well, busy = [], []
            for b, t in can:
                (busy if (no := self.unhealthy(b, t, g)) else well).append(b)
                if no:
                    why.append(f"{b.name}: {no}")
            if well or time.monotonic() >= end:
                break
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

    def route(self, g: Graph, p: Policy) -> ExecutionPlan:
        if not p.pipeline:
            return ExecutionPlan([self.place(whole(g), p)])
        speed = []
        for name in p.targets:
            if name not in self.backends:
                raise RoutingError(f"via {name}: no such target; have {', '.join(sorted(self.backends))}")
            speed.append(self.backends[name].ops_per_s)
        # An even split unless told otherwise: the point of naming a pipeline.
        stages = partition(g, speed if p.opt("weights") == "speed" else [1.0] * len(speed))
        plan = ExecutionPlan([self.place(s, replace(p, targets=(t,), pipeline=False)) for s, t in zip(stages, p.targets)])
        if len(stages) < len(p.targets):
            plan.placements[0].notes.append(f"the graph splits into only {len(stages)} stage(s); unused: {', '.join(p.targets[len(stages):])}")
        return plan


def whole(g: Graph) -> Stage:
    return Stage(g, tuple(f"in{i}" for i in range(len(g.inputs))), tuple(f"out{i}" for i in range(len(g.outputs))))
