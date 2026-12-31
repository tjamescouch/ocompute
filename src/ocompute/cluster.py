"""`via cluster`: every machine at hand, used as if it were one.

A job is cut by its own size, never by who is here, so the pieces and the order
they are folded in are the same on any cluster. Members then pull pieces as they
finish, so a fast one does more, a lost one's piece moves on, and a hot one rests.
"""
from __future__ import annotations

import platform
import sys
import threading
import time
from dataclasses import dataclass, field, replace

from .backends.base import Backend, BackendError, Telemetry, math_library
from .backends.remote import RemoteBackend
from .ir import Graph, IRError, ShardSpec, analyze_shards
from .router import ExecutionPlan, Placement, Policy, RoutingError, ShardSlice, TooHotError, whole
from .thermal import governor

PIECES, MIN_OPS = 32, 50_000_000  # a smaller piece costs more to send than to run
MOST_PIECES, MAX_OPS = 256, 10_000_000_000  # a longer piece is slow to yield to heat
FRESH_S = 5.0  # how long a probe is believed
LOST_S = 30.0  # then a lost member is asked again
HOPELESS = 10  # a member this many times slower at one piece than another at the whole job is not used
ALONE = 0.8  # with this share of the speed, the best member does better without help
TICK_S = 0.05  # heat and rest change without telling anyone


def cut(g: Graph) -> tuple[ShardSpec, list[tuple[int, int]]] | None:
    """Where to cut, from the program alone. None: run it whole."""
    n = max(min(PIECES, g.ops // MIN_OPS), min(MOST_PIECES, g.ops // MAX_OPS))
    if n < 2 or (spec := analyze_shards(g)) is None:
        return None
    w = -(-spec.extent // min(n, spec.extent))  # equal widths, so all but the last share a compile
    return spec, [(a, min(a + w, spec.extent)) for a in range(0, spec.extent, w)]


def numeric_class(b: Backend) -> str:
    """Members of one class give the same bits for reals: one engine, one kind of
    processor, one math library. Anything unsure of that is a class of its own."""
    if isinstance(b, RemoteBackend):
        n = b.numeric
        if b.target == "cpu" and n.get("libc"):
            return f"{n['engines']['cpu']} {n['arch']} {n['os']} {n['libc']}"
        return b.name
    libc = math_library()
    return f"{b.label} {platform.machine()} {sys.platform} {libc}" if b.name == "cpu" and libc else b.name


@dataclass
class _Member:
    """What is known of one backend, whichever job learned it."""

    b: Backend
    idle: bool = True
    tel: Telemetry | None = None
    seen: float = 0.0
    asking: bool = False
    lost_until: float = 0.0
    lost: str = ""


@dataclass
class _Job:
    g: Graph
    waiting: int
    pool: list[str]
    began: float
    why: dict[str, str]  # members ruled out for the whole job
    crowded: bool = False  # every member stayed over its limits, so they are used anyway
    hot_since: float | None = None
    error: BaseException | None = None
    notes: tuple[str, ...] = ()


@dataclass
class Piece(Placement):
    """A placement whose target is chosen only when a member is free."""

    job: _Job = None
    width: int = 1
    barred: dict[str, str] = field(default_factory=dict)
    prefer: str = ""  # the member to wait for, unless it is hot or lost
    returned: int = 0  # times a member handed it back to cool down


class Cluster:
    """The scheduler of one Runtime. Its jobs share the members and what is known of them."""

    def __init__(self, rt):
        self.rt = rt
        self.cv = threading.Condition()
        self.members: dict[str, _Member] = {}
        self.unable: dict[tuple[str, str], str] = {}  # (job, member) -> why it cannot run that program
        self.pace: dict[tuple[str, str], float] = {}  # (job, member) -> seconds per unit of width

    # -- one job

    def run(self, g: Graph, inputs, p: Policy, parents=()):
        job = self._open(g, p)
        c = cut(g)
        width = 1 if c is None else c[0].extent
        alone = c is not None and all(d.exact for d in g.dtypes) and self._alone(job, width)
        if alone:
            c = None  # reals are always cut, so that their bits do not hang on who is here
        if c is None:
            job.waiting = 1
            pl = self._piece(job, g, width)
            pl.prefer = alone or ""
            outs, rec = self.rt._stage(pl, inputs, p, parents)
            return outs, (rec,)
        spec, cuts = c
        shards = [ShardSlice(a, z, self._piece(job, spec.graph_for(z - a), z - a)) for a, z in cuts]
        inv = None if spec.invariant_graph is None else self._piece(job, spec.invariant_graph, 0)
        job.waiting = len(shards) + (inv is not None)
        return self.rt._run_sharded(g, ExecutionPlan([], spec, shards, inv), inputs, p, parents)

    @staticmethod
    def _piece(job, g, width=1) -> Piece:
        return Piece(whole(g), None, [], list(job.notes), job, width)

    def _cannot(self, g: Graph, b: Backend) -> str | None:
        with self.cv:
            m = self.members.get(b.name)
            return self.unable.get((g.hash, b.name)) if m and m.b is b else None

    def _open(self, g: Graph, p: Policy) -> _Job:
        r = self.rt.router
        spare = {p.verify and p.verify.partition("(")[0].strip()} | set(p.exclude)  # a referee may not run what it judges
        why = {}
        for n, b in list(r.backends.items()):
            if n in spare:
                why[n] = "kept out, as the referee or by the policy"
            elif b.auto and not b.off_lan and (no := r.forbids(b, g, p) or self._cannot(g, b)):
                why[n] = no
        with self.cv:
            pool = [n for n, b in r.backends.items() if b.auto and not b.off_lan and n not in why]
            for n in pool:
                if n not in self.members or self.members[n].b is not r.backends[n]:
                    self.members[n] = _Member(r.backends[n])
            now = time.monotonic()
            if all(self.members[n].lost_until > now for n in pool):
                for n in pool:  # nobody is left, so asking again can only help
                    self.members[n].lost_until = self.members[n].seen = 0.0
            job = _Job(g, 0, pool, now, why)
            self._refresh(job)
            if p.opt("repeatable", False) and any(d.kind == "float" for d in g.dtypes):
                self._one_class(job)
        return job

    def _one_class(self, job: _Job):
        """Keep to the class with the most rated speed. Rated, not measured, so
        that the choice is the same next time."""
        while any(self.members[n].asking for n in job.pool):
            self.cv.wait()
        classes: dict[str, list[str]] = {}
        for n in job.pool:
            m = self.members[n]
            if m.tel and m.tel.available:
                classes.setdefault(numeric_class(m.b), []).append(n)
        if classes:
            best = max(sorted(classes), key=lambda c: sum(1 / max(self.members[n].b.estimate(job.g), 1e-12) for n in classes[c]))
            job.why.update({n: f"not in the numeric class {best}" for n in job.pool if n not in classes[best]})
            job.pool = classes[best]
            job.notes = (f"repeatable: ran only on numeric class {best}",)

    # -- members. The lock is held in all of these.

    def _refresh(self, job: _Job):
        """Ask idle members how they are, without waiting for any."""
        now = time.monotonic()
        for n in job.pool:
            m = self.members[n]
            if m.idle and not m.asking and m.lost_until <= now and (m.tel is None or now - m.seen > FRESH_S):
                m.asking = True
                threading.Thread(target=self._ask, args=(m,), daemon=True, name=f"ocompute-probe-{n}").start()

    def _ask(self, m: _Member):
        try:
            t = m.b.probe()
        except Exception as e:  # a broken driver is a member that is not here
            t = Telemetry(False, f"{type(e).__name__}: {e}"[:300])
        with self.cv:
            m.tel, m.seen, m.asking = t, time.monotonic(), False
            if not t.available:
                m.lost, m.lost_until = t.reason, m.seen + LOST_S
            self.cv.notify_all()

    def _governor(self, m: _Member):
        b = m.b
        return governor(b.host, b.heat)

    def _expect(self, job: _Job, pl: Piece, m: _Member) -> tuple[float, bool]:
        """Seconds this piece should take here, and whether that was measured."""
        s = self.pace.get((job.g.hash, m.b.name)) if pl.width else None
        return (s * pl.width, True) if s else (m.b.estimate(pl.stage.graph), False)

    def _alone(self, job: _Job, extent: int) -> str | None:
        """The fastest member, if the others would only get in its way."""
        with self.cv:
            # The first probe of a GPU loads its driver. Without it, a quick weak member would take the whole job.
            best = min((self.members[n] for n in job.pool), key=lambda m: m.b.estimate(job.g), default=None)
            self.cv.wait_for(lambda: best is None or best.tel or not best.asking, 2.0)
            up = [n for n in job.pool if (m := self.members[n]).lost_until <= time.monotonic()
                  and (m.tel is None or m.tel.available) and not self._governor(m).hot]
            # Measured against measured or rated against rated: the two do not compare.
            took = [self.pace.get((job.g.hash, n), 0) * extent for n in up]
            if not all(took):
                took = [self.members[n].b.estimate(job.g) for n in up]
            speed = [1 / max(t, 1e-12) for t in took]
        if not speed or max(speed) < ALONE * sum(speed) or max(speed) < 1.0:  # a job of over a second stays cut, to yield to heat
            return None
        return up[speed.index(max(speed))]

    def _pick(self, pl: Piece, p: Policy) -> _Member:
        job, g, r = pl.job, pl.stage.graph, self.rt.router
        with self.cv:
            while True:
                if job.error:
                    raise job.error  # another piece failed for good, so the job has
                self._refresh(job)
                now = time.monotonic()
                here = [m for n in job.pool if (m := self.members[n]).lost_until <= now and n not in pl.barred]
                up = [m for m in here if m.tel and m.tel.available]
                if not here:
                    why = {**job.why, **{n: self.members[n].lost for n in job.pool}, **pl.barred}
                    raise RoutingError("no member of the cluster can run this:\n  " + "\n  ".join(f"{n}: {w}" for n, w in why.items()))
                # Heat has a rule of its own below: it is never overridden.
                well = [m for m in up if job.crowded or not r.unhealthy(m.b, replace(m.tel, throttled=False), g)]
                if up and not well and not any(m.asking for m in here) and now - job.began >= p.queue_s:
                    job.crowded, well = True, up
                    pl.notes.append("every member was over its load, memory or disk limits; ran anyway after queueing")
                gov = {m.b.name: self._governor(m) for m in well}
                ready = [m for m in well if gov[m.b.name].ready()]
                if well and not ready and all(v.hot for v in gov.values()):
                    job.hot_since = job.hot_since or now
                    if now - job.hot_since >= (limit := float(p.opt("heat_wait", 600))):
                        raise TooHotError(f"every member of the cluster stayed too hot for {limit:g} s: {', '.join(gov)}")
                else:
                    job.hot_since = None
                if m := self._choose(job, pl, ready, up):
                    m.idle = False
                    job.waiting -= 1
                    return m
                # Waiting for a member needs no clock; waiting for heat, a rest or a limit does.
                resting = len(ready) < len(well) or len(well) < len(up) or any(self.members[n].lost_until > now for n in job.pool)
                self.cv.wait(TICK_S if resting else FRESH_S)

    def _choose(self, job: _Job, pl: Piece, ready: list[_Member], up: list[_Member]) -> _Member | None:
        if mine := [m for m in ready if m.b.name == pl.prefer]:
            return mine[0] if mine[0].idle else None
        t = {m.b.name: self._expect(job, pl, m) for m in ready}
        # Not worth even a first try: finding out may itself take long, as compiling for an FPGA does.
        whole_job = min((m.b.estimate(job.g) for m in up if not self._governor(m).hot), default=float("inf"))
        ready = [m for m in ready if t[m.b.name][1] or t[m.b.name][0] <= HOPELESS * whole_job]
        for m in sorted((m for m in ready if m.idle), key=lambda m: t[m.b.name][0]):
            mine, measured = t[m.b.name]
            rest = [s for n, (s, known) in t.items() if known and n != m.b.name]
            # Near the end a slow member would hold everyone up: leave it to the others.
            if measured and rest and min(rest) < mine and mine > (job.waiting + len(rest)) / sum(1 / s for s in rest):
                continue
            return m
        return None

    # -- one piece, on as many members as it takes

    def stage(self, pl: Piece, inputs, p: Policy, parents, extra_counters=None):
        job = pl.job
        try:
            while True:
                m = self._pick(pl, p)
                name, ran = m.b.name, 0.0
                try:
                    outs, rec = self.rt._stage(replace_target(pl, m.b), inputs, replace(p, strict=True), parents, extra_counters)
                    ran = rec.wall_s
                    # A first run also warms the driver, so it says little about the pace.
                    if pl.width and rec.cached and not dict(rec.counters).get("remote_compile_s"):
                        s = max(ran, 1e-9) / pl.width
                        with self.cv:
                            old = self.pace.get((job.g.hash, name))
                            self.pace[job.g.hash, name] = s if old is None else (old + s) / 2
                            while len(self.pace) > 4096:
                                self.pace.pop(next(iter(self.pace)))
                    return outs, rec
                except (BackendError, IRError) as e:
                    said = str(e)[:300]
                    pl.notes.append(f"moved on from {name}: {said}")
                    with self.cv:
                        job.waiting += 1
                        pl.returned += self._governor(m).too_hot()
                        if self._governor(m).hot and pl.returned < 4:
                            continue  # it stopped to cool, so it is neither lost nor unable
                        pl.barred[name] = said
                        if getattr(e, "retryable", False) or getattr(e.__cause__, "retryable", False):
                            m.lost, m.lost_until, m.tel = said, time.monotonic() + LOST_S, None
                        elif name in job.pool:  # it cannot run this program, but may run others
                            job.pool = [n for n in job.pool if n != name]
                            job.why[name] = said
                            self.unable[job.g.hash, name] = said
                            while len(self.unable) > 4096:
                                self.unable.pop(next(iter(self.unable)))
                finally:
                    with self.cv:
                        m.idle = True
                        self._governor(m).ready(ran)
                        self.cv.notify_all()
        except BaseException as e:
            with self.cv:
                job.error = job.error or e
                self.cv.notify_all()
            raise


def replace_target(pl: Piece, b: Backend) -> Placement:
    return Placement(pl.stage, b, [], list(pl.notes))


__all__ = ["Cluster", "Piece", "cut", "numeric_class"]
