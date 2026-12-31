"""The Witness monad: a value, how it was computed, and how far to trust it."""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import itertools
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Iterable, TypeVar

import numpy as np

T = TypeVar("T")
U = TypeVar("U")
_ids = itertools.count(1)


_SECRET_NAME = re.compile(r"key|token|secret|passw|credential|auth", re.I)
_SECRET_TEXT = re.compile(r"-----BEGIN [^-]*-----.*?(?:-----END [^-]*-----|\Z)|\b(?:Bearer|Basic) +\S+|(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"
                          r"|[^\s'\"]*/\.ssh/[^\s'\"]*", re.S)


def scrub(text: str) -> str:
    """Take credentials out of text bound for a record, a log or a peer."""
    for k, v in os.environ.items():
        if len(v) >= 8 and _SECRET_NAME.search(k) and v in text and not os.path.exists(v):
            text = text.replace(v, "[removed]")
    return _SECRET_TEXT.sub("[removed]", text)


@dataclass(frozen=True)
class Record:
    """One stage that ran. `parents` make provenance a DAG."""

    id: str
    parents: tuple[str, ...]
    stage: str  # content hash of the IR (or of the .sel source)
    target: str
    label: str
    device: str
    precision: str
    wall_s: float
    kernel_s: float
    compile_s: float = 0.0
    cached: bool = False
    counters: tuple = ()
    notes: tuple[str, ...] = ()

    @staticmethod
    def new(**k) -> "Record":
        k["notes"] = tuple(scrub(str(n)) for n in k.get("notes", ()))
        k["counters"] = tuple(sorted(dict(k.get("counters", ())).items()))
        return Record(id=f"{os.getpid():x}-{next(_ids)}", parents=tuple(k.pop("parents", ())), **k)


@dataclass(frozen=True)
class Evidence:
    kind: str
    status: str  # AGREE | DISAGREE | UNDECIDED | SKIPPED | CONVERGED | NOT-CONVERGED | CHECKED | NOTE
    detail: dict
    covers: tuple[str, ...]  # record ids this speaks for


BAD = {"DISAGREE", "NOT-CONVERGED"}


def _union(*xs: Iterable) -> tuple:
    out: dict = {}
    for x in itertools.chain(*xs):
        out.setdefault(x.id if isinstance(x, Record) else id(x), x)
    return tuple(out.values())


def tips(records: Iterable[Record]) -> tuple[str, ...]:
    """Records nothing else came after: where the next stage attaches."""
    records = tuple(records)
    used = {p for r in records for p in r.parents}
    return tuple(r.id for r in records if r.id not in used)


@dataclass(frozen=True, eq=False)
class Witness(Generic[T]):
    value: T
    provenance: tuple[Record, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    call: Any = field(default=None, repr=False)  # how to run it again, for verify

    # -- the monad

    @staticmethod
    def pure(x: T) -> "Witness[T]":
        return Witness(x)

    def map(self, fn: Callable[[T], U]) -> "Witness[U]":
        return Witness(fn(self.value), self.provenance, self.evidence)

    def bind(self, fn: Callable[[T], "Witness[U]"]) -> "Witness[U]":
        """Run `fn` on the value; its first stages come after our last ones."""
        w = fn(self.value)
        if not isinstance(w, Witness):
            raise TypeError(f"bind: the function must return a Witness, got {type(w).__name__}; use map")
        mine, after = {r.id for r in self.provenance}, tips(self.provenance)
        new = [dataclasses.replace(r, parents=after) if not r.parents and r.id not in mine else r for r in w.provenance]
        call = w.call if w.provenance else (w.call or (self.call if w.value is self.value else None))
        return Witness(w.value, _union(self.provenance, new), _union(self.evidence, w.evidence), call)

    flat_map = bind

    @staticmethod
    def all(ws: Iterable["Witness | Callable[[], Witness]"]) -> "Witness[tuple]":
        """Branches side by side. Pass callables to have them run in parallel."""
        ws = list(ws)
        todo = [i for i, w in enumerate(ws) if not isinstance(w, Witness)]
        if todo:
            with cf.ThreadPoolExecutor(len(todo)) as pool:
                for i, r in zip(todo, pool.map(lambda i: ws[i](), todo)):
                    ws[i] = r
        return Witness(tuple(w.value for w in ws), _union(*[w.provenance for w in ws]), _union(*[w.evidence for w in ws]))

    def zip(self, *others: "Witness") -> "Witness[tuple]":
        return Witness.all([self, *others])

    def verify(self, via: str | None = None, **k) -> "Witness[T]":
        """Check against an independent target. See `ocompute.verify`."""
        from .verify import verify

        w = verify(self, via, **k)
        if self.call and (told := getattr(self.call[0], "checked", None)):
            told(w)
        return w

    # -- reading it

    @property
    def trust(self) -> str:
        """DISAGREE if anything failed; AGREE if a check covers every stage;
        PARTIAL if some; UNVERIFIED if none; PURE if nothing was computed."""
        if any(e.status in BAD for e in self.evidence):
            return "DISAGREE" if any(e.status == "DISAGREE" for e in self.evidence) else "NOT-CONVERGED"
        if not self.provenance:
            return "PURE"
        ok = {i for e in self.evidence if e.status in ("AGREE", "CHECKED") for i in e.covers}
        hit = [r.id in ok for r in self.provenance]
        return "AGREE" if all(hit) else "PARTIAL" if any(hit) else "UNVERIFIED"

    @property
    def notes(self) -> tuple[str, ...]:
        said = [n for r in self.provenance for n in r.notes] + [e.detail["note"] for e in self.evidence if "note" in e.detail]
        return tuple(dict.fromkeys(said))

    def summary(self) -> str:
        v = self.value
        shape = f"{v.dtype}{list(v.shape)}" if isinstance(v, np.ndarray) and v.ndim else repr(v)[:80]
        lines = [f"{shape}  trust: {self.trust}"]
        for r in self.provenance:
            after = f" after {', '.join(r.parents)}" if r.parents else ""
            extra = "".join(f", {k} {v}" for k, v in r.counters)
            lines.append(f"  [{r.id}]{after} {r.label} on {r.device}: {r.precision}, {r.kernel_s * 1e3:.3g} ms"
                         f"{'' if r.cached else f' + {r.compile_s * 1e3:.3g} ms compile'}{extra}  ir {r.stage[:12]}")
            lines += [f"    note: {n}" for n in r.notes]
        for e in self.evidence:
            d = ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in e.detail.items())
            lines.append(f"  {e.kind}: {e.status}{' (' + d + ')' if d else ''}")
        return "\n".join(lines)

    __str__ = summary

    def to_json(self) -> str:
        """Provenance and evidence, without the value."""
        return json.dumps({"trust": self.trust, "provenance": [dataclasses.asdict(r) for r in self.provenance],
                           "evidence": [dataclasses.asdict(e) for e in self.evidence]}, default=str)


pure = Witness.pure
