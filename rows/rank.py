"""Ranking for the row loop (docs/column finding and row finding loops.md, "Row Finding Protocol"). No limit anywhere: everything is
scored and sorted, the caller decides how much of the list to show.

Compressed view of the triggers. Triggers are grouped by kind, then by prefix (a route prefix for http-like triggers, else the folder);
one line per group: kind, prefix, trigger count, total trace size, changed share, uncertainty. A group's

  size           number of distinct blocks in the union of its triggers' traces (the functions the group runs)
  changed_share  share of those blocks that changed in this PR
  uncertainty    mean of its triggers' uncertainty (1 - confidence, from indexing)
  score          size x uncertainty x (1 + 2 x changed_share)

Groups are sorted by score, highest first (ties: kind, prefix). A single trigger has the same score over its own trace.

Shared-function candidates (foundation / cross-cutting): every block, not a trigger, that lies in the traces of at least ``min_spread``
rows (a block in one row's trace is not shared). A candidate's

  spread         number of rows (capability / system) whose trace contains it
  payoff         how much the total trace (the union of all rows' traces) shrinks if it is marked: itself plus every block reachable
                 only through it (rows/trace.py ``Dominance``)
  changed_share  share of those payoff blocks that changed in this PR
  score          spread x payoff x (1 + 2 x changed_share)
"""
from __future__ import annotations

from dataclasses import dataclass

from .model import RowModel, TriggerInfo
from .trace import TraceIndex, dominance


def score(size: float, uncertainty: float, changed_share: float) -> float:
    return size * uncertainty * (1 + 2 * changed_share)


@dataclass(frozen=True)
class TriggerGroup:
    kind: str
    prefix: str
    triggers: tuple[str, ...]
    size: int                       # distinct blocks in the union of the traces
    changed: int                    # of those, changed in this PR
    uncertainty: float
    score: float

    @property
    def changed_share(self) -> float:
        return self.changed / self.size if self.size else 0.0

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.prefix}"

    def line(self) -> str:
        return (f"{self.kind} {self.prefix} | {len(self.triggers)} triggers | trace {self.size} blocks | "
                f"changed {self.changed_share:.0%} | uncertainty {self.uncertainty:.2f} | score {self.score:.1f}")

    def to_json(self) -> dict:
        return {"kind": self.kind, "prefix": self.prefix, "triggers": list(self.triggers), "size": self.size, "changed": self.changed,
                "changed_share": round(self.changed_share, 6), "uncertainty": round(self.uncertainty, 6), "score": round(self.score, 6)}


def trigger_group_score(infos: list[TriggerInfo], index: TraceIndex, changed) -> tuple[int, int, float, float]:
    blocks = index.union(i.block_id for i in infos)
    n = len(blocks)
    ch = sum(1 for b in blocks if b in changed)
    unc = sum(i.uncertainty for i in infos) / len(infos)
    return n, ch, unc, score(n, unc, ch / n if n else 0.0)


def group_triggers(triggers: dict[str, TriggerInfo], index: TraceIndex, changed=frozenset()) -> list[TriggerGroup]:
    """The compressed view: every group of ``triggers`` (kind, prefix), scored and sorted, highest score first."""
    by: dict[tuple[str, str], list[TriggerInfo]] = {}
    for b in sorted(triggers):
        t = triggers[b]
        by.setdefault((t.kind, t.prefix), []).append(t)
    out = []
    for (kind, prefix), infos in by.items():
        n, ch, unc, sc = trigger_group_score(infos, index, changed)
        out.append(TriggerGroup(kind, prefix, tuple(i.block_id for i in infos), n, ch, unc, sc))
    out.sort(key=lambda g: (-g.score, g.kind, g.prefix))
    return out


def render_groups(groups: list[TriggerGroup]) -> str:
    return "\n".join(f"{n}. {g.line()}" for n, g in enumerate(groups, 1))


@dataclass(frozen=True)
class SharedCandidate:
    block: str
    spread: int
    rows: tuple[str, ...]
    payoff: int
    changed: int                    # of the payoff blocks, changed in this PR
    score: float

    @property
    def changed_share(self) -> float:
        return self.changed / self.payoff if self.payoff else 0.0

    def line(self) -> str:
        return (f"{self.block} | in {self.spread} rows | payoff {self.payoff} blocks | changed {self.changed_share:.0%} | "
                f"score {self.score:.1f}")

    def to_json(self) -> dict:
        return {"block": self.block, "spread": self.spread, "rows": list(self.rows), "payoff": self.payoff, "changed": self.changed,
                "changed_share": round(self.changed_share, 6), "score": round(self.score, 6)}


def render_shared(cands: list[SharedCandidate]) -> str:
    return "\n".join(f"{n}. {c.line()}" for n, c in enumerate(cands, 1))


def shared_candidates(model: RowModel, index: TraceIndex, changed=frozenset(), min_spread: int = 2) -> list[SharedCandidate]:
    """Foundation / cross-cutting candidates, scored and sorted (highest first, ties by block id). ``index`` must have been built with
    the blocks already marked (``model.marked()``): they are not in any trace, so they are not candidates again."""
    rows = [r for r in model.traced if r.triggers]
    traces = {r.id: index.row(r) for r in rows}
    spread: dict[str, list[str]] = {}
    for r in rows:
        for b in sorted(traces[r.id]):
            spread.setdefault(b, []).append(r.id)
    triggers = {t for r in rows for t in r.triggers}
    cands = [b for b, rs in spread.items() if len(rs) >= min_spread and b not in triggers]
    if not cands:
        return []
    dom = dominance(index, triggers, changed)
    out = []
    for b in cands:
        payoff = dom.size[b]
        ch = dom.changed[b]
        out.append(SharedCandidate(b, len(spread[b]), tuple(spread[b]), payoff, ch, len(spread[b]) * payoff * (1 + 2 * ch / payoff)))
    out.sort(key=lambda c: (-c.score, c.block))
    return out
