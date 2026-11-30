"""Row checks (docs/column finding and row finding loops.md, "Row Finding Protocol"): one function per problem type, each returning
``issues.Problem`` objects, so the generic merge / rank / accepted-filter machinery of Phase 15 applies unchanged. Pure code,
deterministic (rows, triggers and blocks are visited in sorted or model order).

  unassigned        a trigger that is in no row. impact 1, confidence 1. ``group`` = kind + prefix (the groups of the compressed view),
                    so a whole group of unassigned triggers is one issue.
  duplicate         a trigger listed by two or more rows. impact 1, confidence 1. ``group`` = the rows involved.
  low_cohesion      a capability / system row of >= 2 triggers whose traces do not share blocks. Link two triggers when their traces
                    have a block in common; confidence = (groups - 1) / (triggers - 1): 1 when no two triggers share a block, 0 when
                    all are linked (no problem). Evidence = the row's trace.
  merge_candidate   two rows (with a trace each) whose traces have Jaccard >= ``merge_jaccard``. Confidence = the Jaccard,
                    evidence = the blocks both traces hold.
  cross_row_route   row A's trace reaches a trigger (= handler) of another row B that is not also a trigger of A (shouldn't happen).
                    One problem per (A, B), subjects (A, B), evidence = B's triggers reached. Confidence 1.
  misclassified     a capability row whose triggers are all of kinds in ``system_kinds`` (cron / CLI): it should be a system row
                    (shouldn't happen). Evidence = its triggers. Confidence 1.
  system_route      a system row's trace holds blocks of another row's trace (shouldn't happen: system rows are independent). One
                    problem per (A, B), subjects (A, B), evidence = the shared blocks without B's triggers (``cross_row_route``
                    reports those) and without A's own triggers. Confidence 1.

impact = the number of evidence blocks. Problems whose confidence is not above ``min_confidence`` (default 0) are not reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from issues import AcceptedStore, IssueConfig, Problem, Ranking, rank

from .model import RowModel
from .trace import TraceIndex


@dataclass
class RowCheckConfig:
    merge_jaccard: float = 0.5                       # traces at least this similar: merge candidate
    system_kinds: tuple[str, ...] = ("scheduled", "cli")     # the kinds a capability row must not consist of only
    min_confidence: float = 0.0
    issues: IssueConfig = field(default_factory=IssueConfig)


def _prefix(t) -> str:
    return f"{t.kind}:{t.prefix}"


def unassigned(model: RowModel, triggers: dict, cfg: RowCheckConfig) -> list[Problem]:
    have = model.assigned()
    out = []
    for b in sorted(triggers):
        if b not in have:
            t = triggers[b]
            out.append(Problem("unassigned", (), (b,), 1, 1.0, f"unassigned:{b}", f"unassigned:{_prefix(t)}",
                               f"{b} ({t.kind}, {t.prefix}) is in no row", {"kind": t.kind, "prefix": t.prefix}))
    return out


def duplicates(model: RowModel, triggers: dict, cfg: RowCheckConfig) -> list[Problem]:
    out = []
    for b, rows in sorted(model.assigned().items()):
        if len(rows) > 1:
            out.append(Problem("duplicate", rows, (b,), 1, 1.0, f"duplicate:{b}", "duplicate:" + "+".join(rows),
                               f"{b} is in {len(rows)} rows: {', '.join(rows)}"))
    return out


def low_cohesion(model: RowModel, traces: TraceIndex, cfg: RowCheckConfig) -> list[Problem]:
    out = []
    for r in model.traced:
        ts = list(r.triggers)
        if len(ts) < 2:
            continue
        parent = list(range(len(ts)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        first: dict[str, int] = {}
        for i, t in enumerate(ts):
            for b in traces.of(t):
                j = first.setdefault(b, i)
                if find(i) != find(j):
                    parent[find(i)] = find(j)
        groups = len({find(i) for i in range(len(ts))})
        conf = (groups - 1) / (len(ts) - 1)
        if conf > cfg.min_confidence:
            blocks = tuple(sorted(traces.row(r)))
            out.append(Problem("low_cohesion", (r.id,), blocks, len(blocks), conf, f"low_cohesion:{r.id}", None,
                               f"row {r.id}: its {len(ts)} triggers fall into {groups} groups that share no blocks",
                               {"triggers": ts, "groups": groups}))
    return out


def merge_candidates(model: RowModel, traces: TraceIndex, cfg: RowCheckConfig) -> list[Problem]:
    rows = [(r, traces.row(r)) for r in model.traced]
    rows = [(r, t) for r, t in rows if t]
    posting: dict[str, list[int]] = {}
    for i, (_, t) in enumerate(rows):
        for b in t:
            posting.setdefault(b, []).append(i)
    common: dict[tuple[int, int], int] = {}
    for ids in posting.values():
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                common[(ids[x], ids[y])] = common.get((ids[x], ids[y]), 0) + 1
    out = []
    for (i, j), c in sorted(common.items()):
        (a, ta), (b, tb) = rows[i], rows[j]
        jac = c / (len(ta) + len(tb) - c)
        if jac >= cfg.merge_jaccard and jac > cfg.min_confidence:
            both = tuple(sorted(ta & tb))
            out.append(Problem("merge_candidate", (a.id, b.id), both, len(both), jac, f"merge:{a.id}+{b.id}", None,
                               f"rows {a.id} and {b.id} have traces that overlap by {jac:.0%} (Jaccard)",
                               {"jaccard": round(jac, 6), "sizes": [len(ta), len(tb)]}))
    return out


def cross_row_routes(model: RowModel, traces: TraceIndex, cfg: RowCheckConfig) -> list[Problem]:
    out = []
    for a in model.traced:
        ta = traces.row(a)
        for b in model.traced:
            if b.id == a.id:
                continue
            hit = tuple(sorted(t for t in b.triggers if t in ta and t not in a.triggers))
            if hit:
                out.append(Problem("cross_row_route", (a.id, b.id), hit, len(hit), 1.0, f"route:{a.id}>{b.id}", None,
                                   f"row {a.id} reaches {len(hit)} trigger(s) of row {b.id}"))
    return out


def misclassified(model: RowModel, triggers: dict, cfg: RowCheckConfig) -> list[Problem]:
    out = []
    for r in model.rows:
        if r.type != "capability" or not r.triggers:
            continue
        kinds = [triggers[t].kind for t in r.triggers if t in triggers]
        if kinds and len(kinds) == len(r.triggers) and all(k in cfg.system_kinds for k in kinds):
            out.append(Problem("misclassified", (r.id,), tuple(sorted(r.triggers)), len(r.triggers), 1.0, f"misclassified:{r.id}", None,
                               f"capability row {r.id} has only {'/'.join(sorted(set(kinds)))} triggers: it should be a system row",
                               {"kinds": sorted(set(kinds))}))
    return out


def system_routes(model: RowModel, traces: TraceIndex, cfg: RowCheckConfig) -> list[Problem]:
    out = []
    for a in model.traced:
        if a.type != "system":
            continue
        ta = traces.row(a)
        for b in model.traced:
            if b.id == a.id:
                continue
            blocks = tuple(sorted((ta & traces.row(b)) - set(b.triggers) - set(a.triggers)))
            if blocks:
                out.append(Problem("system_route", (a.id, b.id), blocks, len(blocks), 1.0, f"system_route:{a.id}>{b.id}", None,
                                   f"system row {a.id} runs into row {b.id} ({len(blocks)} blocks)"))
    return out


@dataclass
class RowCheck:
    problems: list[Problem]
    ranking: Ranking


def check_rows(model: RowModel, triggers: dict, traces: TraceIndex, cfg: RowCheckConfig | None = None,
               accepted: AcceptedStore | None = None) -> RowCheck:
    """All checks, then the generic ranking (problems that share evidence merge into issues; accepted ones are filtered out).
    ``triggers``: block id -> ``TriggerInfo`` for every trigger of the repo; ``traces``: built with ``model.marked()``."""
    cfg = cfg or RowCheckConfig()
    problems = [*unassigned(model, triggers, cfg), *duplicates(model, triggers, cfg), *low_cohesion(model, traces, cfg),
                *merge_candidates(model, traces, cfg), *cross_row_routes(model, traces, cfg), *misclassified(model, triggers, cfg),
                *system_routes(model, traces, cfg)]
    return RowCheck(problems, rank(problems, accepted, cfg.issues))
