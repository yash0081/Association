"""The checker: component graph -> problems -> issues -> ranked list. Pure code, no model.

    result = check(model, applied, edges, CheckerConfig(), accepted=AcceptedStore(path))
    result.ranking.render()              # the list the loop shows the model
    result.ranking.expand(issue_id)      # expand_issue
    result.status_line()                 # "7 open issues, top severity 18.0, shared 22% of blocks"

``model`` is a components.ComponentModel, ``applied`` the components.apply_rules result for the current blocks and ``edges`` the
``(source, target, weight)`` triples of ``checker.graph.weighted_edges(edgeset)``. Running it again after a change is a full
rerun: it is fast enough (see tests) that nothing is cached.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass

from components import ComponentModel
from components.rules import COMPONENT, Applied
from issues import AcceptedStore, Problem, Ranking, rank

from . import problems as P
from .graph import ComponentGraph
from .problems import CheckerConfig
from .split import split_candidates


def abstraction_state(model: ComponentModel, applied: Applied) -> dict:
    """Share of all blocks that sit in shared components (unmapped and conflicting blocks count in the denominator)."""
    shared = {c.id for c in model.components if c.kind == "shared"}
    counts = applied.counts()["components"]
    n_shared = sum(v for k, v in counts.items() if k in shared)
    total = applied.counts()["blocks"]
    pct = 100.0 * n_shared / total if total else 0.0
    return {"shared_blocks": n_shared, "blocks": total, "percent": round(pct, 2), "text": f"shared {pct:.0f}% of blocks"}


@dataclass
class CheckResult:
    graph: ComponentGraph
    problems: list[Problem]
    ranking: Ranking
    abstraction: dict

    def status_line(self) -> str:
        return f"{self.ranking.status()}, {self.abstraction['text']}"

    def to_json(self) -> dict:
        return {"status": self.status_line(), "abstraction": self.abstraction, "graph": self.graph.to_json(),
                "problems_by_type": _count(self.problems), "ranking": self.ranking.to_json()}


def _count(problems) -> dict:
    out: dict[str, int] = {}
    for p in problems:
        out[p.type] = out.get(p.type, 0) + 1
    return dict(sorted(out.items()))


def check(model: ComponentModel, applied: Applied, edges, cfg: CheckerConfig | None = None,
          accepted: AcceptedStore | None = None) -> CheckResult:
    """Run every detector and rank the result. The cyclic garbage collector is paused meanwhile (it only slows down building
    millions of short-lived tuples and dicts; the state is restored, also on error)."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _check(model, applied, edges, cfg or CheckerConfig(), accepted)
    finally:
        if was_enabled:
            gc.enable()


def _check(model, applied, edges, cfg, accepted) -> CheckResult:
    comp = {b: (r.component if r.status == COMPONENT else None) for b, r in applied.assignments.items()}
    g = ComponentGraph(comp, edges)
    problems: list[Problem] = []
    problems += P.unmapped(applied, cfg)
    problems += P.conflicts(applied, cfg)
    problems += P.divergence(g, model, cfg)
    problems += P.low_cohesion(g, model, cfg)
    problems += P.absence(g, model, cfg)
    problems += split_candidates(g, model, cfg)
    problems += P.misplaced(g, model, cfg)
    problems += P.dead_rules(applied, cfg)
    return CheckResult(g, problems, rank(problems, accepted, cfg.issues), abstraction_state(model, applied))
