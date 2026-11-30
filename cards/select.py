"""Candidate selection (docs/spec_indexing.md, "Give agents cards ..." input).

  1. Walk backward from the changed blocks over known, non-hub incoming edges until the roots.
     An edge counts when its status is known and its strength is above zero (containment never does); an edge whose source
     is a hub is not taken (hubs are never passed through); an edge whose source is a test is not taken either - a test that
     calls a function does not make it less of a root (the same rule facts/triggers.py uses for "0 known callers").
  2. Candidates = the likely triggers whose kind is still "unknown" (decorator, passed-into-external-call) + the root
     candidates, among the blocks that walk visited. Blocks that already have a certain trigger need no agent, and likely
     triggers that carry a kind (file routes) are settled by their path.
  3. One pattern key per candidate: ``decorator:<name>`` | ``passed_into:<callee>#<arg>`` | ``route:...`` (path pattern) |
     ``known_callers==0`` for root candidates. Candidates are grouped by it; up to ``max_reps`` representatives per group
     (evenly spread over the sorted block ids) go to the agent, and the group takes their label.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable

from edges import EdgeSet
from facts import Facts
from facts.blocks import is_test_path
from facts.triggers import Trigger

ROOT_KEY = "known_callers==0"


@dataclass
class SelectConfig:
    max_reps: int = 3
    edge_kinds: tuple[str, ...] | None = None          # None = every kind with a strength above zero


@dataclass(frozen=True)
class Candidate:
    block_id: str
    level: str                       # likely | root_candidate
    pattern_key: str
    trigger: Trigger


@dataclass
class Group:
    key: str
    members: list[Candidate] = field(default_factory=list)
    reps: list[Candidate] = field(default_factory=list)


def walk_back(graph: EdgeSet, changed: Iterable[str], is_hub: Callable[[str], bool] = lambda b: False,
              cfg: SelectConfig | None = None) -> set[str]:
    """Blocks reached walking backward from `changed` (the changed blocks included)."""
    cfg = cfg or SelectConfig()
    seen = {b for b in changed}
    queue = deque(sorted(seen))
    while queue:
        cur = queue.popleft()
        for e in graph.incoming(cur, kinds=cfg.edge_kinds):
            src = e.source
            if (e.status != "known" or src in seen or src == cur or graph.strength(e) <= 0 or is_hub(src)
                    or is_test_path(src.split("::", 1)[0])):
                continue
            seen.add(src)
            queue.append(src)
    return seen


def select_candidates(facts: Facts, visited: set[str]) -> list[Candidate]:
    by_block: dict[str, list[Trigger]] = {}
    for t in facts.triggers.all:
        if t.block_id in visited:
            by_block.setdefault(t.block_id, []).append(t)
    out: list[Candidate] = []
    for bid, ts in sorted(by_block.items()):
        if any(t.level == "certain" for t in ts):
            continue
        likely = [t for t in ts if t.level == "likely" and t.kind == "unknown"]
        if likely:
            best = max(likely, key=lambda t: t.confidence)                 # first of equals: decorator before passed_into
            out.append(Candidate(bid, "likely", best.pattern_key, best))
        elif all(t.level == "root_candidate" for t in ts):
            out.append(Candidate(bid, "root_candidate", ROOT_KEY, ts[0]))
    return out


def group_candidates(cands: list[Candidate], max_reps: int = 3) -> list[Group]:
    groups: dict[str, Group] = {}
    for c in sorted(cands, key=lambda c: (c.pattern_key, c.block_id)):
        groups.setdefault(c.pattern_key, Group(c.pattern_key)).members.append(c)
    for g in groups.values():
        n, k = len(g.members), min(max_reps, len(g.members))
        idx = sorted({round(i * (n - 1) / (k - 1)) if k > 1 else 0 for i in range(k)})
        g.reps = [g.members[i] for i in idx]
    return [groups[k] for k in sorted(groups)]
