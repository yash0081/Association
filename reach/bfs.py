"""Trigger distance via BFS (docs/spec_indexing.md, "Compute trigger distance via bfs").

Forward from each trigger over known edges, never through hubs. Per block it records

  triggers        trigger block -> min distance (edges) from that trigger; a trigger reaches itself at distance 0
  min_distance    the smallest of those (None when only tests reach the block)
  kind_counts     trigger kind -> how many distinct triggers of that kind reach the block
  tests / test_count / test_min_distance
                  the same for triggers of kind "test", kept apart: a test never adds to ``triggers``, ``min_distance`` or
                  ``kind_counts``

Which triggers: the certain ones (not root candidates), likely triggers that carry a kind (file routes), and the ones the
agent confirmed (cards/run.py). A block with several kinds is counted under one: the first of the fixed kind list
(process_entry, cli, ..., public_api, test); a block that is a test trigger and also another kind counts as the other kind.

Edges: status known and strength above zero (containment never), source != target. A hub is not entered: it is not
recorded as reached and its own edges are not followed (it is only expanded when it is itself the trigger being run).
``max_depth`` limits the search (None = unlimited).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from edges import EdgeSet
from facts import Facts
from facts.triggers import KINDS


@dataclass
class ReachConfig:
    max_depth: int | None = None
    edge_kinds: tuple[str, ...] | None = None


@dataclass
class BlockReach:
    block_id: str
    triggers: dict[str, int] = field(default_factory=dict)
    kind_counts: dict[str, int] = field(default_factory=dict)
    tests: dict[str, int] = field(default_factory=dict)

    @property
    def min_distance(self) -> int | None:
        return min(self.triggers.values()) if self.triggers else None

    @property
    def test_count(self) -> int:
        return len(self.tests)

    @property
    def test_min_distance(self) -> int | None:
        return min(self.tests.values()) if self.tests else None


@dataclass
class ReachMap:
    blocks: dict[str, BlockReach] = field(default_factory=dict)
    triggers: dict[str, str] = field(default_factory=dict)          # trigger block -> the kind it counts under

    def of(self, block_id: str) -> BlockReach:
        return self.blocks.get(block_id) or BlockReach(block_id)


def trigger_kinds(facts: Facts, confirmed: dict | None = None) -> dict[str, str]:
    """trigger block -> kind, from the certain triggers, kinded likely triggers and the agent-confirmed ones."""
    kinds: dict[str, set[str]] = {}
    for t in facts.triggers.all:
        if (t.level == "certain" or (t.level == "likely" and t.kind != "unknown")) and t.kind in KINDS:
            kinds.setdefault(t.block_id, set()).add(t.kind)
    for bid, c in (confirmed or {}).items():
        if c.kind in KINDS:
            kinds.setdefault(bid, set()).add(c.kind)
    return {b: min(ks, key=KINDS.index) if ks - {"test"} == set() else min(ks - {"test"}, key=KINDS.index)
            for b, ks in sorted(kinds.items())}


def successors(graph: EdgeSet, is_hub: Callable[[str], bool] = lambda b: False,
               edge_kinds: tuple[str, ...] | None = None) -> Callable[[str], list[str]]:
    """block -> the sorted blocks a trigger walk goes to next: known edges of strength above zero, never a self-edge, never into a hub."""
    usable: dict[str, list[str]] = {}

    def nxt(block: str) -> list[str]:
        if block not in usable:
            usable[block] = sorted({e.target_block for e in graph.outgoing(block, kinds=edge_kinds)
                                    if e.status == "known" and e.target_block and e.target_block != block
                                    and graph.strength(e) > 0 and not is_hub(e.target_block)})
        return usable[block]

    return nxt


def compute_reach(graph: EdgeSet, triggers: dict[str, str], is_hub: Callable[[str], bool] = lambda b: False,
                  cfg: ReachConfig | None = None) -> ReachMap:
    cfg = cfg or ReachConfig()
    res = ReachMap(triggers=dict(triggers))
    nxt = successors(graph, is_hub, cfg.edge_kinds)

    for trig in sorted(triggers):
        kind = triggers[trig]
        dist = {trig: 0}
        queue = deque([trig])
        while queue:
            cur = queue.popleft()
            if cfg.max_depth is not None and dist[cur] >= cfg.max_depth:
                continue
            for t in nxt(cur):
                if t not in dist:
                    dist[t] = dist[cur] + 1
                    queue.append(t)
        for block, d in dist.items():
            br = res.blocks.setdefault(block, BlockReach(block))
            if kind == "test":
                br.tests[trig] = d
            else:
                br.triggers[trig] = d
                br.kind_counts[kind] = br.kind_counts.get(kind, 0) + 1
    return res
