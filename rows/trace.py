"""Traces (docs/column finding and row finding loops.md, "Row Finding Protocol").

  Trace(T)     the blocks reached by BFS from trigger T over known edges that are not into a hub (``reach.successors``: the same walk
               as the trigger distance of indexing), never entering a block marked foundation / cross_cutting. T itself is always in
               its trace, even when it is marked. Value: block -> distance from T.
  row trace    the union of the traces of the row's triggers.

``TraceIndex`` computes traces lazily and caches them; build a new one when the set of marked blocks changes.

``Dominance`` answers "how much would the total trace shrink if block b were marked": the blocks of the union of the traces that are
reachable only through b. With a virtual root that points at every trigger, those are exactly the blocks b dominates (a trigger is
reachable from the root directly, so no block dominates a trigger). One pass (Cooper-Harvey-Kennedy) gives all blocks at once.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable

from edges import EdgeSet
from reach import successors

from .model import Row


class TraceIndex:
    def __init__(self, graph: EdgeSet | Callable[[str], list[str]], marked: Iterable[str] = (), is_hub: Callable[[str], bool] = lambda b: False):
        self.succ = graph if callable(graph) else successors(graph, is_hub)
        self.marked = frozenset(marked)
        self._cache: dict[str, dict[str, int]] = {}
        self._rows: dict[frozenset, frozenset[str]] = {}

    def of(self, trigger: str) -> dict[str, int]:
        """Trace(T): block -> distance. Deterministic (sorted successors)."""
        if trigger not in self._cache:
            dist = {trigger: 0}
            queue = deque([trigger])
            while queue:
                cur = queue.popleft()
                for t in self.succ(cur):
                    if t not in dist and t not in self.marked:
                        dist[t] = dist[cur] + 1
                        queue.append(t)
            self._cache[trigger] = dist
        return self._cache[trigger]

    def union(self, triggers: Iterable[str]) -> frozenset[str]:
        out: set[str] = set()
        for t in triggers:
            out.update(self.of(t))
        return frozenset(out)

    def row(self, row: Row) -> frozenset[str]:
        """The row's trace: the union over its triggers (empty for foundation / cross_cutting rows). Cached per set of triggers."""
        key = frozenset(row.triggers)
        if key not in self._rows:
            self._rows[key] = self.union(row.triggers)
        return self._rows[key]

    def derive(self, marked: Iterable[str]) -> "tuple[TraceIndex, int]":
        """The index for a larger set of marked blocks, keeping every cached trace that holds none of the newly marked blocks (the
        others are recomputed on demand). Returns (index, number of cached trigger traces that had to be dropped). Marks are only added:
        a smaller set starts from scratch."""
        marked = frozenset(marked)
        new = TraceIndex(self.succ, marked)
        if not self.marked <= marked:
            return new, len(self._cache)
        added = marked - self.marked
        dropped = 0
        for t, tr in self._cache.items():
            if added.isdisjoint(tr):
                new._cache[t] = tr
            else:
                dropped += 1
        for k, u in self._rows.items():
            if added.isdisjoint(u):
                new._rows[k] = u
        return new, dropped


@dataclass
class Dominance:
    """Per block of the union of the given triggers' traces: how many blocks it dominates (itself included) and how many of those are
    in ``changed``. A block that is not in any trace is not here."""
    size: dict[str, int]
    changed: dict[str, int]
    kids: dict[str, list[str]]                     # the dominator tree: block -> blocks whose immediate dominator it is (sorted)

    def dominated(self, block: str) -> list[str]:
        """The blocks that are reachable only through ``block`` (itself first)."""
        out, todo = [], [block]
        while todo:
            x = todo.pop()
            out.append(x)
            todo.extend(reversed(self.kids.get(x, ())))
        return out


def dominance(index: TraceIndex, triggers: Iterable[str], changed: frozenset[str] | set[str] = frozenset()) -> Dominance:
    roots = sorted(set(triggers))
    ROOT = "\0root"
    inside = set()
    for r in roots:
        inside.update(index.of(r))

    def nxt(b: str) -> list[str]:
        return roots if b == ROOT else [t for t in index.succ(b) if t in inside and t not in index.marked]

    order: list[str] = []                           # postorder of an iterative DFS from the virtual root
    seen = {ROOT}
    stack = [(ROOT, iter(nxt(ROOT)))]
    while stack:
        node, it = stack[-1]
        for t in it:
            if t not in seen:
                seen.add(t)
                stack.append((t, iter(nxt(t))))
                break
        else:
            order.append(node)
            stack.pop()
    rpo = list(reversed(order))
    num = {b: i for i, b in enumerate(rpo)}
    preds: dict[str, list[str]] = {b: [] for b in rpo}
    for b in rpo:
        for t in nxt(b):
            preds[t].append(b)
    idom: dict[str, str] = {ROOT: ROOT}

    def intersect(a: str, b: str) -> str:
        while a != b:
            while num[a] > num[b]:
                a = idom[a]
            while num[b] > num[a]:
                b = idom[b]
        return a

    moved = True
    while moved:
        moved = False
        for b in rpo[1:]:
            new = None
            for p in preds[b]:
                if p in idom:
                    new = p if new is None else intersect(p, new)
            if new is not None and idom.get(b) != new:
                idom[b], moved = new, True
    size = {b: 1 for b in rpo[1:]}
    chg = {b: 1 if b in changed else 0 for b in rpo[1:]}
    for b in reversed(rpo[1:]):                    # a block's dominator comes before it in reverse postorder
        parent = idom[b]
        if parent != ROOT:
            size[parent] += size[b]
            chg[parent] += chg[b]
    kids: dict[str, list[str]] = {}
    for b in sorted(rpo[1:]):
        if idom[b] != ROOT:
            kids.setdefault(idom[b], []).append(b)
    return Dominance(size, chg, kids)
