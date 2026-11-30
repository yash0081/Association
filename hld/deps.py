"""Dependency counts between rows and between columns inside a row, from the known edges.

Direction: an edge ``u -> v`` means u uses v (calls it, imports it, ...): v has to be introduced before u.

  row_dependencies     (A, B) = number of known edges from a block of row A's trace into a block FIRST OWNED by row B (B != A).
                       A block is owned by the first row, in the row model's order, whose trace holds it (foundation / cross-cutting rows
                       hold their marked blocks, which no trace contains). So a function two flows share belongs to the earlier one,
                       and the later flow depends on that row.
  column_dependencies  per row R: (c1, c2) = number of known edges between two blocks of R's trace that sit in different columns, from c1
                       to c2. Only blocks a column rule maps count.

An "edge" here is one (source block, target block) pair; its weight is the summed strength of the edges between them. Which edges: the
ones a trigger walk follows (reach.successors): known, strength above zero, not a self edge, not into a hub.
"""
from __future__ import annotations

from typing import Callable, Iterable

from .inputs import Dep

Edge = tuple[str, str, float]


def known_edges(graph, is_hub: Callable[[str], bool] = lambda b: False) -> list[Edge]:
    w: dict[tuple[str, str], float] = {}
    for e in graph.edges:
        if e.status == "known" and e.target_block and e.target_block != e.source and not is_hub(e.target_block):
            s = graph.strength(e)
            if s > 0:
                w[(e.source, e.target_block)] = w.get((e.source, e.target_block), 0.0) + s
    return [(u, v, round(s, 6)) for (u, v), s in sorted(w.items())]


def _add(d: dict, key, weight: float) -> None:
    old = d.get(key, Dep())
    d[key] = Dep(old.edges + 1, round(old.weight + weight, 6))


def row_dependencies(rows: dict[str, set[str]], edges: Iterable[Edge]) -> dict[tuple[str, str], Dep]:
    """``rows``: row id -> its blocks, in the row model's order (it decides who owns a shared block)."""
    owner: dict[str, str] = {}
    member: dict[str, list[str]] = {}
    for rid, blocks in rows.items():
        for b in blocks:
            owner.setdefault(b, rid)
            member.setdefault(b, []).append(rid)
    out: dict[tuple[str, str], Dep] = {}
    for u, v, w in edges:
        o = owner.get(v)
        if o is None:
            continue
        for a in member.get(u, ()):
            if a != o:
                _add(out, (a, o), w)
    return dict(sorted(out.items()))


def _component(block_map: dict[str, str], block: str) -> str | None:
    c = block_map.get(block)
    return None if c is None or c == "unmapped" or c.startswith("conflict(") else c


def column_dependencies(rows: dict[str, set[str]], block_map: dict[str, str], edges: Iterable[Edge]) -> dict[str, dict[tuple[str, str], Dep]]:
    member: dict[str, list[str]] = {}
    for rid, blocks in rows.items():
        for b in blocks:
            member.setdefault(b, []).append(rid)
    out: dict[str, dict[tuple[str, str], Dep]] = {}
    for u, v, w in edges:
        c1, c2 = _component(block_map, u), _component(block_map, v)
        if c1 is None or c2 is None or c1 == c2:
            continue
        for a in member.get(u, ()):
            if v in rows[a]:
                _add(out.setdefault(a, {}), (c1, c2), w)
    return {r: dict(sorted(d.items())) for r, d in sorted(out.items())}
