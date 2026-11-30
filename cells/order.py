"""Step 5: the order of the blocks inside one cell.

Dependencies first: an edge ``u -> v`` means u uses v, so v comes before u. Among blocks that are ready (everything they use is already
placed) the smallest ``key`` goes first; the caller passes (distance from the row's trigger, file, line, id).

A cycle leaves nothing ready. The cycle is broken at its weakest edge (lowest summed strength; ties by source then target id): that edge is
dropped from the ordering and returned, so the report can say which dependency the order goes against.
"""
from __future__ import annotations

import heapq
from typing import Callable, Hashable


def _cyclic_edges(nodes: set[str], deps: dict[str, dict[str, float]]) -> list[tuple[str, str, float]]:
    """The edges among ``nodes`` that lie on a cycle: both ends in one strongly connected component of more than one block."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on: set[str] = set()
    stack: list[str] = []
    comp: dict[str, int] = {}
    n_comp = 0
    counter = 0
    for root in sorted(nodes):
        if root in index:
            continue
        work = [(root, iter(sorted(v for v in deps.get(root, ()) if v in nodes)))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on.add(root)
        while work:
            u, it = work[-1]
            for v in it:
                if v not in index:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on.add(v)
                    work.append((v, iter(sorted(x for x in deps.get(v, ()) if x in nodes))))
                    break
                if v in on:
                    low[u] = min(low[u], index[v])
            else:
                work.pop()
                if work:
                    p = work[-1][0]
                    low[p] = min(low[p], low[u])
                if low[u] == index[u]:
                    while True:
                        x = stack.pop()
                        on.discard(x)
                        comp[x] = n_comp
                        if x == u:
                            break
                    n_comp += 1
    size: dict[int, int] = {}
    for c in comp.values():
        size[c] = size.get(c, 0) + 1
    return [(u, v, w) for u in nodes for v, w in deps.get(u, {}).items() if v in nodes and comp[u] == comp[v] and size[comp[u]] > 1]


def order_cell(blocks: list[str], uses: dict[str, dict[str, float]], key: Callable[[str], Hashable]) -> tuple[list[str], list[tuple[str, str, float]]]:
    """(blocks in order, the edges dropped to break cycles). ``uses[u][v]`` = weight of "u uses v"; only edges between ``blocks`` count."""
    nodes = set(blocks)
    deps = {u: {v: w for v, w in uses.get(u, {}).items() if v in nodes and v != u} for u in nodes}
    users: dict[str, set[str]] = {u: set() for u in nodes}
    for u, d in deps.items():
        for v in d:
            users[v].add(u)
    waiting = {u: len(d) for u, d in deps.items()}
    ready = [(key(u), u) for u in nodes if not waiting[u]]
    heapq.heapify(ready)
    placed: set[str] = set()
    out: list[str] = []
    cut: list[tuple[str, str, float]] = []
    while len(out) < len(nodes):
        if not ready:
            left = nodes - placed
            live = {u: {v: w for v, w in deps[u].items() if v in left} for u in left}
            u, v, w = min(_cyclic_edges(left, live), key=lambda e: (e[2], e[0], e[1]))
            del deps[u][v]
            users[v].discard(u)
            waiting[u] -= 1
            cut.append((u, v, w))
            if not waiting[u]:
                heapq.heappush(ready, (key(u), u))
            continue
        _, u = heapq.heappop(ready)
        placed.add(u)
        out.append(u)
        for x in users[u]:
            waiting[x] -= 1
            if not waiting[x]:
                heapq.heappush(ready, (key(x), x))
    return out, cut
