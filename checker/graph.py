"""The component graph (docs/column finding and row finding loops.md, "Checker code").

For every edge u -> v whose blocks are in different components A and B: ``W[A->B] += weight``, ``N[A->B] += 1``;
``out(A)`` is the total outgoing W of A and ``total`` the sum of all W. Edges whose blocks are in the same component are
internal to it. An edge with an endpoint that is unmapped, in a conflict or not a known block is ignored: it has no component.

``weighted_edges(edgeset)`` turns the index's edges into the ``(source, target, weight)`` triples the graph reads: only status
known edges between two different blocks with a strength above zero (so containment and unresolved calls never count), the
weight being the index's edge strength.
"""
from __future__ import annotations

from collections import defaultdict

Edge3 = tuple  # (source block id, target block id, weight)


def weighted_edges(edgeset) -> list[Edge3]:
    out = []
    for e in edgeset.edges:
        if e.status == "known" and e.target_block is not None and e.target_block != e.source:
            w = edgeset.strength(e)
            if w > 0:
                out.append((e.source, e.target_block, w))
    return out


class ComponentGraph:
    def __init__(self, comp: dict[str, str | None], edges):
        self.comp = comp
        self._members: dict[str, list[str]] | None = None
        self.size: dict[str, int] = defaultdict(int)
        for c in comp.values():
            if c is not None:
                self.size[c] += 1
        self.W: dict[tuple[str, str], float] = defaultdict(float)
        self.N: dict[tuple[str, str], int] = defaultdict(int)
        self.cross: dict[tuple[str, str], list[Edge3]] = defaultdict(list)        # the edges behind each W[A->B]
        self.out_w: dict[str, float] = defaultdict(float)
        self.in_w: dict[str, float] = defaultdict(float)
        self.internal_w: dict[str, float] = defaultdict(float)
        self.internal_n: dict[str, int] = defaultdict(int)
        self.internal: dict[str, list[Edge3]] = defaultdict(list)
        self.dep: dict[str, dict[str, list]] = {}                                 # block -> OTHER component -> [weight, edges] (either direction)
        self.own: dict[str, float] = defaultdict(float)                           # block -> weight of its edges inside its own component
        self.edges_used = 0
        get = comp.get
        for u, v, w in edges:
            cu, cv = get(u), get(v)
            if cu is None or cv is None or u == v:
                continue
            self.edges_used += 1
            if cu == cv:
                self.own[u] += w
                self.own[v] += w
                self.internal_w[cu] += w
                self.internal_n[cu] += 1
                self.internal[cu].append((u, v, w))
            else:
                for b, other in ((u, cv), (v, cu)):
                    d = self.dep.get(b)
                    if d is None:
                        d = self.dep[b] = {}
                    cell = d.get(other)
                    if cell is None:
                        d[other] = [w, 1]
                    else:
                        cell[0] += w
                        cell[1] += 1
                key = (cu, cv)
                self.W[key] += w
                self.N[key] += 1
                self.cross[key].append((u, v, w))
                self.out_w[cu] += w
                self.in_w[cv] += w
        self.total = sum(self.W.values())

    def members(self, component: str) -> list[str]:
        if self._members is None:
            self._members = defaultdict(list)
            for b, c in self.comp.items():
                if c is not None:
                    self._members[c].append(b)
            for v in self._members.values():
                v.sort()
        return self._members.get(component, [])

    def cohesion(self, component: str) -> float | None:
        """internal / (internal + out + in); None for a component with no weighted edge at all."""
        i, o, n = self.internal_w.get(component, 0.0), self.out_w.get(component, 0.0), self.in_w.get(component, 0.0)
        return i / (i + o + n) if i + o + n > 0 else None

    def to_json(self) -> dict:
        return {"total": self.total, "edges_used": self.edges_used,
                "W": [{"from": a, "to": b, "W": w, "N": self.N[(a, b)]} for (a, b), w in sorted(self.W.items())],
                "out": dict(sorted(self.out_w.items())), "in": dict(sorted(self.in_w.items())),
                "internal": {c: {"weight": w, "edges": self.internal_n[c]} for c, w in sorted(self.internal_w.items())},
                "size": dict(sorted(self.size.items()))}
