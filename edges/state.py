"""Shared state: writes and reads are recorded separately (``StateAccess``); every writer block gets an edge to every
other block that reads the same key (kind ``shared_state``, status known: both ends are blocks of the repo).

Keys: ``attr:<class block id>.<attribute>`` (class + attribute) and ``global:<file>:<name>`` (module + name).
The edge's ``line`` is the writer's first write, ``target_line`` the reader's first read.
"""
from __future__ import annotations

from dataclasses import dataclass

from adapter.schema import Edge


@dataclass(frozen=True)
class StateAccess:
    key: str
    mode: str           # write | read
    block: str
    file: str
    line: int


def collect_accesses(records, *, module_level_writes: bool = True) -> list[StateAccess]:
    out = []
    for path, rec in sorted(records.items()):
        for s in rec.state:
            if not module_level_writes and s["mode"] == "write" and s["scope"] == "global" \
                    and s["block"].endswith("::"):
                continue
            out.append(StateAccess(s["key"], s["mode"], s["block"], path, s["line"]))
    return out


def state_edges(accesses: list[StateAccess]) -> list[Edge]:
    writers: dict[str, dict[str, int]] = {}
    readers: dict[str, dict[str, int]] = {}
    for a in accesses:
        side = writers if a.mode == "write" else readers
        cur = side.setdefault(a.key, {})
        cur[a.block] = min(cur.get(a.block, a.line), a.line)
    edges = []
    for key in sorted(writers):
        for w, wl in sorted(writers[key].items()):
            for r, rl in sorted(readers.get(key, {}).items()):
                if w == r:
                    continue
                edges.append(Edge(
                    source=w, target_block=r, target_external=None, kind="shared_state", status="known", line=wl,
                    graphify_relation="", graphify_confidence=None, graphify_confidence_score=None,
                    graphify_context="tree-sitter: shared state", state_key=key, target_line=rl))
    return edges
