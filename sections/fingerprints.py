"""Column fingerprints: the libraries, types and classes that clearly belong to one column.

A *thing* is a key an edge can carry: ``ext:<external name>`` (``ext:sqlalchemy.orm.Session``), ``lib:<root>`` (``lib:sqlalchemy``) or
``cls:<class block id>`` (an internal class instantiated, subclassed or used as a type). A thing is a fingerprint of column C when at least
``min_blocks`` blocks of C use it and C holds at least ``share`` of all the (column-mapped) blocks that use it: "used mostly by one column".
Calling a *function* of another column is not using its fingerprint; only libraries, types and classes are things.
"""
from __future__ import annotations

from typing import Iterable

CLASS_KINDS = ("class", "interface", "type", "enum", "class_like")
THING_EDGE_KINDS = ("call", "indirect_call", "type_ref", "inheritance", "implements")


def things_of_edge(external: str | None, target_block: str | None, target_kind: str | None) -> tuple[str, ...]:
    out: list[str] = []
    if external:
        out += [f"ext:{external}", f"lib:{external.split('.', 1)[0]}"]
    if target_block and target_kind in CLASS_KINDS:
        out.append(f"cls:{target_block}")
    return tuple(out)


def column_fingerprints(uses: Iterable[tuple[str, str, str]], min_blocks: int = 2, share: float = 0.8) -> dict[str, frozenset[str]]:
    """``uses``: (column, block, thing) triples, one per use (duplicates are fine). Result: column -> its fingerprint things."""
    users: dict[str, dict[str, set[str]]] = {}
    for col, block, thing in uses:
        users.setdefault(thing, {}).setdefault(col, set()).add(block)
    out: dict[str, set[str]] = {}
    for thing, by_col in users.items():
        total = sum(len(b) for b in by_col.values())
        for col, blocks in by_col.items():
            if len(blocks) >= min_blocks and len(blocks) / total >= share:
                out.setdefault(col, set()).add(thing)
    return {c: frozenset(t) for c, t in sorted(out.items())}
