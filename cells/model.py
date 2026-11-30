"""The inputs of the cell assignment and the doc grid they are placed in.

A *cell* is a (row, column) pair listed in hld.json. Its id is ``"<row>/<column>"``. *Doc order* is the HLD's own: rows by position,
and inside a row its columns by position.
"""
from __future__ import annotations

from dataclasses import dataclass, field

Edge = tuple[str, str, float]                  # (user, used, summed strength): the same triples as hld.known_edges


@dataclass(frozen=True)
class BlockInfo:
    id: str
    file: str = ""
    name_path: str = ""
    kind: str = ""
    start: int | None = None
    signature: str | None = None
    decorators: tuple[str, ...] = ()
    exported: bool = False
    callers: int = 0                           # known callers (indexing facts)
    is_test: bool = False
    status: str = "changed"                    # changed | context (one hop from a changed block, itself not changed)


@dataclass
class CellsInput:
    hld: dict                                  # hld.json: {"rows": [{id, name, position, columns: [{id, name, position, ...}]}], "columns": [...]}
    row_blocks: dict[str, set[str]]            # row id -> the blocks the row covers: its trace, or its marked blocks (foundation / cross-cutting)
    block_map: dict[str, str]                  # block -> component id | "conflict(a|b)" | "unmapped" (the column loop)
    blocks: dict[str, BlockInfo]               # the scope: changed blocks and their one-hop context
    edges: list[Edge]                          # known edges, not into a hub
    distance: dict[str, dict[str, int]] = field(default_factory=dict)      # row id -> block -> steps from the row's nearest trigger


@dataclass(frozen=True)
class Cell:
    row: str
    column: str
    row_name: str
    column_name: str
    row_position: int                          # 1-based rank in doc order
    column_position: int                       # 1-based rank inside the row
    order: int                                 # index in doc order over all cells

    @property
    def id(self) -> str:
        return f"{self.row}/{self.column}"


class Doc:
    """The grid hld.json defines: every cell, in doc order."""

    def __init__(self, hld: dict):
        def pos(x):
            return x.get("position") if isinstance(x.get("position"), int) else 10 ** 9
        self.cells: list[Cell] = []
        self.rows: list[str] = []
        seen: set[str] = set()
        for ri, r in enumerate(sorted((r for r in hld.get("rows", ()) if isinstance(r, dict) and r.get("id")), key=pos), 1):
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            self.rows.append(r["id"])
            columns, done = [], set()
            for c in sorted((c for c in r.get("columns", ()) if isinstance(c, dict) and c.get("id")), key=pos):
                if c["id"] not in done:
                    done.add(c["id"])
                    columns.append(c)
            for ci, c in enumerate(columns, 1):
                self.cells.append(Cell(r["id"], c["id"], str(r.get("name") or r["id"]), str(c.get("name") or c["id"]), ri, ci, len(self.cells)))
        self.by_pair = {(c.row, c.column): c for c in self.cells}
        self.by_id = {c.id: c for c in self.cells}

    def get(self, row: str, column: str) -> Cell | None:
        return self.by_pair.get((row, column))
