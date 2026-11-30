"""What the HLD call is built from (Phase 20's outputs plus the repository), as plain data.

Rows and columns are the two models; ``cells`` is grid.json's (row, column) block counts; ``row_deps`` / ``col_deps`` are the dependency
counts of hld/deps.py; ``docs`` are the repo's doc files. ``HldInputs`` knows nothing about files or the model: ``hld/load.py`` fills it.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dep:
    edges: int = 0                  # known block-to-block edges
    weight: float = 0.0             # their summed strength (edge kind x resolution)


@dataclass(frozen=True)
class RowIn:
    id: str
    name: str
    type: str                       # capability | system | foundation | cross_cutting
    description: str = ""
    triggers: int = 0
    trigger_summary: str = ""
    trace_blocks: int = 0           # blocks of the row's trace (foundation / cross_cutting: its marked blocks)
    changed_blocks: int = 0

    @property
    def changed_share(self) -> float:
        return self.changed_blocks / self.trace_blocks if self.trace_blocks else 0.0

    @property
    def rank(self) -> float:
        """changed share x trace size (so: the number of changed blocks, with the share kept for display)."""
        return self.changed_share * self.trace_blocks


@dataclass(frozen=True)
class ColIn:
    id: str
    name: str
    description: str = ""
    kind: str = "normal"            # normal | shared
    expected: tuple[str, ...] = ()  # the components this one is expected to use (the model's expected mappings from -> to)


@dataclass(frozen=True)
class DocIn:
    path: str
    tokens: int
    readme: bool = False
    text: str | None = None         # the whole text of a short README
    outline: tuple[tuple[int, str], ...] = ()      # (level, title)


@dataclass
class HldInputs:
    rows: list[RowIn]                                           # in the row model's order
    columns: list[ColIn]
    cells: dict[str, dict[str, tuple[int, int]]]                # row -> column -> (blocks, changed blocks), only non-zero cells
    row_deps: dict[tuple[str, str], Dep] = field(default_factory=dict)            # (A, B): A's trace uses blocks first owned by B
    col_deps: dict[str, dict[tuple[str, str], Dep]] = field(default_factory=dict)  # row -> (column, column): the first uses the second
    docs: list[DocIn] = field(default_factory=list)

    def ranked_rows(self) -> list[RowIn]:
        return sorted(self.rows, key=lambda r: (-r.rank, -r.trace_blocks, r.id))

    def row(self, rid: str) -> RowIn | None:
        return next((r for r in self.rows if r.id == rid), None)

    def column(self, cid: str) -> ColIn | None:
        return next((c for c in self.columns if c.id == cid), None)

    def columns_of(self, rid: str) -> list[str]:
        """The columns with at least one block in row ``rid`` (the only ones its order may list), by id."""
        return sorted(c for c, (n, _) in self.cells.get(rid, {}).items() if n > 0)

    def used_columns(self) -> set[str]:
        return {c for r in self.cells for c in self.columns_of(r)}

    def total_edges(self) -> tuple[int, int]:
        return (sum(d.edges for d in self.row_deps.values()), sum(d.edges for rd in self.col_deps.values() for d in rd.values()))


def trigger_summary(trigger_ids: list[str], infos: dict, top: int = 3) -> str:
    """``http_route /orders x2, scheduled jobs`` from the row's trigger blocks and the triggers' kinds and groups."""
    c = Counter((infos[t].kind, infos[t].group) for t in trigger_ids if t in infos)
    parts = [f"{k} {p}".strip() + (f" x{n}" if n > 1 else "") for (k, p), n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))]
    unknown = sum(1 for t in trigger_ids if t not in infos)
    if unknown:
        parts.append(f"{unknown} untyped")
    return ", ".join(parts[:top]) + (f", +{len(parts) - top} more kinds" if len(parts) > top else "")
