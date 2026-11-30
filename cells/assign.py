"""Steps 1-4: which cells a block naturally belongs to, from the row loop and the column loop.

  1. rows of a block   every row whose cover holds it: a traced row's trace, a foundation / cross-cutting row's marked blocks. (A marked
                       block that is also the trigger of a trace is in both, as it is in grid.json.) No row at all = ``unreached``.
  2. column of a block the column loop's component; a conflict, an ``unmapped`` or a block the map does not list = ``ambiguous_column``.
  3. candidate cells   rows x column, only the cells hld.json lists. A block with both a row and a column whose cells are all missing from the
                       HLD is ``not_in_hld``: it is reported and left unplaced, never moved into another cell.
  4. home cell         the first candidate in doc order; the other candidates are references.

Blocks that are unreached or have an ambiguous column are not decided here: they go to the classifier (cells/classify.py).
"""
from __future__ import annotations

from dataclasses import dataclass

from .model import Cell, CellsInput, Doc


def component_of(block_map: dict[str, str], block: str) -> str | None:
    c = block_map.get(block)
    return None if c is None or c == "unmapped" or c.startswith("conflict(") else c


@dataclass(frozen=True)
class Natural:
    block: str
    rows: tuple[str, ...]
    column: str | None
    flags: tuple[str, ...]                    # unreached | ambiguous_column
    cells: tuple[Cell, ...]                   # natural cells that are in the HLD, doc order: cells[0] is the home cell
    missing: tuple[str, ...]                  # natural cell ids the HLD does not have

    @property
    def status(self) -> str:
        return "ambiguous" if self.flags else "placed" if self.cells else "not_in_hld"


def natural_assignment(inp: CellsInput, doc: Doc) -> dict[str, Natural]:
    rows_of: dict[str, list[str]] = {}
    for rid, blocks in inp.row_blocks.items():
        for b in blocks:
            rows_of.setdefault(b, []).append(rid)
    out: dict[str, Natural] = {}
    for b in sorted(inp.blocks):
        rows = tuple(rows_of.get(b, ()))
        col = component_of(inp.block_map, b)
        flags = (("unreached",) if not rows else ()) + (("ambiguous_column",) if col is None else ())
        cells: list[Cell] = []
        missing: list[str] = []
        if not flags:
            for r in rows:
                cell = doc.get(r, col)
                if cell is not None:
                    cells.append(cell)
                else:
                    missing.append(f"{r}/{col}")
        out[b] = Natural(b, rows, col, flags, tuple(sorted(cells, key=lambda c: c.order)), tuple(missing))
    return out
