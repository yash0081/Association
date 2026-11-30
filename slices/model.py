"""Inputs and outputs of the slicing. Plain data.

*Doc order* of cells is the HLD's own (``SlicesInput.cell_order``: cell id -> index). A section (phase 23) is revealed in the first cell of its
cells in doc order; a *reveal* is a run of adjacent lines revealed in one cell.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class BlockIn:
    id: str
    file: str
    start: int
    end: int
    home: str                                  # home cell id
    cells: tuple[str, ...]                     # the cells the block is in (phase 22), home first
    column: str
    name: str                                  # name path, for the links (``OrderService.create``)
    sections: list[dict]                       # phase 23 sections: start, end, rows, all_rows, column, cells, method, evidence, condition?
    status: str = "changed"                    # changed | context
    changed_lines: frozenset[int] | None = None        # None: not known, every line of a changed block counts as changed
    llm_calls: int = 0                         # model calls phase 23 needed for this block
    kept_whole: str | None = None              # phase 23 reason, when it kept the block whole

    @property
    def lines(self) -> int:
        return self.end - self.start + 1


@dataclass
class SlicesInput:
    blocks: dict[str, BlockIn]
    cell_order: dict[str, int]                 # every HLD cell, in doc order
    cell_info: dict[str, tuple[str, str]]      # cell id -> (row id, row name)
    text: Callable[[str], str | None]          # file path -> its text at HEAD
    column_names: dict[str, str] = field(default_factory=dict)


@dataclass
class Reveal:
    id: str
    start: int
    end: int
    cell: str                                  # the cell it is revealed in
    needed_in: tuple[str, ...]                 # the cells that need these lines (doc order); ``cell`` is the first unless a small reveal was merged
    sections: list[dict]                       # the phase 23 sections it holds (start, end, method, evidence, rows)
    merged_small: bool = False
    context: list[dict] = field(default_factory=list)      # {start, end, names, from, from_cell}: definitions from other reveals, shown greyed, not owned

    @property
    def lines(self) -> int:
        return self.end - self.start + 1


def slice_id(block: str, start: int, end: int) -> str:
    """Block identity key + a hash of the line range: the same code in the same place gives the same id on every run."""
    return f"{block}#{hashlib.sha1(f'{start}-{end}'.encode()).hexdigest()[:8]}"
