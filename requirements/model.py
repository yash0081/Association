"""Inputs of the requirements phase and the per-cell documents the writer works from. Plain data."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

CALL_KINDS = ("call", "indirect_call", "type_ref", "inheritance", "implements")


@dataclass(frozen=True)
class CellSpec:
    id: str
    row: str
    column: str
    row_name: str
    column_name: str
    blocks: tuple[tuple[str, bool], ...] = ()          # (block id, is home) in the cell's order (phase 22)


@dataclass
class BlockDoc:
    id: str
    file: str
    start: int
    end: int
    name: str                                          # name path
    kind: str = "function"
    signature: str | None = None
    status: str = "changed"                            # changed | context
    changed_lines: frozenset[int] | None = None        # None: not known, a changed block is changed throughout


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    kind: str
    line: int | None
    hub: bool = False                                  # the target is a hub


@dataclass
class RequirementsInput:
    hld: dict                                          # hld.json: rows (with overview) and columns (with responsibility)
    cells: list[CellSpec]                              # doc order (phase 22 cells.json)
    blocks: dict[str, BlockDoc]
    text: Callable[[str], str | None]                  # file -> text at HEAD
    slices: dict[str, dict] = field(default_factory=dict)          # phase 24 slices.json block records
    annotations: dict[str, dict] = field(default_factory=dict)     # phase 24 annotations.json block records
    rows_info: dict[str, dict] = field(default_factory=dict)       # row id -> {description, triggers: [signature lines]}
    columns_info: dict[str, str] = field(default_factory=dict)     # column id -> description
    edges: list[Edge] = field(default_factory=list)                # known edges
    block_column: dict[str, str] = field(default_factory=dict)     # block -> column id (the column loop)
    signatures: dict[str, str | None] = field(default_factory=dict)  # block -> declaration signature, for edge targets outside the doc
    tests: frozenset[str] = frozenset()                            # test entry blocks
    hunks: dict[str, list[dict]] = field(default_factory=dict)     # file -> diff hunks {old_start, old_lines, new_start, new_lines}
    commits: dict[str, list[dict]] = field(default_factory=dict)   # block -> commits {sha, subject} that touched it in the change


@dataclass
class Item:
    """One citable thing in a cell: a slice revealed there, a whole block, or a reference (shown by signature and note only)."""
    id: str
    kind: str                                          # slice | block | reference
    block: str
    file: str
    start: int
    end: int
    name: str
    changed: bool
    required: bool                                     # changed and owning code in this cell: must be cited
    signature: str | None = None
    notes: list[str] = field(default_factory=list)
    context: list[dict] = field(default_factory=list)  # {start, end, names, text}: greyed, not citable
    code: str = ""                                     # the lines start..end (not for a reference)


@dataclass
class CellDoc:
    cell: CellSpec
    items: list[Item] = field(default_factory=list)
    links: list[str] = field(default_factory=list)     # collapsed sections revealed in earlier cells

    @property
    def required(self) -> list[Item]:
        return [i for i in self.items if i.required]

    @property
    def changed_count(self) -> int:
        return sum(1 for i in self.items if i.changed and i.kind != "reference")


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf8")).hexdigest()[:12]
