"""Inputs and outputs of the section labeling. Everything here is plain data, so the labeling itself is a pure function of it.

A *multi-cell block* is a block that cells.json (Phase 22) places in more than one cell: one home cell and references elsewhere. All its cells
share one column (rows x one column), so its rows are what differ. ``BlockCtx.rows`` are those rows in doc order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

CALL_KINDS = ("call", "indirect_call")


@dataclass(frozen=True)
class Ref:
    """One reference from a block to something, on one line of that block (an indexing edge)."""
    line: int
    kind: str                                  # call | indirect_call | type_ref | inheritance | implements
    target: str | None = None                  # block id, when the edge is known
    external: str | None = None                # external name (``fastapi.FastAPI.get``), when it resolves outside the repo
    name: str | None = None                    # the name as written / the target's name path (for outlines)
    things: tuple[str, ...] = ()               # fingerprint keys: ``ext:<name>``, ``lib:<root>``, ``cls:<class block>``


@dataclass(frozen=True)
class Caller:
    """A known call site of the block: ``block`` calls it on ``line`` of ``file``."""
    block: str
    file: str
    line: int


@dataclass(frozen=True)
class BlockMeta:
    id: str
    file: str
    name_path: str
    kind: str
    start: int
    end: int
    signature: str | None = None


@dataclass
class BlockCtx:
    id: str
    file: str
    start: int
    end: int
    name_path: str
    kind: str                                  # function | method | class | ...
    column: str
    rows: tuple[str, ...]                      # doc order
    cells: tuple[str, ...]                     # cell ids, home first
    home: str
    status: str = "changed"                    # changed | context
    refs: tuple[Ref, ...] = ()
    callers: tuple[Caller, ...] = ()
    changed_lines: frozenset[int] | None = None        # None: not known (every line of a changed block then counts as changed)
    columns: tuple[str, ...] = ()                      # distinct columns across the block's cells, doc order

    @property
    def lines(self) -> int:
        return self.end - self.start + 1


@dataclass
class SectionsInput:
    blocks: dict[str, BlockCtx]                # the multi-cell blocks, by id
    text: Callable[[str], str | None]          # file path -> its text at HEAD
    row_blocks: dict[str, set[str]]            # row id -> the blocks the row covers (trace, or marked blocks)
    fingerprints: dict[str, frozenset[str]]    # column -> its fingerprint keys
    doc_cells: frozenset[str]                  # the cell ids of the HLD
    meta: dict[str, BlockMeta] = field(default_factory=dict)       # callees (and callers) for names and view_callee
    row_info: dict[str, tuple[str, str]] = field(default_factory=dict)         # row id -> (name, description)
    classes: dict[str, tuple[frozenset[str], bool]] = field(default_factory=dict)       # class name -> (ancestor names, chain fully resolved)
    block_columns: dict[str, str] = field(default_factory=dict)    # block id -> single mapped column (for multi-column block slicing)

    def __post_init__(self):
        self._rows_of: dict[str, frozenset[str]] | None = None

    def rows_of(self, block: str) -> frozenset[str]:
        if self._rows_of is None:
            acc: dict[str, set[str]] = {}
            for r, bs in self.row_blocks.items():
                for b in bs:
                    acc.setdefault(b, set()).add(r)
            self._rows_of = {b: frozenset(v) for b, v in acc.items()}
        return self._rows_of.get(block, frozenset())


@dataclass
class Sec:
    """A line range with the rows that execute it. ``rows`` None = UNKNOWN (not decided yet)."""
    start: int
    end: int
    rows: frozenset[str] | None
    method: str                                # level1 | default | llm | unknown
    evidence: str
    cond: str | None = None                    # the branch condition, for an arm
    column: str | None = None                  # set by the column split
    scope: frozenset[str] = frozenset()        # the rows that reach the enclosing section: what "all" means for an UNKNOWN one
    calls: tuple[str, ...] = ()

    @property
    def lines(self) -> int:
        return self.end - self.start + 1
