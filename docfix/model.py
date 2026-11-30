"""The doc model the correction loop works on, and the derived views (slices, cell documents) its checks read.

``DocModel`` holds what the loop can change: the HLD (rows, columns, the order of both), the members of every cell (block, home), the sections phase 23
found, the ``reslice`` overrides, every cell's requirement statements and the critic's findings. What it cannot change (blocks, code, edges, tests,
history) is the phase 25 ``RequirementsInput`` it was built on. A change is made on a ``copy()``; the old model is the revert.

``derive`` runs phase 24 (slices) and builds the phase 25 cell documents from the current members: pure code, no model call.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field

from cells.model import Doc
from requirements import RequirementsInput, build_cell_docs
from requirements.model import CellDoc, CellSpec
from requirements.writer import CellOut, TopOut
from slices import BlockIn, SlicesInput, run_slices
from slices.run import SlicesResult

from .config import DocFixConfig


class FixError(Exception):
    """A fix that cannot be made; the message goes back to the model."""


@dataclass
class Derived:
    doc: Doc
    cells: list[CellSpec]
    slices: SlicesResult
    inp: RequirementsInput
    docs: dict[str, CellDoc]


@dataclass
class DocModel:
    static: RequirementsInput                                   # blocks, text, edges, tests, history, row and column info (never changed)
    hld: dict
    members: dict[str, list[tuple[str, bool]]]                  # cell id -> (block, home) in the cell's order
    stmts: dict[str, CellOut]                                   # cell id -> the cell's requirement statements
    top: TopOut                                                 # row and column texts by HLD id
    nat: dict[str, dict] = field(default_factory=dict)          # block -> {"missing": [cell ids not in the HLD], "placed": bool} (phase 22 not_in_hld)
    section_recs: dict[str, dict] = field(default_factory=dict) # block -> its sections.json record
    force: dict[str, str] = field(default_factory=dict)         # block -> "slice" | "annotate" (reslice)
    critic: dict[str, dict] = field(default_factory=dict)       # cell id -> {"hash", "findings", "model"}
    _derived: Derived | None = field(default=None, repr=False, compare=False)

    def copy(self) -> "DocModel":
        return DocModel(self.static, copy.deepcopy(self.hld), {k: list(v) for k, v in self.members.items()}, {k: copy.copy(v) for k, v in self.stmts.items()},
                        copy.deepcopy(self.top), copy.deepcopy(self.nat), self.section_recs, dict(self.force), copy.deepcopy(self.critic))

    # -- the HLD ------------------------------------------------------------------------------------------------------------------
    @property
    def doc(self) -> Doc:
        return Doc(self.hld)

    def cell_ids(self) -> list[str]:
        return [c.id for c in self.doc.cells]

    def homes(self, block: str) -> list[str]:
        return [c for c, es in self.members.items() for b, h in es if b == block and h]

    def cells_of(self, block: str) -> list[str]:
        return [c for c, es in self.members.items() if any(b == block for b, _ in es)]

    def home_of(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for c in self.cell_ids():
            for b, h in self.members.get(c, ()):
                if h:
                    out.setdefault(b, c)
        return out

    # -- derived views ----------------------------------------------------------------------------------------------------------
    def derive(self, cfg: DocFixConfig) -> Derived:
        if self._derived is not None:
            return self._derived
        doc = self.doc
        ids = {c.id for c in doc.cells}
        cells = [CellSpec(c.id, c.row, c.column, c.row_name, c.column_name, tuple(self.members.get(c.id, ()))) for c in doc.cells]
        res = run_slices(self.slices_input(doc, ids), cfg.slices, force=self.force)
        inp = dataclasses.replace(self.static, hld=self.hld, cells=cells, slices={o.block: o.to_json() for o in res.sliced()},
                                  annotations={o.block: o.to_json() for o in res.annotated()})
        self._derived = Derived(doc, cells, res, inp, build_cell_docs(inp, cfg.requirements))
        return self._derived

    def slices_input(self, doc: Doc, ids: set[str]) -> SlicesInput:
        order = {c.id: i for i, c in enumerate(doc.cells)}
        by_block: dict[str, list[str]] = {}
        for c in doc.cells:
            for b, _ in self.members.get(c.id, ()):
                by_block.setdefault(b, []).append(c.id)
        blocks: dict[str, BlockIn] = {}
        for bid, cs in sorted(by_block.items()):
            rec, b = self.section_recs.get(bid), self.static.blocks.get(bid)
            if len(cs) < 2 or rec is None or b is None:
                continue
            home = next((c for c in cs if (bid, True) in self.members[c]), cs[0])
            secs = []
            for s in rec["sections"]:
                keep = [c for c in s.get("cells", ()) if c in cs]
                secs.append({**s, "cells": keep or [home]})
            blocks[bid] = BlockIn(bid, b.file, b.start, b.end, home, (home, *[c for c in cs if c != home]), rec["column"], b.name, secs, b.status,
                                  b.changed_lines, (rec.get("llm") or {}).get("calls", 0), rec.get("skipped"))
        info = {c.id: (c.row, c.row_name) for c in doc.cells}
        names = {c.column: c.column_name for c in doc.cells}
        return SlicesInput(blocks, order, info, self.static.text, names)

    def changed_blocks(self) -> list[str]:
        return sorted(b for b, d in self.static.blocks.items() if d.status == "changed")
