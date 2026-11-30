"""Phase 22: put every block of the change (changed blocks and their one-hop context) into the cells of hld.json.

    res = asyncio.run(run_cells(llm, inputs_from_run(run_dir, index_dir, repo), CellsConfig(), out_dir=run_dir, budget=budget))
    # res.cells, res.home, res.supporting, res.problems  ->  <out_dir>/cells.json, cells_report.txt

Flow: natural cells from the rows and columns (cells/assign.py) -> the classifier for the blocks those cannot place (cells/classify.py) ->
the order inside every cell (cells/order.py) -> outputs. Problems are collected for the correction loop, nothing is forced anywhere:

  not_in_hld   a block's row x column cells are not (all) in the HLD; ``placed`` says whether it got a home in another of its natural cells
  unsure       the classifier said unsure, or never gave a valid answer
  cycle        the dependency inside a cell that was dropped to break a cycle
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .assign import Natural, natural_assignment
from .classify import SUPPORTING, UNSURE, ClassifyResult, build_items, classify
from .config import CellsConfig
from .model import Cell, CellsInput, Doc
from .order import order_cell

CELLS_VERSION = 1
_FAR = 10 ** 9


@dataclass
class Entry:
    block: str
    home: bool
    context: bool
    source: str                                 # natural | classifier
    home_cell: str                              # the block's home cell id (its own id when ``home``)
    distance: int | None = None

    def to_json(self) -> dict:
        return {"block": self.block, "home": self.home, "reference": not self.home, "context": self.context, "source": self.source,
                "home_cell": self.home_cell, "distance": self.distance}


@dataclass
class CellsResult:
    doc: Doc
    cells: dict[str, list[Entry]]               # cell id -> entries in order (every HLD cell is a key)
    home: dict[str, str]                        # block -> home cell id
    supporting: list[dict] = field(default_factory=list)
    problems: list[dict] = field(default_factory=list)
    classifier: dict = field(default_factory=dict)
    scope: dict = field(default_factory=dict)
    out_dir: Path | None = None

    def to_json(self) -> dict:
        cells = []
        for c in self.doc.cells:
            ents = self.cells.get(c.id, [])
            cells.append({"id": c.id, "row": c.row, "column": c.column, "row_name": c.row_name, "column_name": c.column_name,
                          "row_position": c.row_position, "column_position": c.column_position,
                          "counts": {"home": sum(e.home for e in ents), "reference": sum(not e.home for e in ents), "context": sum(e.context for e in ents)},
                          "blocks": [e.to_json() for e in ents]})
        return {"version": CELLS_VERSION, "scope": self.scope, "cells": cells, "home": dict(sorted(self.home.items())),
                "supporting": self.supporting, "problems": self.problems, "classifier": self.classifier}


def _uses(edges) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for u, v, w in edges:
        out.setdefault(u, {})[v] = w
    return out


async def run_cells(llm, inp: CellsInput, cfg: CellsConfig | None = None, out_dir=None, budget=None, prompt_dir=None) -> CellsResult:
    cfg = cfg or CellsConfig()
    doc = Doc(inp.hld)
    nat = natural_assignment(inp, doc)
    problems: list[dict] = []
    home: dict[str, Cell] = {}
    members: dict[str, dict[str, Entry]] = {c.id: {} for c in doc.cells}

    def add(b: str, cell: Cell, is_home: bool, source: str) -> None:
        dist = inp.distance.get(cell.row, {}).get(b)
        members[cell.id][b] = Entry(b, is_home, inp.blocks[b].status == "context", source, "", dist)

    for b, n in nat.items():
        if n.status == "placed":
            home[b] = n.cells[0]
            for i, c in enumerate(n.cells):
                add(b, c, i == 0, "natural")
        if n.missing:
            problems.append({"kind": "not_in_hld", "block": b, "status": inp.blocks[b].status, "missing": list(n.missing), "placed": n.status == "placed",
                             "reason": ("some of the block's cells are not in the HLD" if n.cells else
                                        "none of the block's cells is in the HLD: " + ", ".join(n.missing))})

    todo: dict[str, Natural] = {b: n for b, n in nat.items() if n.status == "ambiguous"}
    items, bare = build_items(inp, doc, todo, home)
    cres: ClassifyResult = await classify(llm, items, cfg, budget, prompt_dir)
    cres.stats["no_neighbor"] = len(bare)
    supporting: list[dict] = [{"block": b, "reason": "no placed neighbor to choose a cell from", "by": "no_neighbor", "flags": list(todo[b].flags)} for b in bare]
    for b, ch in sorted(cres.choices.items()):
        if ch.cell == SUPPORTING:
            supporting.append({"block": b, "reason": ch.reason, "by": ch.by, "flags": list(todo[b].flags)})
        elif ch.cell == UNSURE:
            problems.append({"kind": "unsure", "block": b, "status": inp.blocks[b].status, "reason": ch.reason, "by": ch.by, "flags": list(todo[b].flags)})
        else:
            chosen = [doc.by_id[ch.cell]] + [doc.by_id[e] for e in ch.also_cells if e in doc.by_id and e != ch.cell]
            chosen.sort(key=lambda c: c.order)
            home[b] = chosen[0]
            for i, c in enumerate(chosen):
                add(b, c, i == 0, "classifier")
    for cid, ents in members.items():
        for e in ents.values():
            e.home_cell = home[e.block].id

    uses = _uses(inp.edges)
    ordered: dict[str, list[Entry]] = {}
    for c in doc.cells:
        ents = members[c.id]
        dist = inp.distance.get(c.row, {})

        def key(b: str, dist=dist):
            bi = inp.blocks[b]
            return (dist.get(b, _FAR), bi.file or b.split("::", 1)[0], bi.start if bi.start is not None else 0, b)
        order, cut = order_cell(list(ents), uses, key)
        ordered[c.id] = [ents[b] for b in order]
        for u, v, w in cut:
            problems.append({"kind": "cycle", "cell": c.id, "source": u, "target": v, "weight": w,
                             "reason": f"{u} uses {v}, but a cycle made the order put {u} first"})
    kind_rank = {"not_in_hld": 0, "unsure": 1, "cycle": 2}
    problems.sort(key=lambda p: (kind_rank[p["kind"]], p.get("block", ""), p.get("cell", ""), p.get("source", "")))
    res = CellsResult(doc, ordered, {b: c.id for b, c in sorted(home.items())}, supporting, problems, cres.stats,
                      {"changed": sum(1 for b in inp.blocks.values() if b.status == "changed"),
                       "context": sum(1 for b in inp.blocks.values() if b.status == "context"), "blocks": len(inp.blocks),
                       "placed_by_rows_and_columns": sum(1 for n in nat.values() if n.status == "placed"),
                       "ambiguous": len(todo), "not_in_hld": sum(1 for n in nat.values() if n.status == "not_in_hld")})
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        res.out_dir = d
        (d / "cells.json").write_text(json.dumps(res.to_json(), indent=1, ensure_ascii=False) + "\n", encoding="utf8")
        (d / "cells_report.txt").write_text(report_text(res) + "\n", encoding="utf8")
    return res


def report_text(res: CellsResult) -> str:
    s, c = res.scope, res.classifier
    out = [f"cells: {s['blocks']} blocks ({s['changed']} changed, {s['context']} context) into {len(res.doc.cells)} HLD cells",
           f"  placed by rows and columns {s['placed_by_rows_and_columns']}, ambiguous {s['ambiguous']} "
           f"(classifier: {c.get('batches', 0)} batches, {c.get('calls', 0)} calls, {c.get('retried', 0)} blocks retried, {c.get('escalated', 0)} escalated, "
           f"{c.get('no_neighbor', 0)} without a placed neighbor, {c.get('not_reached_by_budget', 0)} left by the budget)",
           f"  supporting {len(res.supporting)}, home cells {len(res.home)}"]
    for cell in res.doc.cells:
        ents = res.cells.get(cell.id, [])
        out.append(f"  {cell.id}: {sum(e.home for e in ents)} home, {sum(not e.home for e in ents)} reference, {sum(e.context for e in ents)} context")
    out += [f"problem {p['kind']}: " + (p.get("block") or f"{p['source']} -> {p['target']} in {p['cell']}") + f" - {p['reason']}" for p in res.problems]
    return "\n".join(out)
