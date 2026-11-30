"""Phase 25: requirements in EARS form, and all the links.

    res = asyncio.run(run_requirements(llm, inputs_from_run(run_dir, index_dir, repo), RequirementsConfig(), out_dir=run_dir, budget=budget))
    # res.requirements, res.links, res.interfaces, res.coverage  ->  requirements.json, links.json, interfaces.json, coverage.json, coverage.txt

Ids: row requirement ``R<n>`` (n = the row's place in the HLD), column responsibility ``C<m>``, cell requirement ``R<n>.C<m>.<k>``. The ids are given by code, in order;
the model's own ids are ignored. Flow: row requirements and column responsibilities (strong tier) -> the cell documents (phases 22-24) -> one cheap call per
cell in rank order (retry, escalate, stub: writer.py) -> links, interfaces, coverage (links.py, no model).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import RequirementsConfig
from .ears import check_parents
from .items import build_cell_docs
from .links import forward_index, history, interfaces, item_hashes, mark_stale, reverse_index, tests_of, uses_links
from .model import CellDoc, RequirementsInput
from .writer import CellOut, TopOut, write_cells, write_top

REQUIREMENTS_VERSION = 1
TIER_OF = {"model": "cheap", "retry": "cheap", "strong": "strong", "stub": "stub"}


@dataclass
class RequirementsResult:
    requirements: dict
    links: dict
    interfaces: list[dict]
    coverage: dict
    docs: dict[str, CellDoc] = field(default_factory=dict)
    out_dir: Path | None = None
    outs: dict[str, CellOut] = field(default_factory=dict)       # the statements the writer gave, by cell (the correction loop starts from them)
    top: TopOut | None = None

    def cell_requirements(self) -> list[dict]:
        return [r for c in self.requirements["cells"] for r in c["requirements"]]


def _order(inp: RequirementsInput) -> tuple[list[dict], list[dict]]:
    """HLD rows by position and columns in the HLD's order; anything the cells name that the HLD lacks follows."""
    rows = sorted(inp.hld.get("rows", []), key=lambda r: (r.get("position", 0), r["id"]))
    cols = list(inp.hld.get("columns", []))
    have_r, have_c = {r["id"] for r in rows}, {c["id"] for c in cols}
    for c in inp.cells:
        if c.row not in have_r:
            rows.append({"id": c.row, "name": c.row_name, "type": "", "overview": ""})
            have_r.add(c.row)
        if c.column not in have_c:
            cols.append({"id": c.column, "name": c.column_name, "kind": "normal", "responsibility": ""})
            have_c.add(c.column)
    return rows, cols


def _cite(item_hash: dict[str, str], doc: CellDoc, c: dict) -> dict:
    item = next(i for i in doc.items if i.id == c["id"])
    return {"id": item.id, "kind": item.kind, "block": item.block, "file": item.file, "lines": c["lines"].strip().lstrip("L"), "hash": item_hash[item.id]}


def _top_inputs(inp: RequirementsInput, rows: list[dict], cols: list[dict]) -> tuple[list[dict], list[dict]]:
    row_in = [{"id": r["id"], "name": r.get("name", r["id"]), "type": r.get("type", ""), "overview": r.get("overview") or "",
               "description": (inp.rows_info.get(r["id"]) or {}).get("description", ""), "triggers": list((inp.rows_info.get(r["id"]) or {}).get("triggers", ()))} for r in rows]
    col_in = [{"id": c["id"], "name": c.get("name", c["id"]), "kind": c.get("kind", "normal"), "responsibility": c.get("responsibility") or "",
               "description": inp.columns_info.get(c["id"], "")} for c in cols]
    return row_in, col_in


def cell_record(c, o: CellOut, doc: CellDoc, prefix: str, row: str, column: str, hashes: dict[str, str], rank: int) -> tuple[dict, list[dict]]:
    """One cell's entry of requirements.json and its requirements, from the writer's statements (``o``); ids are ``<prefix>.<k>``."""
    mine = []
    for k, s in enumerate(o.statements, 1):
        cites, seen = [], set()
        for ct in s["cites"]:
            if ct["id"] not in seen:
                seen.add(ct["id"])
                cites.append(_cite(hashes, doc, ct))
        mine.append({"id": f"{prefix}.{k}", "cell": c.id, "template": s["template"], "text": s["text"].strip(), "cites": cites,
                     "parents": {"row": row, "column": column}, "tier": TIER_OF.get(o.source, "stub"), "status": "stub" if o.source == "stub" else "ok"})
    return ({"cell": c.id, "id": prefix, "row": row, "column": column, "source": o.source, "calls": o.calls, "tiers": o.tiers, "rank": rank,
             "changed_items": doc.changed_count, "problems": o.problems, "stub_reason": o.stub_reason, "requirements": mine}, mine)


async def run_requirements(llm, inp: RequirementsInput, cfg: RequirementsConfig | None = None, out_dir=None, budget=None, previous=None,
                           prompt_dir=None) -> RequirementsResult:
    """``previous``: a requirements.json (path, directory or dict) of an earlier run; its requirements that cite an item whose hash changed are listed as stale."""
    cfg = cfg or RequirementsConfig()
    rows, cols = _order(inp)
    row_in, col_in = _top_inputs(inp, rows, cols)
    top = await write_top(llm, row_in, col_in, cfg, budget, prompt_dir)
    docs = build_cell_docs(inp, cfg)
    texts = {c.id: (top.texts[c.row][0], " ".join(top.texts[c.column])) for c in inp.cells}
    outs, ranked = await write_cells(llm, docs, texts, cfg, budget, prompt_dir)
    return assemble(inp, cfg, docs, top, outs, ranked, out_dir, previous)


def assemble(inp: RequirementsInput, cfg: RequirementsConfig, docs: dict[str, CellDoc], top: TopOut, outs: dict[str, CellOut], ranked: list[str],
             out_dir=None, previous=None) -> RequirementsResult:
    """Everything after the model calls, by code: ids, cites with hashes, the checks of the parents, the links, the interfaces, the coverage, the files.
    ``top``: the row and column texts by HLD id (every row and column of the HLD); ``outs``: every cell's statements."""
    rows, cols = _order(inp)
    row_id = {r["id"]: f"R{n}" for n, r in enumerate(rows, 1)}
    col_id = {c["id"]: f"C{n}" for n, c in enumerate(cols, 1)}
    cell_ids = {c.id: f"{row_id[c.row]}.{col_id[c.column]}" for c in inp.cells}
    hashes = item_hashes(docs)
    row_reqs = [{"id": row_id[r["id"]], "hld_id": r["id"], "name": r.get("name", r["id"]), "template": "event", "text": top.texts[r["id"]][0],
                 "tier": "strong" if top.source[r["id"]] == "model" else "auto", "source": top.source[r["id"]]} for r in rows]
    col_reqs = [{"id": col_id[c["id"]], "hld_id": c["id"], "name": c.get("name", c["id"]), "template": "ubiquitous", "statements": top.texts[c["id"]],
                 "tier": "strong" if top.source[c["id"]] == "model" else "auto", "source": top.source[c["id"]]} for c in cols]
    problems: list[dict] = []
    cell_recs, reqs = [], []
    for c in inp.cells:
        o: CellOut = outs[c.id]
        rec, mine = cell_record(c, o, docs[c.id], cell_ids[c.id], row_id[c.row], col_id[c.column], hashes, ranked.index(c.id) + 1 if c.id in ranked else 0)
        reqs += mine
        cell_recs.append(rec)
        if o.source == "stub":
            problems.append({"kind": "stub", "cell": c.id, "reason": o.stub_reason, "problems": o.problems})
    for r in reqs:
        for msg in check_parents(r, set(row_id.values()), set(col_id.values())):
            problems.append({"kind": "parent", "message": msg})

    requirements = {"version": REQUIREMENTS_VERSION, "rows": row_reqs, "columns": col_reqs, "cells": cell_recs}
    stale: list[dict] = []
    if previous is not None:
        old = _load_previous(previous)
        marked = set(mark_stale(old, hashes))
        stale = [r for r in old if r["id"] in marked]
    tests, untested = tests_of(inp, reqs, cfg)
    uses = uses_links(inp, docs, reqs, cell_ids, cfg)
    links = {"version": REQUIREMENTS_VERSION, "requirement_to_items": forward_index(reqs), "item_to_requirements": reverse_index(reqs), "uses": uses, "tests": tests,
             "history": history(inp, reqs), "hashes": {k: hashes[k] for k in sorted(hashes)}, "stale": stale,
             "parents": {r["id"]: r["parents"] for r in reqs}}
    ifaces = interfaces(inp, col_id, cfg)
    coverage = _coverage(inp, docs, requirements, reqs, outs, untested, uses, ifaces, stale, problems, top)
    res = RequirementsResult(requirements, links, ifaces, coverage, docs, outs=outs, top=top)
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        res.out_dir = d
        dump = lambda name, data: (d / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf8")     # noqa: E731
        dump("requirements.json", requirements)
        dump("links.json", links)
        dump("interfaces.json", {"version": REQUIREMENTS_VERSION, "pairs": ifaces})
        dump("coverage.json", coverage)
        (d / "coverage.txt").write_text(report_text(coverage) + "\n", encoding="utf8")
    return res


def _load_previous(previous) -> list[dict]:
    if isinstance(previous, dict):
        data = previous
    else:
        p = Path(previous)
        data = json.loads((p / "requirements.json" if p.is_dir() else p).read_text(encoding="utf8"))
    return [dict(r) for c in data["cells"] for r in c["requirements"]]


def _coverage(inp, docs, requirements, reqs, outs, untested, uses, ifaces, stale, problems, top) -> dict:
    cited_by: dict[str, int] = {}
    for r in reqs:
        for c in r["cites"]:
            cited_by[c["id"]] = cited_by.get(c["id"], 0) + 1
    changed = [i for d in docs.values() for i in d.items if i.required]
    uncited = sorted(i.id for i in changed if i.id not in cited_by)
    cells = []
    for c in requirements["cells"]:
        d = docs[c["cell"]]
        need = [i.id for i in d.required]
        cells.append({"cell": c["cell"], "id": c["id"], "source": c["source"], "changed_items": len(need), "cited": sum(1 for i in need if i in cited_by), "requirements": len(c["requirements"])})
    by_source: dict[str, int] = {}
    for c in requirements["cells"]:
        by_source[c["source"]] = by_source.get(c["source"], 0) + 1
    return {"version": REQUIREMENTS_VERSION,
            "rows": {"total": len(requirements["rows"]), "auto": sum(1 for r in requirements["rows"] if r["source"] == "auto")},
            "columns": {"total": len(requirements["columns"]), "auto": sum(1 for r in requirements["columns"] if r["source"] == "auto")},
            "cells": {"total": len(cells), "by_source": dict(sorted(by_source.items())), "calls": sum(o.calls for o in outs.values()) + top.calls, "top_calls": top.calls},
            "requirements": len(reqs), "changed_items": len(changed), "changed_items_cited": len(changed) - len(uncited), "uncited_changed": uncited,
            "untested_requirements": untested, "uses_links": len(uses), "interface_pairs": len(ifaces), "interfaces": sum(p["count"] for p in ifaces),
            "stale": [r["id"] for r in stale], "problems": problems, "per_cell": cells}


def report_text(cov: dict) -> str:
    c = cov["cells"]
    out = [f"requirements: {cov['rows']['total']} rows ({cov['rows']['auto']} auto), {cov['columns']['total']} columns ({cov['columns']['auto']} auto), {c['total']} cells "
           + ", ".join(f"{k} {v}" for k, v in c["by_source"].items()) + f"; {cov['requirements']} cell requirements; {c['calls']} model calls ({c['top_calls']} for rows/columns)",
           f"changed blocks/slices cited: {cov['changed_items_cited']}/{cov['changed_items']}" + (f"  UNCITED: {', '.join(cov['uncited_changed'])}" if cov["uncited_changed"] else ""),
           f"links: {cov['uses_links']} cell-to-cell uses, {cov['interfaces']} interfaces in {cov['interface_pairs']} column pairs, "
           f"{len(cov['untested_requirements'])} of {cov['requirements']} requirements without a test, {len(cov['stale'])} possibly stale"]
    for r in cov["untested_requirements"]:
        out.append(f"  no test: {r}")
    for r in cov["stale"]:
        out.append(f"  possibly stale: {r}")
    for p in cov["problems"]:
        out.append(f"  problem: {p['kind']} " + (p.get("cell") or "") + " " + (p.get("reason") or p.get("message") or ""))
    return "\n".join(out)
