"""Build the ``DocModel`` the correction loop starts from: from a phase 25 result in memory (``model_from_result``) or from a run directory's files
(``load_model``: hld.json, cells.json, sections.json, requirements.json; the code, edges and history come from ``requirements.inputs_from_run``)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from requirements import RequirementsInput
from requirements.writer import CellOut, TopOut

from .model import DocModel


def not_in_hld_of(problems: list[dict]) -> dict[str, dict]:
    """cells.json problems -> block -> {"missing": [cell ids], "placed": bool}."""
    return {p["block"]: {"missing": list(p["missing"]), "placed": bool(p.get("placed"))} for p in problems if p.get("kind") == "not_in_hld"}


def model_from_result(inp: RequirementsInput, res, nat: dict[str, dict] | None = None, section_recs: dict[str, dict] | None = None) -> DocModel:
    """``res``: a ``RequirementsResult`` (it carries the writer's statements and the row and column texts)."""
    members = {c.id: [(b, bool(h)) for b, h in c.blocks] for c in inp.cells}
    return DocModel(inp, copy.deepcopy(inp.hld), members, dict(res.outs), copy.deepcopy(res.top), dict(nat or {}), dict(section_recs or {}))


def _top_of(requirements: dict) -> TopOut:
    top = TopOut()
    for r in requirements.get("rows", ()):
        top.texts[r["hld_id"]], top.source[r["hld_id"]] = [r["text"]], r.get("source", "model")
    for c in requirements.get("columns", ()):
        top.texts[c["hld_id"]], top.source[c["hld_id"]] = list(c["statements"]), c.get("source", "model")
    return top


def _outs_of(requirements: dict) -> dict[str, CellOut]:
    out: dict[str, CellOut] = {}
    for c in requirements.get("cells", ()):
        stmts = [{"id": f"x{n}", "template": r["template"], "text": r["text"], "cites": [{"id": ct["id"], "lines": ct["lines"]} for ct in r["cites"]]}
                 for n, r in enumerate(c["requirements"], 1)]
        out[c["cell"]] = CellOut(c["cell"], stmts, c["source"], c.get("calls", 0), list(c.get("tiers", ())), list(c.get("problems", ())), c.get("stub_reason"))
    return out


def load_model(run_dir: str | Path, inp: RequirementsInput) -> DocModel:
    """The model of a finished phase 25 run in ``run_dir`` (``inp``: ``inputs_from_run(...)`` of the same run)."""
    d = Path(run_dir)
    load = lambda name: json.loads((d / name).read_text(encoding="utf8"))                    # noqa: E731
    cells_json = load("cells.json")
    members = {c.id: [(b, bool(h)) for b, h in c.blocks] for c in inp.cells}
    sections = {r["block"]: r for r in (load("sections.json").get("blocks", []) if (d / "sections.json").exists() else [])}
    return DocModel(inp, copy.deepcopy(inp.hld), members, _outs_of(load("requirements.json")), _top_of(load("requirements.json")),
                    not_in_hld_of(cells_json.get("problems", [])), sections)
