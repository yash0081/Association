"""Build ``SlicesInput`` from a run directory that holds ``cells.json`` (phase 22) and ``sections.json`` (phase 23), the indexing output of the same
change (``changed.json``) and the repository (file texts, block names).

    inp = inputs_from_run("runs/<id>", "index-out", repo_context)
"""
from __future__ import annotations

import json
from pathlib import Path

from changes.gitio import GitError
from sections.load import changed_lines_by_file, multi_cell_blocks

from .model import BlockIn, SlicesInput


def inputs_from_run(run_dir: str | Path, index_dir: str | Path, repo, cells_path: str | Path | None = None,
                    sections_path: str | Path | None = None) -> SlicesInput:
    d = Path(run_dir)
    load = lambda p: json.loads(Path(p).read_text(encoding="utf8"))               # noqa: E731
    cells_json = load(cells_path or d / "cells.json")
    sections_json = load(sections_path or d / "sections.json")
    changed_json = load(Path(index_dir) / "changed.json")
    changed = {b for cb in changed_json["blocks"] for b in [cb.get("new_id") or (cb["id"] if cb.get("status") != "deleted" else None)] if b}
    diff = {}
    if getattr(repo, "repo_path", None) and changed_json.get("base") and changed_json.get("head"):
        try:
            diff = changed_lines_by_file(repo.repo_path, changed_json["base"], changed_json["head"])
        except GitError:
            diff = {}
    cell_order = {c["id"]: i for i, c in enumerate(cells_json["cells"])}
    cell_info = {c["id"]: (c["row"], c.get("row_name") or c["row"]) for c in cells_json["cells"]}
    column_names = {c["column"]: c.get("column_name") or c["column"] for c in cells_json["cells"]}
    cells_of = multi_cell_blocks(cells_json)
    blocks: dict[str, BlockIn] = {}
    for rec in sections_json["blocks"]:
        bid = rec["block"]
        cs = cells_of.get(bid)
        if not cs:
            continue
        meta = repo.blocks.get(bid) or {}
        status = "changed" if bid in changed else "context"
        blocks[bid] = BlockIn(bid, rec["file"], rec["start"], rec["end"], rec["home"], tuple(c["id"] for c in cs), rec["column"],
                              meta.get("name_path") or bid.split("::", 1)[-1], rec["sections"], status,
                              diff.get(rec["file"]) if diff and status == "changed" else None, (rec.get("llm") or {}).get("calls", 0), rec.get("skipped"))
    return SlicesInput(blocks, cell_order, cell_info, repo.read_text, column_names)
