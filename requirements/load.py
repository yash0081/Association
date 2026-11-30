"""Build ``RequirementsInput`` from a run directory (``hld.json``, ``cells.json``, ``slices.json``, ``annotations.json``, the row and column final files), the indexing output of
the same change (``changed.json``) and the repository (file texts, block meta, known edges, tests, diff and history).

    inp = inputs_from_run("runs/<id>", "index-out", repo_context)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from changes.gitio import GitError, git
from sections.load import changed_lines_by_file

from .model import BlockDoc, CellSpec, Edge, RequirementsInput

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)
_FILE = re.compile(r"^\+\+\+ b/(.+)$", re.M)


def hunks_by_file(repo_path: str, base: str, head: str) -> dict[str, list[dict]]:
    """File at HEAD -> its diff hunks ``{old_start, old_lines, new_start, new_lines}`` (``git diff -U0``, renames followed)."""
    text = git(repo_path, "diff", "-U0", "--no-color", "-M", base, head, check=False).decode("utf8", "replace")
    out: dict[str, list[dict]] = {}
    for part in re.split(r"^diff --git ", text, flags=re.M)[1:]:
        m = _FILE.search(part)
        if not m:
            continue
        for h in _HUNK.finditer(part):
            out.setdefault(m.group(1), []).append({"old_start": int(h.group(1)), "old_lines": int(h.group(2) if h.group(2) is not None else 1),
                                                   "new_start": int(h.group(3)), "new_lines": int(h.group(4) if h.group(4) is not None else 1)})
    return out


def commits_of(repo_path: str, base: str, head: str, file: str, start: int, end: int) -> list[dict]:
    """The commits between base and head that touched the lines of a block (``git log -L``)."""
    try:
        raw = git(repo_path, "log", "--format=%H%x09%s", "-s", f"-L{start},{end}:{file}", f"{base}..{head}", check=False).decode("utf8", "replace")
    except GitError:
        return []
    out = []
    for line in raw.splitlines():
        sha, _, subject = line.partition("\t")
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            out.append({"sha": sha, "subject": subject})
    return out


def is_test_block(repo, bid: str) -> bool:
    bf = repo.facts.blocks.get(bid)
    if bf is None:
        return False
    name = ((repo.blocks.get(bid) or {}).get("name_path") or bid.split("::", 1)[-1]).split(".")[-1]
    return bool(getattr(bf, "is_test_path", False)) and getattr(bf, "kind", "function") not in ("file", "class") and name.lower().startswith("test")


def inputs_from_run(run_dir: str | Path, index_dir: str | Path, repo, hld_path: str | Path | None = None) -> RequirementsInput:
    from rows import trigger_infos
    from hld.inputs import trigger_summary

    d = Path(run_dir)
    load = lambda p: json.loads(Path(p).read_text(encoding="utf8"))               # noqa: E731
    optional = lambda p: load(p) if Path(p).exists() else {"blocks": []}           # noqa: E731
    hld = load(hld_path or d / "hld.json")
    cells_json = load(d / "cells.json")
    slices = {r["block"]: r for r in optional(d / "slices.json")["blocks"]}
    annotations = {r["block"]: r for r in optional(d / "annotations.json")["blocks"]}
    rows_json = load(d / "rows/final_rows/rows.json")
    grid = load(d / "grid.json") if (d / "grid.json").exists() else {"rows": [], "columns": []}
    block_map = load(d / "columns/final/block_map.json") if (d / "columns/final/block_map.json").exists() else {}
    changed_json = load(Path(index_dir) / "changed.json")
    changed = {b for cb in changed_json["blocks"] for b in [cb.get("new_id") or (cb["id"] if cb.get("status") != "deleted" else None)] if b}
    base, head = changed_json.get("base"), changed_json.get("head")
    repo_path = getattr(repo, "repo_path", None)
    diff, hunks = {}, {}
    if repo_path and base and head:
        try:
            diff, hunks = changed_lines_by_file(repo_path, base, head), hunks_by_file(repo_path, base, head)
        except GitError:
            pass

    cells = []
    for c in cells_json["cells"]:
        cells.append(CellSpec(c["id"], c["row"], c["column"], c.get("row_name") or c["row"], c.get("column_name") or c["column"],
                              tuple((e["block"], bool(e.get("home"))) for e in c["blocks"])))
    blocks: dict[str, BlockDoc] = {}
    wanted = {b for c in cells for b, _ in c.blocks} | set(slices) | set(annotations)
    for bid in sorted(wanted):
        m = repo.blocks.get(bid)
        if not m or m.get("start") is None:
            continue
        file = bid.split("::", 1)[0]
        status = "changed" if bid in changed else "context"
        blocks[bid] = BlockDoc(bid, file, m["start"], m.get("end") or m["start"], m.get("name_path") or bid.split("::", 1)[-1], m.get("kind") or "function",
                               m.get("signature"), status, diff.get(file) if diff and status == "changed" else None)
    commits = {}
    if repo_path and base and head:
        for bid, b in blocks.items():
            if b.status == "changed":
                commits[bid] = commits_of(repo_path, base, head, b.file, b.start, b.end)
    is_hub = repo.facts.hubs.is_hub
    edges = [Edge(e.source, e.target_block, e.kind, e.line, bool(is_hub(e.target_block))) for e in repo.graph.edges
             if e.status == "known" and e.target_block and e.target_block != e.source]
    signatures = {t: (repo.blocks.get(t) or {}).get("signature") for t in {e.target for e in edges}}
    tests = {t.block_id for t in repo.facts.triggers.all if t.kind == "test"} | {b for b in repo.blocks if is_test_block(repo, b)}
    infos = trigger_infos(repo)
    grid_rows = {r["id"]: r for r in grid["rows"]}
    rows_info = {r["id"]: {"description": r.get("description", ""), "triggers": [t for t in [trigger_summary(grid_rows.get(r["id"], {}).get("trigger_ids", []), infos)] if t]}
                 for r in rows_json["rows"]}
    columns_info = {c["id"]: c.get("description", "") for c in grid["columns"]}
    block_column = {b: c for b, c in block_map.items() if c != "unmapped" and not c.startswith("conflict(")}
    return RequirementsInput(hld, cells, blocks, repo.read_text, slices=slices, annotations=annotations, rows_info=rows_info, columns_info=columns_info, edges=edges,
                             block_column=block_column, signatures=signatures, tests=frozenset(tests), hunks=hunks, commits=commits)
