"""Build ``SectionsInput`` from a Phase 22 run (cells.json), the Phase 20 outputs and the indexing output of the same change.

    inp = inputs_from_run("runs/<id>", "index-out", repo_context, cfg)

Multi-cell blocks = the blocks cells.json lists in more than one cell. Everything else comes from the indexing edges (each has a source line),
the column map (``columns/final/block_map.json``: the fingerprints), rows.json / traces.json, and ``git diff -U0`` for the changed lines.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from changes.gitio import GitError, git
from rows import RowModel

from .config import SectionsConfig
from .fingerprints import CLASS_KINDS, THING_EDGE_KINDS, column_fingerprints, things_of_edge
from .model import BlockCtx, BlockMeta, Caller, Ref, SectionsInput

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.M)
_FILE = re.compile(r"^\+\+\+ b/(.+)$", re.M)


def changed_lines_by_file(repo_path: str, base: str, head: str) -> dict[str, frozenset[int]]:
    """File at HEAD -> the lines added or changed there (``git diff -U0``, renames followed)."""
    text = git(repo_path, "diff", "-U0", "--no-color", "-M", base, head, check=False).decode("utf8", "replace")
    out: dict[str, set[int]] = {}
    for part in re.split(r"^diff --git ", text, flags=re.M)[1:]:
        m = _FILE.search(part)
        if not m:
            continue
        lines = out.setdefault(m.group(1), set())
        for h in _HUNK.finditer(part):
            start, n = int(h.group(1)), int(h.group(2) if h.group(2) is not None else 1)
            lines.update(range(start, start + n))
    return {f: frozenset(v) for f, v in out.items()}


def multi_cell_blocks(cells_json: dict) -> dict[str, list[dict]]:
    """block -> its cells (``{id, row, column, home}``), only for the blocks in more than one cell."""
    by: dict[str, list[dict]] = {}
    for c in cells_json["cells"]:
        for e in c["blocks"]:
            by.setdefault(e["block"], []).append({"id": c["id"], "row": c["row"], "column": c["column"], "home": bool(e.get("home"))})
    return {b: sorted(cs, key=lambda x: (not x["home"], x["id"])) for b, cs in by.items() if len(cs) > 1}


def inputs_from_run(run_dir: str | Path, index_dir: str | Path, repo, cfg: SectionsConfig | None = None, cells_path: str | Path | None = None) -> SectionsInput:
    cfg = cfg or SectionsConfig()
    d = Path(run_dir)
    load = lambda p: json.loads(Path(p).read_text(encoding="utf8"))               # noqa: E731
    cells_json = load(cells_path or d / "cells.json")
    rows_json, traces = load(d / "rows/final_rows/rows.json"), load(d / "rows/final_rows/traces.json")
    model = RowModel.from_dict({"rows": rows_json["rows"]})
    row_blocks = {r.id: set(traces["rows"].get(r.id, ())) if r.type in ("capability", "system") else set(r.blocks) for r in model.rows}
    row_info = {r.id: (r.name, r.description) for r in model.rows}
    block_map = load(d / "columns/final/block_map.json")
    changed_json = load(Path(index_dir) / "changed.json")
    changed = {b for cb in changed_json["blocks"] for b in [cb.get("new_id") or (cb["id"] if cb.get("status") != "deleted" else None)] if b}

    blocks_all = repo.blocks

    def meta(bid: str) -> BlockMeta | None:
        b = blocks_all.get(bid)
        return None if b is None or b.get("start") is None else BlockMeta(bid, bid.split("::", 1)[0], b.get("name_path") or "", b.get("kind") or "",
                                                                         b["start"], b.get("end") or b["start"], b.get("signature"))

    # fingerprints: what the blocks of each column use
    uses: list[tuple[str, str, str]] = []
    for bid, comp in block_map.items():
        if comp == "unmapped" or comp.startswith("conflict("):
            continue
        for e in repo.graph.outgoing(bid, THING_EDGE_KINDS):
            if e.status not in ("known", "external"):
                continue
            tk = (blocks_all.get(e.target_block) or {}).get("kind") if e.target_block else None
            uses += [(comp, bid, t) for t in things_of_edge(e.target_external, e.target_block, tk)]
    fingerprints = column_fingerprints(uses, cfg.fingerprint_min_blocks, cfg.fingerprint_share)

    diff = {}
    if getattr(repo, "repo_path", None) and changed_json.get("base") and changed_json.get("head"):
        try:
            diff = changed_lines_by_file(repo.repo_path, changed_json["base"], changed_json["head"])
        except GitError:
            diff = {}

    ctxs: dict[str, BlockCtx] = {}
    metas: dict[str, BlockMeta] = {}
    for bid, cs in sorted(multi_cell_blocks(cells_json).items()):
        m = meta(bid)
        if m is None:
            continue
        metas[bid] = m
        refs: list[Ref] = []
        for e in repo.graph.outgoing(bid, THING_EDGE_KINDS):
            if e.line is None or e.status not in ("known", "external", "unknown", "ambiguous"):
                continue
            tm = meta(e.target_block) if e.target_block else None
            if tm is not None:
                metas[tm.id] = tm
            refs.append(Ref(e.line, e.kind, e.target_block, e.target_external, e.target_name or (tm.name_path if tm else None),
                            things_of_edge(e.target_external, e.target_block, tm.kind if tm else None)))
        callers = []
        for e in repo.graph.incoming(bid, ("call",)):
            if e.status == "known" and e.line is not None:
                cm = meta(e.source)
                if cm is not None:
                    metas[cm.id] = cm
                callers.append(Caller(e.source, e.source.split("::", 1)[0], e.line))
        rows = tuple(dict.fromkeys(c["row"] for c in cs))
        cols = tuple(dict.fromkeys(c["column"] for c in cs))
        status = "changed" if bid in changed else "context"
        ctxs[bid] = BlockCtx(bid, m.file, m.start, m.end, m.name_path, m.kind, cs[0]["column"], rows, tuple(c["id"] for c in cs), cs[0]["id"], status,
                             tuple(sorted(refs, key=lambda r: (r.line, r.kind, r.target or r.external or ""))),
                             tuple(sorted(set(callers), key=lambda c: (c.block, c.line))),
                             diff.get(m.file) if diff and status == "changed" else None, cols)
    doc_cells = frozenset(c["id"] for c in cells_json["cells"])
    mapped_cols = {b: c for b, c in block_map.items() if c != "unmapped" and not c.startswith("conflict(")}
    return SectionsInput(ctxs, repo.read_text, row_blocks, fingerprints, doc_cells, metas, row_info, class_table(repo), mapped_cols)


def class_table(repo) -> dict[str, tuple[frozenset[str], bool]]:
    """Class name -> (the names of all its ancestors in the repository, whether every base along the way was resolved to a class of the repository).
    Two classes with one name share an entry: the ancestors are merged and the entry is incomplete."""
    blocks = repo.blocks
    classes = {b: d for b, d in blocks.items() if d.get("kind") in CLASS_KINDS}
    memo: dict[str, tuple[frozenset[str], bool]] = {}

    def of(bid: str, seen: frozenset[str]) -> tuple[frozenset[str], bool]:
        if bid in memo:
            return memo[bid]
        anc: set[str] = set()
        complete = True
        for e in repo.graph.outgoing(bid, ("inheritance", "implements")):
            if e.target_block in classes and e.target_block not in seen:
                anc.add(_short(classes[e.target_block]))
                a, c = of(e.target_block, seen | {bid})
                anc |= a
                complete = complete and c
            else:
                complete = False
        memo[bid] = (frozenset(anc), complete)
        return memo[bid]

    out: dict[str, tuple[frozenset[str], bool]] = {}
    for bid, d in sorted(classes.items()):
        name = _short(d)
        if not name:
            continue
        anc, comp = of(bid, frozenset())
        if name in out:
            anc, comp = out[name][0] | anc, False
        out[name] = (anc, comp)
    return out


def _short(block: dict) -> str:
    return (block.get("name_path") or "").rsplit(".", 1)[-1]
