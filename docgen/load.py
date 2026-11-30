"""Build the ``RenderInput`` of a finished run: the static inputs (code, text, edges, tests, history) and the files of ``final_doc/``.

    ri = render_input(run_dir, final_dir, index_dir, repo, static, cfg, repo_info)
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from cells.load import scope_from_index
from changes.gitio import GitError, git
from requirements import RequirementsInput
from requirements.model import BlockDoc, CellSpec
from sections.load import changed_lines_by_file

from .render import RenderInput


def _load(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return default


def block_doc(repo, bid: str, changed: set[str], diff: dict[str, frozenset[int]]) -> BlockDoc | None:
    m = repo.blocks.get(bid)
    if not m or m.get("start") is None:
        return None
    file = bid.split("::", 1)[0]
    status = "changed" if bid in changed else "context"
    return BlockDoc(bid, file, m["start"], m.get("end") or m["start"], m.get("name_path") or bid.split("::", 1)[-1], m.get("kind") or "function", m.get("signature"), status,
                    diff.get(file) if diff and status == "changed" else None)


def spans_of(repo, files: set[str]) -> dict[str, list[tuple[int, int, str, str]]]:
    out: dict[str, list[tuple[int, int, str, str]]] = {}
    for b in repo.blocks.values():
        f = b["id"].split("::", 1)[0]
        if f in files and b.get("start") is not None:
            out.setdefault(f, []).append((b["start"], b.get("end") or b["start"], b["id"], b.get("kind") or ""))
    return {f: sorted(v) for f, v in out.items()}


def git_meta(repo_path: str | None, base: str | None, head: str | None, limit: int) -> dict:
    """Commits between base and head (newest first), by plain git; empty when there is no repository."""
    if not (repo_path and base and head):
        return {}
    try:
        raw = git(repo_path, "log", "--format=%H%x09%s", f"{base}..{head}", check=False).decode("utf8", "replace")
    except GitError:
        return {}
    commits = []
    for line in raw.splitlines():
        sha, _, subject = line.partition("\t")
        commits.append({"sha": sha, "subject": subject})
    return {"commits": commits[:limit], "commits_total": len(commits)}


def final_input(final_dir: str | Path, static: RequirementsInput, *, changed, diff=None, spans=None, supporting=(), meta=None, req_cfg=None, blocks_of=None) -> RenderInput:
    """The render input from the files of ``final_doc/`` and the static inputs, with no repository: ``changed`` (every changed block), ``diff`` (file -> changed lines),
    ``spans`` (file -> (start, end, block, kind)), ``supporting`` (phase 22), ``blocks_of(ids)`` (BlockDocs for blocks ``static`` lacks)."""
    fd = Path(final_dir)
    diff = diff or {}
    cells_json = _load(fd / "cells.json", {"cells": []})
    cells = [CellSpec(c["id"], c["row"], c["column"], c.get("row_name") or c["row"], c.get("column_name") or c["column"],
                      tuple((e["block"], bool(e.get("home"))) for e in c["blocks"])) for c in cells_json["cells"]]
    slices = {r["block"]: r for r in _load(fd / "slices.json", {"blocks": []})["blocks"]}
    annotations = {r["block"]: r for r in _load(fd / "annotations.json", {"blocks": []})["blocks"]}
    wanted = {b for c in cells for b, _ in c.blocks} | set(slices) | set(annotations) | set(changed) | {s["block"] for s in supporting}
    blocks = dict(static.blocks)
    if blocks_of is not None:
        blocks.update(blocks_of(sorted(wanted - set(blocks))))
    inp = dataclasses.replace(static, hld=_load(fd / "hld.json", static.hld), cells=cells, blocks=blocks, slices=slices, annotations=annotations)
    if spans is None:
        spans = {}
        for b in blocks.values():
            spans.setdefault(b.file, []).append((b.start, b.end, b.id, b.kind))
    return RenderInput(inp, _load(fd / "requirements.json", {"rows": [], "columns": [], "cells": []}), _load(fd / "links.json", {}),
                       (_load(fd / "interfaces.json", {"pairs": []}) or {}).get("pairs", []), _load(fd / "open_issues.json", {"issues": []}),
                       _load(fd / "accepted_issues.json", []), list(supporting), frozenset(changed), diff, spans, meta or {}, req_cfg)


def render_input(run_dir: str | Path, final_dir: str | Path, index_dir: str | Path, repo, static: RequirementsInput, req_cfg=None, repo_info: dict | None = None,
                 summary_commits: int = 20) -> RenderInput:
    """``static``: ``requirements.inputs_from_run(run_dir, index_dir, repo)`` of the same run; the HLD, cells, slices and annotations are replaced by the final ones."""
    info = repo_info or {}
    changed, _ = scope_from_index(index_dir)
    repo_path = getattr(repo, "repo_path", None)
    diff: dict[str, frozenset[int]] = {}
    changed_json = _load(Path(index_dir) / "changed.json", {})
    base, head = changed_json.get("base") or info.get("base"), changed_json.get("head") or info.get("head")
    if repo_path and base and head:
        try:
            diff = changed_lines_by_file(repo_path, base, head)
        except GitError:
            diff = {}
    supporting = list((_load(Path(run_dir) / "cells.json", {}) or {}).get("supporting", []))

    def blocks_of(ids):
        docs = (block_doc(repo, b, changed, diff) for b in ids)
        return {d.id: d for d in docs if d is not None}

    ri = final_input(final_dir, static, changed=changed, diff=diff, supporting=supporting, req_cfg=req_cfg, blocks_of=blocks_of)
    ri.spans = spans_of(repo, set(diff) | {b.file for b in ri.inp.blocks.values()})
    repo_name = Path(info["repo"]).name if info.get("repo") else None
    short = lambda x: (x or "?")[:7]                                                          # noqa: E731
    ri.meta = {"title": f"Design doc: {repo_name + ' ' if repo_name else ''}{short(base)}..{short(head)}", "repo": repo_name, "base": short(base), "head": short(head),
               "files_changed": len(diff), **git_meta(repo_path, base, head, summary_commits)}
    return ri
