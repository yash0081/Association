"""Build ``CellsInput`` from a Phase 20 run, the HLD (Phase 21) and the indexing output of the same change.

    inp = inputs_from_run("runs/<id>", "index-out", repo_context)       # hld.json is read from runs/<id>/hld.json unless ``hld_path`` says otherwise

``index_dir`` is the pipeline's output directory: ``changed.json`` (the changed blocks) and ``context.json`` (their one-hop context). The scope
is the changed blocks plus the context blocks that are not changed themselves. ``repo`` supplies the known edges, the hubs and the block facts.
"""
from __future__ import annotations

import json
from pathlib import Path

from hld.deps import known_edges
from rows import RowModel, TraceIndex

from .model import BlockInfo, CellsInput


def scope_from_index(index_dir: str | Path) -> tuple[set[str], set[str]]:
    """(changed block ids at HEAD, context block ids that are not changed)."""
    d = Path(index_dir)
    changed_json = json.loads((d / "changed.json").read_text(encoding="utf8"))
    changed = {b for cb in changed_json["blocks"] for b in [cb.get("new_id") or (cb["id"] if cb.get("status") != "deleted" else None)] if b}
    context_json = json.loads((d / "context.json").read_text(encoding="utf8"))
    context = {c["block_id"] for bc in context_json["blocks"] for c in bc.get("context", ())} - changed
    return changed, context


def block_infos(repo, changed: set[str], context: set[str]) -> dict[str, BlockInfo]:
    out: dict[str, BlockInfo] = {}
    for status, ids in (("changed", changed), ("context", context)):
        for bid in sorted(ids):
            b = repo.blocks.get(bid)
            if b is None:
                continue
            f = repo.facts.blocks.get(bid)
            out[bid] = BlockInfo(bid, bid.split("::", 1)[0], b.get("name_path") or "", b.get("kind") or "", b.get("start"),
                                 (f.signature if f else None) or b.get("signature"), tuple(d.text for d in f.decorators) if f else (),
                                 bool(f.exported) if f else False, f.known_callers if f else 0, bool(f.is_test_path) if f else False, status)
    return out


def inputs_from_run(run_dir: str | Path, index_dir: str | Path, repo, hld_path: str | Path | None = None) -> CellsInput:
    d = Path(run_dir)
    load = lambda p: json.loads(Path(p).read_text(encoding="utf8"))               # noqa: E731
    hld = load(hld_path or d / "hld.json")
    rows_json, traces = load(d / "rows/final_rows/rows.json"), load(d / "rows/final_rows/traces.json")
    model = RowModel.from_dict({"rows": rows_json["rows"]})
    row_blocks = {r.id: set(traces["rows"].get(r.id, ())) if r.type in ("capability", "system") else set(r.blocks) for r in model.rows}
    changed, context = scope_from_index(index_dir)
    blocks = block_infos(repo, changed, context)
    index = TraceIndex(repo.graph, model.marked(), repo.facts.hubs.is_hub)
    distance: dict[str, dict[str, int]] = {}
    for r in model.traced:
        best: dict[str, int] = {}
        for t in r.triggers:
            for b, n in index.of(t).items():
                if b in blocks and n < best.get(b, n + 1):
                    best[b] = n
        distance[r.id] = best
    return CellsInput(hld, row_blocks, load(d / "columns/final/block_map.json"), blocks,
                      known_edges(repo.graph, repo.facts.hubs.is_hub), distance)
