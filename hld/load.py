"""Build ``HldInputs`` from Phase 20's outputs (``runs/<id>/grid.json`` and the two loops' final files) and the indexed repository."""
from __future__ import annotations

import json
from pathlib import Path

from harness.repo import doc_sections
from harness.util import est_tokens

from .config import HldConfig
from .deps import Edge, column_dependencies, known_edges, row_dependencies
from .inputs import ColIn, DocIn, HldInputs, RowIn, trigger_summary


def build_inputs(grid: dict, row_blocks: dict[str, set[str]], block_map: dict[str, str], expected: list[tuple[str, str]], edges: list[Edge],
                 triggers: dict | None = None, docs: list[DocIn] | None = None) -> HldInputs:
    """The pure part. ``row_blocks``: row id -> the blocks the row covers, in the row model's order (grid.json's row order)."""
    triggers = triggers or {}
    exp: dict[str, list[str]] = {}
    for a, b in expected:
        exp.setdefault(a, []).append(b)
    rows = [RowIn(r["id"], r["name"], r["type"], r.get("description", ""), r.get("triggers", 0), trigger_summary(r.get("trigger_ids", []), triggers),
                  r.get("blocks", 0), r.get("changed_blocks", 0)) for r in grid["rows"]]
    cols = [ColIn(c["id"], c["name"], c.get("description", ""), c.get("kind", "normal"), tuple(exp.get(c["id"], ()))) for c in grid["columns"]]
    changed = grid.get("changed_cells", {})
    cells = {rid: {c: (n, changed.get(rid, {}).get(c, 0)) for c, n in cs.items() if n > 0} for rid, cs in grid["cells"].items()}
    ordered = {r["id"]: set(row_blocks.get(r["id"], ())) for r in grid["rows"]}
    return HldInputs(rows, cols, cells, row_dependencies(ordered, edges), column_dependencies(ordered, block_map, edges), docs or [])


def docs_from_repo(repo, cfg: HldConfig | None = None) -> list[DocIn]:
    cfg = cfg or HldConfig()
    out = []
    for p in repo.doc_files()[: cfg.max_doc_files]:
        text = repo.read_text(p) or ""
        tokens = est_tokens(text)
        readme = Path(p).name.lower().startswith("readme")
        secs = [s for s in doc_sections(text, p) if s.title != "(whole file)"]
        out.append(DocIn(p, tokens, readme, text.strip() if readme and tokens <= cfg.readme_tokens else None, tuple((s.level, s.title) for s in secs)))
    return out


def inputs_from_run(run_dir: str | Path, repo, cfg: HldConfig | None = None) -> HldInputs:
    """``run_dir``: a Phase 20 run (``runs/<id>``); ``repo``: the ``RepoContext`` of the same index (edges, triggers, docs)."""
    from rows import trigger_infos
    d = Path(run_dir)
    load = lambda p: json.loads((d / p).read_text(encoding="utf8"))               # noqa: E731
    grid = load("grid.json")
    rows_json, traces = load("rows/final_rows/rows.json"), load("rows/final_rows/traces.json")
    blocks = {}
    for r in rows_json["rows"]:
        blocks[r["id"]] = set(traces["rows"].get(r["id"], ())) if r["type"] in ("capability", "system") else set(r.get("blocks", ()))
    block_map = load("columns/final/block_map.json")
    expected = [(m["from"], m["to"]) for m in load("columns/final/model.json").get("expected_mappings", [])]
    edges = known_edges(repo.graph, repo.facts.hubs.is_hub)
    return build_inputs(grid, blocks, block_map, expected, edges, trigger_infos(repo), docs_from_repo(repo, cfg))
