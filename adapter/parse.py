"""Parse one source file into our blocks: vendored Graphify (via ``adapt``) + the tree-sitter pass.

    parsed = parse_source("pkg/mod.py", source_bytes)

Graphify supplies the block set, kinds, edges and statuses (``adapter/graphify_adapter.py``); the tree-sitter pass
(``adapter/ts_pass.py``) supplies what Graphify cannot: end line, content hash, parameter-signature digest,
class/interface/type/enum kind, and declarations Graphify collapses (overloads) or skips (nested functions).

Identity key = ``<file>::<name path>``; when several declarations in the file share a name path (overloads,
getter/setter pairs, redefinitions) every one of them gets ``#sig:<param digest>`` appended (not a counter:
counters shift when an overload is inserted), and ``~<n>`` only if even the digest collides.
"""
from __future__ import annotations

import dataclasses
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import ts_pass
from .graphify_adapter import adapt
from .schema import Block, Edge, Unmapped


@dataclass
class ParsedFile:
    file: str
    language: str
    blocks: list[Block] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    unmapped: list[Unmapped] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    line_owner: list[str | None] = field(default_factory=list)      # per line: block id, None = file metadata
    tokens: dict[str, tuple[str, ...]] = field(default_factory=dict)  # block id -> own tokens (similarity)
    imports: list[tuple[int, str]] = field(default_factory=list)
    exports: list[tuple[int, str]] = field(default_factory=list)
    syntax_errors: bool = False


def _run_graphify(rel: str, source: bytes) -> dict:
    from vendor.graphify_core import extract       # local import: heavy, and keeps `import adapter` cheap

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)
        cwd = os.getcwd()
        os.chdir(root)
        try:
            return extract([target], root=root)
        finally:
            os.chdir(cwd)


def _match(graphify_blocks: list[Block], decls: list[ts_pass.Decl]) -> dict[int, Block]:
    """decl index -> Graphify block. Same name path (preferring the same start line), else same name + line."""
    out: dict[int, Block] = {}
    used: set[int] = set()
    for g in graphify_blocks:
        cands = [i for i, d in enumerate(decls) if i not in used and d.name_path == g.name_path]
        if not cands:
            leaf = g.name_path.rsplit(".", 1)[-1]
            cands = [i for i, d in enumerate(decls) if i not in used and d.name == leaf and d.node_line == g.start_line]
        if not cands:
            continue
        pick = next((i for i in cands if decls[i].node_line == g.start_line), cands[0])
        out[pick] = g
        used.add(pick)
    return out


def parse_source(rel: str, source: bytes) -> ParsedFile | None:
    """None when `rel` has no tree-sitter grammar in this slice (caller falls back to line-based blocks)."""
    facts = ts_pass.analyze(rel, source)
    if facts is None:
        return None
    pf = ParsedFile(file=rel, language=facts.language, syntax_errors=facts.errors,
                    imports=facts.imports, exports=facts.exports)

    result = _run_graphify(rel, source)
    if result.get("failed_sources"):
        pf.diagnostics.append(f"{rel}: Graphify extraction failed; blocks come from the tree-sitter pass only")
        adapted = None
    else:
        adapted = adapt(result)
        pf.diagnostics.extend(adapted.diagnostics)
        pf.unmapped = adapted.unmapped
    g_blocks = adapted.blocks if adapted else []
    g_file = next((b for b in g_blocks if b.kind == "file"), None)
    g_decls = [b for b in g_blocks if b.kind != "file"]

    # identity keys: base, plus #sig:<digest> for every member of a colliding group
    groups: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(facts.decls):
        groups[d.name_path].append(i)
    ids: dict[int, str] = {}
    for path, idxs in groups.items():
        base = f"{rel}::{path}"
        if len(idxs) == 1:
            ids[idxs[0]] = base
            continue
        seen: dict[str, int] = defaultdict(int)
        for i in idxs:
            key = f"{base}#sig:{facts.decls[i].digest}"
            seen[key] += 1
            ids[i] = key if seen[key] == 1 else f"{key}~{seen[key]}"

    matched = _match(g_decls, facts.decls)
    remap: dict[str, str] = {}
    for i, d in enumerate(facts.decls):
        g = matched.get(i)
        pf.blocks.append(Block(
            id=ids[i], file=rel, name_path=d.name_path, kind=d.kind, start_line=d.start, end_line=d.end,
            content_hash=d.content_hash, param_sig_digest=d.digest,
            graphify_id=g.graphify_id if g else None, origin="graphify" if g else "treesitter",
            decorators=d.decorators, exported=d.exported, signature=d.signature))
        pf.tokens[ids[i]] = d.tokens
        if g is not None:
            remap[g.id] = ids[i]
    for g in g_decls:
        if g.id not in remap:
            if not any(b.id == g.id for b in pf.blocks):
                pf.blocks.append(g)         # Graphify saw it, the tree-sitter pass did not: keep, flagged
            pf.diagnostics.append(f"{rel}: Graphify block {g.id} has no tree-sitter declaration (no end line/hash)")

    file_id = f"{rel}::"
    pf.blocks.insert(0, Block(
        id=file_id, file=rel, name_path="", kind="file", start_line=1, end_line=max(facts.line_count, 1),
        content_hash=facts.file_hash, param_sig_digest=None,
        graphify_id=g_file.graphify_id if g_file else None, origin="graphify" if g_file else "treesitter"))
    pf.tokens[file_id] = facts.file_tokens
    remap[file_id] = file_id

    def m(x: str | None) -> str | None:
        return remap.get(x, x) if x is not None else None

    if adapted:
        pf.edges = [dataclasses.replace(e, source=m(e.source), target_block=m(e.target_block),
                                        candidates=tuple(m(c) for c in e.candidates)) for e in adapted.edges]

    owner_ids = [ids[i] for i in range(len(facts.decls))]
    pf.line_owner = [None if o == ts_pass.META else file_id if o == ts_pass.FILE else owner_ids[o]
                     for o in facts.owner]
    return pf
