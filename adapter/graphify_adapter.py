"""Adapter: Graphify ``extract()`` output -> our blocks and edges.

Rules (decisions are the user's, from Phase 4; anything else is reported, not invented)
-------------------------------------------------------------------------------
Blocks
  * file node (label == basename of source_file)            -> kind "file" (the file-level block)
  * ``_callable_class`` node                                 -> "class" for .py/.js (those languages only
                                                                have classes); "class_like" for TS/TSX because
                                                                class, interface, type and enum all look the same
  * callable node that is the target of a ``method`` edge,
    or whose label starts with "."                            -> "method"
  * other callable node                                       -> "function"
  * rationale nodes (docstrings) are not blocks
  * any other node (module constant, enum member, field, external stub) is not a block. Edges that
    touch a non-block node it *owns* are folded into the owning block, per the spec's "module-level code
    belongs to the file-level block" rule.
  * identity key = "<file>::<name path>", plus "#sig:<digest>" only when a digest is available
Edges
  * relation -> kind: contains/method -> containment, imports/imports_from/re_exports -> import,
    calls -> call, references/uses -> type_ref, inherits -> inheritance, implements -> implements,
    indirect_call -> indirect_call (its own kind; decided in Phase 5).
    Every other relation goes to ``AdaptResult.unmapped`` with a reason.
  * ``unresolved_calls`` (our local addition to the vendored pipeline) -> one ``call`` edge each, with
    no target block: status "unknown", or "ambiguous" (with candidate blocks when Graphify named them).
  * status: confidence AMBIGUOUS -> ambiguous; target outside the repo -> external;
    EXTRACTED/INFERRED -> known; anything else -> unknown.
  * ``line`` is Graphify's ``source_location`` ("L<n>") parsed to an int, else None.

Gaps. Closed in Phase 5: G4/G5 (unknown/ambiguous calls, via ``unresolved_calls``) and, in
``adapter/parse.py`` (tree-sitter pass, ``adapter/ts_pass.py``), G1 (end line, content hash), G2 (parameter
digest), G3 (class/interface/type/enum) and G8 (overloads). Still open (accepted): G6 external call /
inheritance targets, G7 original import specifier for external imports (``adapt`` alone leaves the
Phase-4 None fields; the enrichment lives in ``parse.py``). New in Phase 6: G9, Graphify records no calls
at module scope (only inside function bodies); ``adapter/imports_pass.py`` supplies them for the symbol table.
New in Phase 7: G10, Graphify drops dotted / TypeScript / external base classes and interfaces; G11, it emits no
type_ref edge for TypeScript annotations. ``adapter/edge_facts.py`` supplies both; ``edges/build.py`` uses them.
"""
from __future__ import annotations

import re
from pathlib import PurePosixPath

from .schema import AdaptResult, Block, Edge, Unmapped

RELATION_KIND = {
    "contains": "containment",
    "method": "containment",
    "imports": "import",
    "imports_from": "import",
    "calls": "call",
    "references": "type_ref",
    "inherits": "inheritance",
    "implements": "implements",
    "uses": "type_ref",             # decided (Phase 5): INFERRED import->class usage
    "re_exports": "import",         # decided (Phase 5)
    "indirect_call": "indirect_call",   # decided (Phase 5): its own kind
}
UNMAPPED_REASON = {
    "rationale_for": "docstring/comment link, not a code dependency",
}
# edges whose target may be a non-block member node owned by the source (enum member, field)
MEMBER_RELATIONS = {"contains", "method", "case_of", "defines"}
IMPORT_RELATIONS = {"imports", "imports_from"}
CLASS_ONLY_SUFFIXES = {".py", ".js", ".jsx", ".mjs", ".cjs"}
_LOC = re.compile(r"^L(\d+)(?:-L?(\d+))?$")
_LABEL = re.compile(r"^\.?(.*?)(?:\(\))?$")


def _parse_loc(value) -> tuple[int | None, int | None]:
    m = _LOC.match(str(value)) if value else None
    if not m:
        return None, None
    return int(m.group(1)), (int(m.group(2)) if m.group(2) else None)


def _name(label: str) -> str:
    return _LABEL.match(label).group(1)


def _identity(file: str, name_path: str, digest: str | None) -> str:
    return f"{file}::{name_path}" + (f"#sig:{digest}" if digest else "")


def adapt(graphify_result: dict) -> AdaptResult:
    nodes = {n["id"]: n for n in graphify_result["nodes"]}
    edges = graphify_result["edges"]
    out = AdaptResult()

    # ---- classify nodes ------------------------------------------------------------------
    method_targets = {e["target"] for e in edges if e["relation"] == "method"}
    kind_of: dict[str, str] = {}
    for nid, n in nodes.items():
        sf = n.get("source_file") or ""
        if n.get("file_type") == "rationale" or not sf:
            continue
        if n.get("label") == PurePosixPath(sf).name:
            kind_of[nid] = "file"
        elif n.get("_callable_class"):
            kind_of[nid] = "class" if PurePosixPath(sf).suffix.lower() in CLASS_ONLY_SUFFIXES else "class_like"
        elif n.get("_callable"):
            kind_of[nid] = "method" if (nid in method_targets or n["label"].startswith(".")) else "function"

    # ---- parents (for name paths and folding) ------------------------------------------------
    parent: dict[str, str] = {}
    for e in edges:
        if e["relation"] in MEMBER_RELATIONS and e["source"] in nodes and e["target"] in nodes:
            parent.setdefault(e["target"], e["source"])

    def owner_block(nid: str) -> str | None:
        """Nearest block that is `nid` or contains it; falls back to the file block of its file."""
        seen = set()
        cur = nid
        while cur is not None and cur not in seen:
            if cur in kind_of:
                return cur
            seen.add(cur)
            cur = parent.get(cur)
        sf = (nodes.get(nid) or {}).get("source_file")
        return next((i for i, k in kind_of.items() if k == "file" and nodes[i]["source_file"] == sf), None) if sf else None

    def name_path(nid: str) -> str:
        parts, cur, seen = [], nid, set()
        while cur in kind_of and kind_of[cur] != "file" and cur not in seen:
            seen.add(cur)
            parts.append(_name(nodes[cur]["label"]))
            cur = parent.get(cur)
            if cur is None:
                break
        return ".".join(reversed(parts))

    # ---- blocks ----------------------------------------------------------------------------
    block_id: dict[str, str] = {}
    for nid, kind in kind_of.items():
        n = nodes[nid]
        start, end = _parse_loc(n.get("source_location"))
        file = n["source_file"]
        bid = _identity(file, name_path(nid), None)
        block_id[nid] = bid
        out.blocks.append(Block(
            id=bid, file=file, name_path=name_path(nid), kind=kind, start_line=start,
            end_line=end, content_hash=None, param_sig_digest=None, graphify_id=nid,
        ))
        if start is None:
            out.diagnostics.append(f"block {bid}: Graphify gave no start line")
    seen_ids: dict[str, str] = {}
    for b in out.blocks:
        if b.id in seen_ids:
            out.diagnostics.append(
                f"identity collision {b.id}: graphify nodes {seen_ids[b.id]} and {b.graphify_id} "
                "(needs a parameter-signature digest, which Graphify does not provide)")
        seen_ids.setdefault(b.id, b.graphify_id)

    # ---- edges -----------------------------------------------------------------------------
    for e in edges:
        rel = e["relation"]
        kind = RELATION_KIND.get(rel)
        if kind is None and rel not in MEMBER_RELATIONS:
            out.unmapped.append(Unmapped(UNMAPPED_REASON.get(rel, f"relation {rel!r} has no kind in the spec"), e))
            continue
        src_node, tgt_node = nodes.get(e["source"]), nodes.get(e["target"])
        src = owner_block(e["source"]) if src_node is not None else None
        if src is None:
            out.unmapped.append(Unmapped("source is not a block and has no owning block", e))
            continue
        tgt_is_block = e["target"] in kind_of
        if rel in MEMBER_RELATIONS and not tgt_is_block and tgt_node is not None and tgt_node.get("source_file"):
            out.folded.append(e)      # member of a non-block node (constant, enum member, field)
            continue
        if kind is None:              # case_of / defines pointing at something else
            out.unmapped.append(Unmapped(f"relation {rel!r} has no kind in the spec", e))
            continue
        target_block = target_external = None
        if tgt_is_block:
            target_block = block_id[e["target"]]
        elif tgt_node is not None and not tgt_node.get("source_file"):
            target_external = tgt_node.get("label") or e["target"]      # external stub node: use its label
        elif tgt_node is None and rel in IMPORT_RELATIONS:
            target_external = e["target"]       # no node at all: only Graphify's normalised id (lossy, G7)
        elif tgt_node is not None:
            tb = owner_block(e["target"])       # non-block node in the repo -> its owning block
            if tb is None:
                out.unmapped.append(Unmapped("target is not a block and has no owning block", e))
                continue
            target_block = block_id[tb]
        else:
            out.diagnostics.append(f"dangling target {e['target']!r} on {rel} edge from {e['source']!r}")
        src_id = block_id[src]
        if target_block is not None and target_block == src_id and kind == "containment":
            out.folded.append(e)
            continue
        conf = e.get("confidence")
        if conf == "AMBIGUOUS":
            status = "ambiguous"
        elif target_external is not None:
            status = "external"
        elif target_block is not None and conf in ("EXTRACTED", "INFERRED"):
            status = "known"
        else:
            status = "unknown"
        line, _ = _parse_loc(e.get("source_location"))
        if line is None:
            out.diagnostics.append(f"{rel} edge {e['source']}->{e['target']}: Graphify gave no source line")
        out.edges.append(Edge(
            source=src_id, target_block=target_block, target_external=target_external, kind=kind,
            status=status, line=line, graphify_relation=rel, graphify_confidence=conf,
            graphify_confidence_score=e.get("confidence_score"), graphify_context=e.get("context"),
        ))

    # ---- unresolved calls (unknown / ambiguous) ----------------------------------------------
    for u in graphify_result.get("unresolved_calls", ()):
        src = owner_block(u["caller"]) if u["caller"] in nodes else None
        if src is None:
            out.diagnostics.append(f"unresolved call {u['callee']!r}: caller {u['caller']!r} is not a known block")
            continue
        line, _ = _parse_loc(u.get("source_location"))
        cands = tuple(sorted({block_id[ob] for c in u.get("candidates", ()) if c in nodes
                              and (ob := owner_block(c)) in block_id}))
        out.edges.append(Edge(
            source=block_id[src], target_block=None, target_external=None, kind="call",
            status="ambiguous" if u["status"] == "ambiguous" else "unknown", line=line,
            graphify_relation="calls", graphify_confidence=None, graphify_confidence_score=None,
            graphify_context=u.get("reason"), target_name=u["callee"], candidates=cands,
            receiver=u.get("receiver"),
        ))
    return out
