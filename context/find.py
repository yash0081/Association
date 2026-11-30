"""One-degree context: the undiffed blocks directly connected to each changed block (docs/spec_indexing.md,
"Finding one degree context blocks").

    changes = compute_changed_blocks(repo, Config(...))
    index   = SymbolIndex.build(RepoSnapshot.from_git(repo, revs))
    graph   = build_edges(index)
    result  = find_context(changes.blocks, index, graph, repo=repo)
    for b in result.of("py/app.py::total").context: print(b.block_id, b.direction, b.edge_kind, b.strength)

Rules
  * one hop only: the edges that touch the changed block, nothing transitive;
  * outgoing = targets of the block's edges, incoming = sources of the edges that point at it (the reverse index of
    the Phase 7 edge set); only status ``known`` counts, and an edge must have a strength above zero (so containment,
    weight 0 by default, never counts);
  * context blocks are *undiffed*: any block that is itself a changed block is left out;
  * an import edge to a whole file (its file-level block) is not context: the target would be the entire module;
  * rank = best edge strength, then number of edges between the two blocks, then block id (deterministic);
    keep the top ``limit`` (10); ``total`` / ``truncated`` say what the cut dropped;
  * hubs (Phase 9) are dropped before the cut through ``is_hub`` (a no-op until Phase 9 provides them).

Ripgrep fallback. The symbol table knows every mention in the files it indexed. When a changed block's name has NO
mention in the index at all, files the index never parsed (excluded directories, generated paths) might still
use it, so the name is searched with ripgrep; the matched files that were not indexed are parsed (only if there are at
most ``max_fallback_files`` of them) and a mention counts as a resolved caller when the name resolves to exactly this
block (same file, or through the caller's import). Those edges come from the symbol table, not Graphify, and are
marked ``via="ripgrep"``. A name the index has seen never triggers a search.

Deleted blocks have no block at HEAD, hence no known edge: they get an empty context and a note.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from adapter.schema import Edge
from edges import EdgeSet
from symbols.table import SymbolIndex

from .search import RipgrepSearcher, Searcher


@dataclass
class ContextConfig:
    limit: int = 10                      # context blocks kept per changed block
    max_fallback_files: int = 50         # parse at most this many unindexed matched files per searched name


def no_hubs(block_id: str) -> bool:
    """Hook for Phase 9: return True for a hub block. Nothing is a hub until then."""
    return False


@dataclass(frozen=True)
class ContextBlock:
    block_id: str
    file: str
    name_path: str
    block_kind: str                      # function | method | class | ... | file
    start: int | None
    end: int | None
    direction: str                       # outgoing | incoming | both
    edge_kind: str                       # kind of the strongest edge
    strength: float                      # strength of that edge
    line: int | None                     # its line (in the changed block when outgoing, in the context block when incoming)
    edge_count: int                      # edges between the two blocks (all of them known, strength > 0)
    via: str                             # edges | ripgrep
    edges: tuple[Edge, ...] = ()


@dataclass
class BlockContext:
    changed_id: str
    block_id: str | None                 # the block queried (None: deleted, or not an indexed block)
    context: list[ContextBlock] = field(default_factory=list)
    total: int = 0                       # candidates before the cut
    truncated: int = 0
    hubs_skipped: int = 0
    fallback: str | None = None          # "ripgrep: 2 file(s) parsed" / "skipped: ..."
    note: str = ""


@dataclass
class ContextResult:
    blocks: list[BlockContext] = field(default_factory=list)
    searched: list[str] = field(default_factory=list)        # names ripgrep ran for
    diagnostics: list[str] = field(default_factory=list)

    def of(self, changed_id: str) -> BlockContext:
        return next(b for b in self.blocks if b.changed_id == changed_id)


class _Cand:
    def __init__(self, block_id: str):
        self.block_id = block_id
        self.out: list[Edge] = []
        self.inc: list[Edge] = []
        self.via = "edges"


def find_context(changed: Sequence, index: SymbolIndex, graph: EdgeSet, cfg: ContextConfig | None = None, *,
                 repo: str | None = None, searcher: Searcher | None = None,
                 is_hub: Callable[[str], bool] = no_hubs) -> ContextResult:
    cfg = cfg or ContextConfig()
    res = ContextResult()
    searcher = searcher or RipgrepSearcher(index.snapshot, repo)
    meta = {b["id"]: (path, b) for path, rec in index.records.items() for b in rec.blocks}
    changed_ids = {x for cb in changed for x in (cb.id, cb.new_id) if x}
    cands: dict[str, dict[str, _Cand]] = {}
    fallback: dict[str, str] = {}                            # changed id -> name to search for

    for cb in changed:
        bc = BlockContext(changed_id=cb.id, block_id=None)
        res.blocks.append(bc)
        cands[cb.id] = {}
        if cb.status == "deleted":
            bc.note = "deleted: no block at HEAD, so no known edge"
            continue
        bid = cb.new_id or cb.id
        if bid not in meta:
            bc.note = f"not an indexed block (kind {cb.kind})"
            continue
        bc.block_id = bid
        mine = cands[cb.id]

        def add(other: str, e: Edge, outgoing: bool):
            if other == bid or other in changed_ids or other not in meta:
                return
            mine.setdefault(other, _Cand(other))
            (mine[other].out if outgoing else mine[other].inc).append(e)

        for e in graph.outgoing(bid):
            if _counts(e, graph) and e.target_block and not (e.kind == "import" and _is_file(e.target_block, meta)):
                add(e.target_block, e, True)
        for e in graph.incoming(bid):
            if _counts(e, graph) and not (e.kind == "import" and _is_file(e.source, meta)):
                add(e.source, e, False)

        name = meta[bid][1]["name"]
        if name and name not in index.mentions:
            fallback[cb.id] = name

    _ripgrep_fallback(fallback, cands, changed_ids, index, graph, cfg, searcher, res, meta,
                      {b.changed_id: b for b in res.blocks})

    for bc in res.blocks:
        ranked = []
        for c in cands.get(bc.changed_id, {}).values():
            edges = c.out + c.inc
            best = max(edges, key=lambda e: (graph.strength(e), e.kind, -(e.line or 0)))   # earliest line on ties
            path, b = meta[c.block_id]
            ranked.append(ContextBlock(
                block_id=c.block_id, file=path, name_path=b["name_path"], block_kind=b["kind"], start=b["start"],
                end=b["end"], direction="both" if c.out and c.inc else "outgoing" if c.out else "incoming",
                edge_kind=best.kind, strength=graph.strength(best), line=best.line, edge_count=len(edges), via=c.via,
                edges=tuple(edges)))
        kept = [r for r in ranked if not is_hub(r.block_id)]
        bc.hubs_skipped = len(ranked) - len(kept)
        kept.sort(key=lambda r: (-r.strength, -r.edge_count, r.block_id))
        bc.total = len(kept)
        bc.context = kept[:max(cfg.limit, 0)]
        bc.truncated = bc.total - len(bc.context)
    return res


def _counts(e: Edge, graph: EdgeSet) -> bool:
    return e.status == "known" and graph.strength(e) > 0


def _is_file(block_id: str, meta: dict) -> bool:
    return block_id in meta and meta[block_id][1]["kind"] == "file"


def _ripgrep_fallback(fallback, cands, changed_ids, index, graph, cfg, searcher, res, meta, by_changed) -> None:
    if not fallback:
        return
    files: dict[str, list[str]] = {}
    for cid, name in fallback.items():
        if name in files:
            continue
        res.searched.append(name)
        hits = [f for f in searcher.files_with(name) if f not in index.records]
        files[name] = hits
    parse = sorted({f for name, hits in files.items() if 0 < len(hits) <= cfg.max_fallback_files for f in hits})
    for cid, name in fallback.items():
        hits = files[name]
        if len(hits) > cfg.max_fallback_files:
            by_changed[cid].fallback = f"skipped: {len(hits)} unindexed files mention {name!r} (max {cfg.max_fallback_files})"
            res.diagnostics.append(f"{cid}: ripgrep fallback skipped, {len(hits)} files for {name!r}")
        elif hits:
            by_changed[cid].fallback = f"ripgrep: {len(hits)} unindexed file(s) mention {name!r}"
        else:
            by_changed[cid].fallback = f"ripgrep: no unindexed file mentions {name!r}"
    if not parse:
        return
    ext = index.extended(parse)
    new = set(parse) & set(ext.records)
    for f in new:                                            # blocks of the newly parsed files can now be context
        for b in ext.records[f].blocks:
            meta[b["id"]] = (f, b)
    for f in set(parse) - new:
        res.diagnostics.append(f"{f}: matched by ripgrep but could not be parsed")
    for cid, name in fallback.items():
        bid = by_changed[cid].block_id
        for caller in ext.callers_of(bid):
            m = caller.mention
            if m.file not in new or caller.match not in ("exact", "import") or caller.candidates != 1 \
                    or m.block_id in changed_ids or m.block_id == bid:
                continue
            e = Edge(source=m.block_id, target_block=bid, target_external=None, kind=m.kind, status="known",
                     line=m.line, graphify_relation="", graphify_confidence=None, graphify_confidence_score=None,
                     graphify_context=f"ripgrep fallback ({caller.match} match)")
            if graph.strength(e) <= 0 or m.block_id not in meta:
                continue
            c = cands[cid].setdefault(m.block_id, _Cand(m.block_id))
            c.inc.append(e)
            c.via = "ripgrep"
