"""End-to-end indexing run (docs/spec_indexing.md, "Incremental updates" + the stage order).

    summary = run_index(repo, out_dir, PipelineConfig(base="main", head="HEAD"))

Stage order (the spec's): changes (Phase 5) -> snapshot -> parse -> imports internal/external (tags) -> symbol table +
reverse index -> edge resolution -> per block facts -> manifests -> hubs -> triggers -> one-degree context (Phase 8) ->
agent cards -> BFS -> write -> initial context (Phase 13, no model). Outputs (JSON, in ``out_dir``): changed.json, blocks.json, edges.json, facts.json, triggers.json,
context.json, reach.json, labels.jsonl (every card + label), summary.json, and initial/context.json + initial/context.txt
(the compact repo summary the column loop starts from: folder tree, entry points, docs, glossary, stats).

Incremental rules and what implements them (state lives in ``cache_dir``, default ``<out_dir>/.cache``):

  changed file      its parse record is cached by (path, blob sha): only changed files are parsed again (``parse.reparsed``).
                    Tags, definitions and the reverse index are rebuilt from the records every run (cheap, and a new file
                    can turn an external import internal).
  edges             the whole edge set is reused when nothing it depends on changed (every indexed file's sha, the config
                    files Graphify reads, the set of paths module resolution can land on, every file's internal/external tags, the edge config). Otherwise
                    Graphify's cross-file passes rerun over the whole snapshot - they resolve some names globally, so a
                    partial rerun would not be exact - but its per-file pass is served from ``GraphifyCache`` for every
                    unchanged file (``edges.graphify``).
  manifest changed  the manifest step is cached on the shas of the files it reads (manifests, Dockerfiles, Procfiles,
                    workflows, Go/Rust sources) plus the block ids it resolves into; trigger marking runs every run (it
                    needs the edges) and is timed.
  dependencies      a changed manifest / lockfile (package.json, pyproject.toml, requirements*, Cargo.*, go.mod/sum, *.lock,
                    package-lock.json ...) is reported under ``incremental.dependency_files_changed``; tagging always reruns,
                    ``incremental.tag_changes`` lists the files whose name tags came out different, and the edge key
                    contains every file's tags, so a tag change reruns edge resolution.
  agent cards       labels are cached by content hash + pattern key (cards/cache.py): only new or changed roots reach the agent.
  hubs, BFS         recomputed every run (timed).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import posixpath
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cards import (AgentConfig, LabelCache, LabelConfig, Labeler, SelectConfig, classify_candidates, make_agent)
from changes import Config as ChangesConfig
from changes import compute_changed_blocks, gitio
from context import ContextConfig, find_context
from edges import EdgeConfig, build_edges, edgeset_from_json, edgeset_to_json
from edges.build import _is_config
from edges.gcache import GraphifyCache
from harness.initial_context import InitialContextConfig, build as build_initial, write_initial_context
from harness.repo import RepoContext
from facts import (Facts, HubConfig, TriggerConfig, build_block_facts, detect_hubs, detect_triggers, is_manifest_input,
                   manifests_from_json, manifests_to_json, parse_manifests)
from reach import ReachConfig, compute_reach, trigger_kinds
from symbols import IndexConfig, ParseCache, RepoSnapshot, SymbolIndex
from symbols.resolve import JS_EXTS
from symbols.table import SCHEMA_VERSION

PIPELINE_VERSION = "pipeline-1"
# the files module resolution can land on: a Procfile or a lockfile appearing never changes what an import resolves to
_RESOLVER_EXTS = {*JS_EXTS, ".py", ".pyi", ".go", ".rs"}
_DEP_NAMES = {"package.json", "pyproject.toml", "setup.py", "setup.cfg", "Cargo.toml", "Cargo.lock", "go.mod", "go.sum", "Pipfile",
              "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "Gemfile", "Gemfile.lock"}


def is_dependency_file(path: str) -> bool:
    base = posixpath.basename(path)
    return base in _DEP_NAMES or (base.startswith("requirements") and base.endswith(".txt")) or base.endswith(".lock")


@dataclass
class PipelineConfig:
    base: str | None = None
    head: str = "HEAD"
    target_branch: str = "main"
    agent: AgentConfig = field(default_factory=AgentConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    edges: EdgeConfig = field(default_factory=EdgeConfig)
    hubs: HubConfig = field(default_factory=HubConfig)
    triggers: TriggerConfig = field(default_factory=TriggerConfig)
    select: SelectConfig = field(default_factory=SelectConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    reach: ReachConfig = field(default_factory=ReachConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    graphify_cache: bool = True
    initial_context: InitialContextConfig = field(default_factory=InitialContextConfig)


def _h(*parts) -> str:
    h = hashlib.sha256(PIPELINE_VERSION.encode())
    for p in parts:
        h.update(b"\0" + (p if isinstance(p, bytes) else str(p).encode()))
    return h.hexdigest()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, **({"separators": (",", ":")} if compact else {"indent": 1})))
    os.replace(tmp, path)


class _Timer:
    def __init__(self):
        self.seconds: dict[str, float] = {}
        self.detail: dict[str, dict] = {}

    @contextmanager
    def stage(self, name: str):
        t = time.perf_counter()
        d: dict = {}
        try:
            yield d
        finally:
            self.seconds[name] = round(time.perf_counter() - t, 4)
            self.detail[name] = d


def _tags_digest(ix: SymbolIndex) -> dict[str, str]:
    out = {}
    for f, ft in ix.tags.items():
        rows = sorted((n, t.tag, t.path, t.module, t.imported) for n, t in ft.names.items())
        out[f] = hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()[:16]
    return out


def run_index(repo: str, out_dir: str, cfg: PipelineConfig | None = None, cache_dir: str | None = None,
              agent=None, capture: dict | None = None) -> dict:
    cfg = cfg or PipelineConfig()
    t_start = time.perf_counter()
    out, cache = Path(out_dir), Path(cache_dir) if cache_dir else Path(out_dir) / ".cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    tm = _Timer()
    prev = _read_json(cache / "state.json") or {}

    # ---- changes + snapshot -------------------------------------------------------------------------------
    with tm.stage("changes") as d:
        changes = compute_changed_blocks(repo, ChangesConfig(target_branch=cfg.target_branch, base=cfg.base, head=cfg.head))
        d.update(changed_blocks=len(changes.blocks), changed_files=len(changes.files))
    with tm.stage("snapshot") as d:
        revs = gitio.resolve_revs(repo, cfg.target_branch, cfg.base, cfg.head)
        snap = RepoSnapshot.from_git(repo, revs)
        d.update(files=len(snap.paths), overlaid=len(snap.overlaid))
    shas = {p: snap.sha(p) for p in snap.paths}

    # ---- parse / tags / symbol table ------------------------------------------------------------------------
    ix = SymbolIndex.build(snap, cache=ParseCache(cache / "parse"), cfg=cfg.index)
    for name in ("parse", "tags", "symbols"):
        tm.seconds[name] = round(ix.stats.timings.get(name, 0.0), 4)
    tm.detail["parse"] = {"indexed_files": len(ix.records), "reparsed": sorted(ix.stats.parsed), "from_cache": len(ix.stats.cached),
                          "errors": ix.stats.errors}
    tags = _tags_digest(ix)
    tag_changes = sorted(f for f in set(tags) | set(prev.get("tags", {})) if tags.get(f) != prev.get("tags", {}).get(f)) \
        if prev else []
    tm.detail["tags"] = {"files": len(tags), "changed_vs_last_run": len(tag_changes)}
    tm.detail["symbols"] = {"definitions": sum(len(v) for v in ix.definitions.values()),
                            "reverse_index_blocks": len(ix.reverse)}

    # ---- edges ---------------------------------------------------------------------------------------------------
    with tm.stage("edges") as d:
        configs = sorted(p for p in snap.paths if _is_config(p) and p not in ix.records)
        relevant = [p for p in snap.paths if p in ix.records or p in configs or posixpath.splitext(p)[1] in _RESOLVER_EXTS]
        key = _h(SCHEMA_VERSION, json.dumps(asdict(cfg.edges), sort_keys=True), "\n".join(relevant),
                 *[f"{p}={shas[p]}" for p in sorted(ix.records)], *[f"{p}={shas[p]}" for p in configs],
                 json.dumps(tags, sort_keys=True))
        cached = _read_json(cache / "edges.json")
        gcache = GraphifyCache(cache / "graphify") if cfg.graphify_cache else None
        if cached and cached.get("key") == key:
            graph = edgeset_from_json(cached["data"], cfg.edges)
            d.update(reused=True)
        else:
            graph = build_edges(ix, cfg.edges, gcache)
            _write_json(cache / "edges.json", {"key": key, "data": edgeset_to_json(graph)}, compact=True)
            d.update(reused=False)
            if gcache is not None:
                d["graphify"] = {"extracted": len(gcache.stats.extracted), "reused_per_file": len(gcache.stats.reused)}
        d["edges"] = len(graph.edges)

    # ---- facts: block facts, manifests, hubs, triggers ------------------------------------------------------------
    with tm.stage("block_facts") as d:
        blocks = build_block_facts(ix, graph)
        d["blocks"] = len(blocks)
    with tm.stage("manifests") as d:
        mkey = _h(*[f"{p}={shas[p]}" for p in snap.paths if is_manifest_input(p)],
                  *[f"{p}:{','.join(b['id'] for b in r.blocks)}" for p, r in sorted(ix.records.items())])
        mc = _read_json(cache / "manifests.json")
        if mc and mc.get("key") == mkey:
            manifests = manifests_from_json(mc["data"])
            d["reused"] = True
        else:
            manifests = parse_manifests(ix)
            _write_json(cache / "manifests.json", {"key": mkey, "data": manifests_to_json(manifests)})
            d["reused"] = False
        d.update(targets=len(manifests.targets), unresolved=len(manifests.unresolved))
    with tm.stage("hubs") as d:
        hubs = detect_hubs(graph, cfg.hubs)
        d["hubs"] = len(hubs.hubs)
    with tm.stage("triggers") as d:
        snap.prefetch(ix.records)                  # trigger detection reads every indexed file: one batched git read
        triggers = detect_triggers(ix, graph, blocks, manifests, cfg.triggers)
        facts = Facts(blocks, manifests, hubs, triggers)
        d["triggers"] = len(triggers.all)

    # ---- one-degree context (Phase 8) ---------------------------------------------------------------------------
    with tm.stage("context") as d:
        ctx = find_context(changes.blocks, ix, graph, cfg.context, repo=repo, is_hub=hubs.is_hub)
        d["searched_with_ripgrep"] = len(ctx.searched)

    # ---- agent cards ----------------------------------------------------------------------------------------------
    changed_ids = sorted({cb.new_id or (cb.id if cb.status != "deleted" else None) for cb in changes.blocks} - {None})
    agent = agent or make_agent(cfg.agent)
    with tm.stage("cards") as d:
        labeler = Labeler(agent, ix, cfg.labels, cache=LabelCache(str(cache / "labels.json")), log_path=str(out / "labels.jsonl"))
        cls = classify_candidates(ix, graph, facts, changed_ids, labeler, cfg.select)
        d.update(visited=len(cls.visited), candidates=len(cls.candidates), groups=len(cls.groups), cards=len(cls.cards),
                 agent=agent.name, agent_calls=labeler.stats["calls"], retries=labeler.stats["retries"],
                 rejected=labeler.stats["rejected"], cache_hits=labeler.stats["cache_hits"], confirmed=len(cls.confirmed))

    # ---- BFS --------------------------------------------------------------------------------------------------------
    with tm.stage("reach") as d:
        kinds = trigger_kinds(facts, cls.confirmed)
        reach = compute_reach(graph, kinds, hubs.is_hub, cfg.reach)
        d.update(triggers=len(kinds), blocks_reached=len(reach.blocks))

    # ---- outputs -----------------------------------------------------------------------------------------------------
    with tm.stage("write") as d:
        _write_outputs(out, repo, revs, changes, ix, graph, facts, ctx, cls, reach, kinds, cfg)
        d["dir"] = str(out)

    # ---- initial context for the agent loops (Phase 13, no model) --------------------------------------------------------
    with tm.stage("initial_context") as d:
        ic = build_initial(RepoContext(ix, graph, facts, repo, reach, cls.confirmed), cfg.initial_context)
        write_initial_context(ic, out / "initial")
        d.update(tokens=ic.tokens, glossary_terms=len(ic.glossary), expanded_folders=len(ic.folder_tree["expansion_order"]))

    # ---- incremental report -------------------------------------------------------------------------------------------
    old_files = prev.get("files", {})
    changed_since = sorted(p for p in set(shas) | set(old_files) if shas.get(p) != old_files.get(p)) if prev else []
    inc = {"previous_run": bool(prev), "changed_since_last_run": changed_since,
           "code_files_changed": [p for p in changed_since if p in ix.records or p in prev.get("indexed", [])],
           "manifest_files_changed": [p for p in changed_since if is_manifest_input(p)],
           "dependency_files_changed": [p for p in changed_since if is_dependency_file(p)],
           "tag_changes": tag_changes, "files_reparsed": sorted(ix.stats.parsed),
           "edges_reused": tm.detail["edges"]["reused"], "manifests_reused": tm.detail["manifests"]["reused"],
           "agent_calls": labeler.stats["calls"], "label_cache_hits": labeler.stats["cache_hits"]}
    _write_json(cache / "state.json", {"files": shas, "tags": tags, "indexed": sorted(ix.records)}, compact=True)

    summary = {
        "repo": repo, "base": revs.base, "head": revs.head, "base_desc": revs.base_desc, "pipeline": PIPELINE_VERSION,
        "files": {"in_snapshot": len(snap.paths), "indexed": len(ix.records), "changed_in_pr": len(changes.files),
                  "changed_blocks": len(changes.blocks)},
        "counts": {
            "blocks": sum(len(r.blocks) for r in ix.records.values()),
            "edges": len(graph.edges),
            "edges_by_kind": _count(graph.edges, lambda e: e.kind),
            "edges_by_status": _count(graph.edges, lambda e: e.status),
            "hubs": len(hubs.hubs), "manifest_targets": len(manifests.targets), "manifest_unresolved": len(manifests.unresolved),
            "triggers_by_level": _count(triggers.all, lambda t: t.level),
            "triggers_by_kind": _count(triggers.all, lambda t: t.kind),
            "candidates": len(cls.candidates), "groups": len(cls.groups), "cards": len(cls.cards),
            "confirmed_by_agent": len(cls.confirmed), "reach_triggers": len(kinds), "reach_blocks": len(reach.blocks),
        },
        "stages": {n: {"seconds": tm.seconds[n], **tm.detail.get(n, {})} for n in tm.seconds},
        "incremental": inc,
        "agent": {"name": agent.name, **labeler.stats, "cards_sent": len(cls.cards), "groups": len(cls.groups)},
        "total_seconds": round(time.perf_counter() - t_start, 3),
    }
    _write_json(out / "summary.json", summary)
    if capture is not None:                      # the live objects, for the agent harness (harness.RepoContext.from_capture)
        capture.update(index=ix, graph=graph, facts=facts, reach=reach, confirmed=cls.confirmed, changes=changes)
    return summary


def _count(items, key) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[key(x)] = out.get(key(x), 0) + 1
    return dict(sorted(out.items()))


def _write_outputs(out, repo, revs, changes, ix, graph, facts, ctx, cls, reach, kinds, cfg) -> None:
    _write_json(out / "changed.json", {
        "base": revs.base, "head": revs.head, "base_desc": revs.base_desc,
        "blocks": [dataclasses.asdict(b) for b in changes.blocks], "files": [dataclasses.asdict(f) for f in changes.files],
        "diagnostics": changes.diagnostics})
    _write_json(out / "blocks.json", [
        {"id": b["id"], "file": path, "name_path": b["name_path"], "kind": b["kind"], "start": b["start"], "end": b["end"],
         "content_hash": b.get("content_hash"), "signature": b.get("signature"), "decorators": b.get("decorators", []),
         "exported": b.get("exported", False), "language": rec.language}
        for path, rec in sorted(ix.records.items()) for b in rec.blocks], compact=True)
    _write_json(out / "edges.json", [{**dataclasses.asdict(e), "strength": graph.strength(e)} for e in graph.edges], compact=True)
    from facts import manifests_to_json as m2j
    _write_json(out / "facts.json", {
        "blocks": {bid: {"decorators": [dataclasses.asdict(d) for d in f.decorators], "exported": f.exported, "signature": f.signature,
                         "is_test_path": f.is_test_path, "is_generated_path": f.is_generated_path,
                         "passed_into": [dataclasses.asdict(p) for p in f.passed_into], "known_callers": f.known_callers,
                         "known_callers_non_test": f.known_callers_non_test}
                   for bid, f in sorted(facts.blocks.items()) if f.kind != "file"},
        "manifests": m2j(facts.manifests),
        "hubs": {"cutoff": facts.hubs.cutoff, "config": dataclasses.asdict(cfg.hubs),
                 "hubs": {b: dataclasses.asdict(h) for b, h in sorted(facts.hubs.hubs.items())}}}, compact=True)
    _write_json(out / "triggers.json", {
        "triggers": [dataclasses.asdict(t) for t in facts.triggers.all],
        "agent": {"candidates": [{"block_id": c.block_id, "level": c.level, "pattern_key": c.pattern_key} for c in cls.candidates],
                  "groups": [{"key": g.key, "members": [c.block_id for c in g.members], "representatives": [c.block_id for c in g.reps]}
                             for g in cls.groups],
                  "labels": cls.labels, "confirmed": {b: dataclasses.asdict(c) for b, c in sorted(cls.confirmed.items())}}})
    _write_json(out / "context.json", {"blocks": [{
        "changed_id": b.changed_id, "block_id": b.block_id, "total": b.total, "truncated": b.truncated, "hubs_skipped": b.hubs_skipped,
        "fallback": b.fallback, "note": b.note,
        "context": [{"block_id": c.block_id, "direction": c.direction, "edge_kind": c.edge_kind, "strength": c.strength,
                     "line": c.line, "edge_count": c.edge_count, "via": c.via} for c in b.context]} for b in ctx.blocks],
        "searched": ctx.searched})
    _write_json(out / "reach.json", {"trigger_kinds": kinds, "blocks": {
        b: {"triggers": r.triggers, "min_distance": r.min_distance, "kind_counts": r.kind_counts, "tests": r.tests,
            "test_count": r.test_count, "test_min_distance": r.test_min_distance} for b, r in sorted(reach.blocks.items())}},
        compact=True)
