"""Symbol table: where every name is defined, where it is mentioned, and the reverse index.

    snap  = RepoSnapshot.from_git(repo, revs)              # base commit + PR changes overlaid
    index = SymbolIndex.build(snap, cache=ParseCache(dir))

    index.definitions_of("Account")   -> [(block id, file, line), ...]
    index.mentions_of("Account")      -> [(enclosing block id, line), ...]
    index.callers_of(block_id)        -> [Caller(mention, match, candidates), ...]     (the reverse index)
    index.tags_of("pkg/a.py")         -> FileTags  (name -> {module, internal|external|unknown})

Per-file work (cached by (path, git blob sha)): Graphify + the tree-sitter pass via ``adapter.parse_source``
(blocks -> definitions; call / type-ref / inheritance / implements / indirect-call edges -> mentions) and the import
bindings (``adapter.imports_pass``). That part depends on nothing but the file's own bytes, so a rerun re-parses only
files whose content changed. Everything that depends on OTHER files is recomputed on every build because it is cheap:
module resolution and internal/external tags (a new file can turn an external import internal), definitions by
name, and the reverse index.

Reverse index. A mention is (name, enclosing block, line[, receiver]). It points at
  exact    the block Graphify already resolved inside the file;
  import   definitions of that name inside the module its import resolves to (or that module's directory, to follow a
           re-exporting index file);
  name     otherwise: every definition with that name in the repo (``candidates`` says how many).
Mentions whose name (or receiver) is tagged external never enter the reverse index (``requests.get()`` is not a
call of the repo's own ``get``). Full edge resolution is a later phase; this is name-level.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Sequence

from adapter import parse_source
from adapter.edge_facts import extract_edge_facts
from adapter.imports_pass import Bindings, RawAlias, RawCall, RawImport, RawModule, extract_bindings
from adapter.ts_pass import language_of
from changes.segment import Config as ChangesConfig
from changes.segment import path_is_generated

from .resolve import SKIP_DIRS, ModuleResolver
from .snapshot import RepoSnapshot
from .tags import FileTags, UnresolvedImport, classify_unresolved_imports, tag_all

SCHEMA_VERSION = "symbols-6/graphify-290cacaf"
MENTION_KINDS = ("call", "type_ref", "inheritance", "implements", "indirect_call")


@dataclass
class IndexConfig:
    exclude_dirs: tuple[str, ...] = SKIP_DIRS
    exclude_generated_paths: bool = True       # dist/, build/, *_pb2.py, *.gen.* ... (path patterns only)


@dataclass
class FileRecord:
    path: str
    sha: str
    language: str
    blocks: list[dict]              # id, name, name_path, kind, start, end
    mentions: list[dict]            # name, block, line, kind, receiver, status, target_block
    bindings: dict                  # imports / modules / aliases
    diagnostics: list[str] = field(default_factory=list)
    heritage: list[dict] = field(default_factory=list)   # block (class), kind, name, root, text, line   (Phase 7)
    state: list[dict] = field(default_factory=list)      # key, scope, name, mode, block, line          (Phase 7)
    type_refs: list[dict] = field(default_factory=list)  # block, name, root, text, line (TypeScript)    (Phase 7)
    arg_refs: list[dict] = field(default_factory=list)   # block + ArgRef fields (passed into)           (Phase 9)

    def bindings_obj(self) -> Bindings:
        d = self.bindings
        return Bindings(d["language"], [RawImport(**i) for i in d["imports"]],
                        [RawModule(**m) for m in d["modules"]], [RawAlias(**a) for a in d["aliases"]],
                        [RawCall(**c) for c in d["module_calls"]])


class ParseCache:
    """(path, content sha) -> FileRecord, in memory and optionally on disk (one JSON file per key)."""

    def __init__(self, directory: str | Path | None = None):
        self.dir = Path(directory) if directory else None
        self.mem: dict[str, FileRecord] = {}
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(path: str, sha: str) -> str:
        return hashlib.sha256(f"{SCHEMA_VERSION}\0{path}\0{sha}".encode()).hexdigest()[:40]

    def get(self, path: str, sha: str) -> FileRecord | None:
        k = self.key(path, sha)
        if k in self.mem:
            return self.mem[k]
        if self.dir and (self.dir / f"{k}.json").exists():
            try:
                rec = FileRecord(**json.loads((self.dir / f"{k}.json").read_text()))
            except (ValueError, TypeError):
                return None
            self.mem[k] = rec
            return rec
        return None

    def put(self, rec: FileRecord) -> None:
        k = self.key(rec.path, rec.sha)
        self.mem[k] = rec
        if self.dir:
            (self.dir / f"{k}.json").write_text(json.dumps(asdict(rec)))


@dataclass(frozen=True)
class Definition:
    block_id: str
    file: str
    line: int
    kind: str
    name_path: str


@dataclass(frozen=True)
class Mention:
    name: str
    block_id: str                    # enclosing block
    file: str
    line: int
    kind: str                        # call | type_ref | inheritance | implements | indirect_call
    receiver: str | None
    status: str                      # resolution status Graphify reached inside this file alone
    target_block: str | None         # set when Graphify resolved it inside the file
    origin: str | None = None        # internal | external | unknown tag of the receiver/name; None = local/untagged
    origin_path: str | None = None   # repo path the tag resolved to

    def as_tuple(self) -> tuple[str, int]:
        return (self.block_id, self.line)


@dataclass(frozen=True)
class Caller:
    mention: Mention
    match: str                       # exact | import | name
    candidates: int                  # how many definitions the name matched (1 = unambiguous)


@dataclass
class BuildStats:
    parsed: list[str] = field(default_factory=list)       # files (re)processed this build
    cached: list[str] = field(default_factory=list)       # files served from the cache
    errors: dict[str, str] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)   # seconds: parse, tags, symbols (definitions + reverse index)


def _is_indexable(path: str, cfg: IndexConfig) -> bool:
    if language_of(path) is None:
        return False
    if any(part in cfg.exclude_dirs for part in path.split("/")[:-1]):
        return False
    return not (cfg.exclude_generated_paths and path_is_generated(path, ChangesConfig().generated_path_patterns))


def _block_at(pf, line: int, name: str):
    """Smallest declaration called `name` whose range contains `line` (a class keyword line may follow decorators)."""
    best = None
    for b in pf.blocks:
        if b.kind != "file" and b.start_line is not None and b.end_line is not None \
                and b.name_path.rsplit(".", 1)[-1] == name and b.start_line <= line <= b.end_line:
            if best is None or (b.end_line - b.start_line) < (best.end_line - best.start_line):
                best = b
    return best


def _edge_facts(path: str, data: bytes, pf) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Heritage and shared-state accesses (adapter/edge_facts.py), attributed to our blocks."""
    facts = extract_edge_facts(path, data)
    if facts is None:
        return [], [], [], []
    arg_refs = []
    for r in facts.arg_refs:
        owner = pf.line_owner[r.line - 1] if 0 < r.line <= len(pf.line_owner) else None
        if owner is not None:
            arg_refs.append({"block": owner, "callee": r.callee, "callee_root": r.callee_root,
                             "callee_text": r.callee_text, "position": r.position, "keyword": r.keyword,
                             "arg_text": r.arg_text, "line": r.line})
    type_refs = []
    for r in facts.type_refs:
        owner = pf.line_owner[r.line - 1] if 0 < r.line <= len(pf.line_owner) else None
        if owner is not None:
            type_refs.append({"block": owner, "name": r.name, "root": r.root, "text": r.text, "line": r.line})
    names = {b.name_path for b in pf.blocks}
    heritage = []
    for h in facts.heritage:
        cb = _block_at(pf, h.cls_line, h.cls_name)
        if cb is not None:
            heritage.append({"block": cb.id, "kind": h.kind, "name": h.name, "root": h.root, "text": h.text,
                             "line": h.line})
    state = []
    for a in facts.accesses:
        owner = pf.line_owner[a.line - 1] if 0 < a.line <= len(pf.line_owner) else None
        if owner is None:
            continue
        if a.scope == "attr":
            cb = _block_at(pf, a.cls_line, a.cls_name)
            if cb is None or f"{cb.name_path}.{a.name}" in names:      # not a class we know / it is a method
                continue
            key = f"attr:{cb.id}.{a.name}"
        else:
            key = f"global:{path}:{a.name}"
        state.append({"key": key, "scope": a.scope, "name": a.name, "mode": a.mode, "block": owner, "line": a.line})
    return heritage, state, type_refs, arg_refs


def build_record(path: str, sha: str, data: bytes) -> FileRecord:
    pf = parse_source(path, data)
    bindings = extract_bindings(path, data)
    blocks = {b.id: b for b in pf.blocks}
    mentions: list[dict] = []
    for e in pf.edges:
        if e.kind not in MENTION_KINDS:
            continue
        tgt = blocks.get(e.target_block) if e.target_block else None
        if tgt is not None:
            if not tgt.name_path:
                continue                                    # a module, not a named block
            name = tgt.name_path.rsplit(".", 1)[-1]
        else:
            name = e.target_name or e.target_external
        if not name or e.line is None:
            continue                                        # e.g. Graphify's nameless edge to a module id
        mentions.append({"name": name, "block": e.source, "line": e.line, "kind": e.kind, "receiver": e.receiver,
                         "status": e.status, "target_block": e.target_block})
    # Graphify records calls only inside function bodies (G9): add the module-scope call sites from the tree-sitter
    # pass, attributed to whichever block owns the line (the file-level block, or the decorated declaration).
    seen = {(m["name"], m["line"], m["block"]): m for m in mentions}
    for c in bindings.module_calls:
        owner = pf.line_owner[c.line - 1] if 0 < c.line <= len(pf.line_owner) else None
        if owner is None:
            continue
        if (c.name, c.line, owner) in seen:      # Graphify already has it (e.g. a decorator): just add the receiver
            if seen[(c.name, c.line, owner)]["receiver"] is None:
                seen[(c.name, c.line, owner)]["receiver"] = c.receiver
            continue
        m = {"name": c.name, "block": owner, "line": c.line, "kind": "call", "receiver": c.receiver,
             "status": "unknown", "target_block": None, "module_scope": True}
        seen[(c.name, c.line, owner)] = m
        mentions.append(m)
    heritage, state, type_refs, arg_refs = _edge_facts(path, data, pf)
    return FileRecord(
        path=path, sha=sha, language=pf.language, heritage=heritage, state=state, type_refs=type_refs, arg_refs=arg_refs,
        blocks=[{"id": b.id, "name": b.name_path.rsplit(".", 1)[-1], "name_path": b.name_path, "kind": b.kind,
                 "start": b.start_line, "end": b.end_line, "decorators": [list(d) for d in b.decorators],
                 "exported": b.exported, "signature": b.signature, "content_hash": b.content_hash} for b in pf.blocks],
        mentions=mentions, bindings=asdict(bindings), diagnostics=pf.diagnostics)


def _within(file: str, path: str) -> bool:
    return file == path or file.startswith(path.rstrip("/") + "/")


class SymbolIndex:
    def __init__(self):
        self.snapshot: RepoSnapshot | None = None
        self.records: dict[str, FileRecord] = {}
        self.tags: dict[str, FileTags] = {}
        self.definitions: dict[str, list[Definition]] = {}
        self.mentions: dict[str, list[Mention]] = {}
        self.reverse: dict[str, list[Caller]] = {}
        self.stats = BuildStats()
        self.diagnostics: list[str] = []
        self._cache: ParseCache = ParseCache()
        self._classifier = classify_unresolved_imports

    # ---- construction ------------------------------------------------------------------------------------
    @classmethod
    def build(cls, snapshot: RepoSnapshot, *, cache: ParseCache | None = None, cfg: IndexConfig | None = None,
              classifier: Callable[[Sequence[UnresolvedImport]], Sequence[str]] = classify_unresolved_imports
              ) -> "SymbolIndex":
        cfg, cache = cfg or IndexConfig(), cache or ParseCache()
        ix = cls()
        ix.snapshot, ix._cache, ix._classifier = snapshot, cache, classifier
        t0 = time.perf_counter()
        for path in snapshot.paths:
            if _is_indexable(path, cfg):
                ix._load(path)
        ix.stats.timings["parse"] = time.perf_counter() - t0
        ix._finish()
        return ix

    def _load(self, path: str) -> None:
        sha = self.snapshot.sha(path)
        rec = self._cache.get(path, sha)
        if rec is not None:
            self.stats.cached.append(path)
        else:
            try:
                rec = build_record(path, sha, self.snapshot.read(path))
            except Exception as e:                          # one bad file must not sink the index
                self.stats.errors[path] = f"{type(e).__name__}: {e}"
                return
            self._cache.put(rec)
            self.stats.parsed.append(path)
        self.records[path] = rec

    def _finish(self) -> None:
        resolver = ModuleResolver(self.snapshot)
        self.diagnostics.extend(resolver.diagnostics)
        t0 = time.perf_counter()
        self.tags = tag_all({p: r.bindings_obj() for p, r in self.records.items()}, resolver, self._classifier)
        t1 = time.perf_counter()
        self._assemble()
        self.stats.timings["tags"], self.stats.timings["symbols"] = t1 - t0, time.perf_counter() - t1

    def extended(self, paths: Sequence[str]) -> "SymbolIndex":
        """This index plus extra files the config left out (the ripgrep fallback parses matched files that were never
        indexed). Files already indexed, missing from the snapshot, or with no grammar are skipped. Records are shared;
        tags, definitions, mentions and the reverse index are recomputed."""
        ix = SymbolIndex()
        ix.snapshot, ix._cache, ix._classifier = self.snapshot, self._cache, self._classifier
        ix.records = dict(self.records)
        for path in paths:
            if path not in ix.records and self.snapshot.exists(path) and language_of(path) is not None:
                ix._load(path)
        ix._finish()
        return ix

    def _assemble(self) -> None:
        defs: dict[str, list[Definition]] = {}
        for path, rec in self.records.items():
            for b in rec.blocks:
                if b["kind"] != "file" and b["start"] is not None:
                    defs.setdefault(b["name"], []).append(
                        Definition(b["id"], path, b["start"], b["kind"], b["name_path"]))
        for lst in defs.values():
            lst.sort(key=lambda d: (d.file, d.line, d.block_id))
        self.definitions = defs

        mentions: dict[str, list[Mention]] = {}
        for path, rec in self.records.items():
            names = self.tags[path].names
            for m in rec.mentions:
                origin = origin_path = None
                if m["target_block"] is None:
                    t = names.get(m["receiver"]) if m["receiver"] else None
                    t = t or names.get(m["name"])
                    if t is not None:
                        origin, origin_path = t.tag, t.path
                mentions.setdefault(m["name"], []).append(Mention(
                    m["name"], m["block"], path, m["line"], m["kind"], m["receiver"], m["status"],
                    m["target_block"], origin, origin_path))
        for lst in mentions.values():
            lst.sort(key=lambda x: (x.file, x.line, x.block_id))
        self.mentions = mentions

        reverse: dict[str, list[Caller]] = {}
        for lst in mentions.values():
            for m in lst:
                if m.origin == "external":
                    continue
                if m.target_block:
                    reverse.setdefault(m.target_block, []).append(Caller(m, "exact", 1))
                    continue
                cands, match = defs.get(m.name, []), "name"
                if m.origin == "internal" and m.origin_path:
                    scoped = self.scoped_definitions(m.name, m.origin_path)
                    if scoped:
                        cands, match = scoped, "import"
                for d in cands:
                    reverse.setdefault(d.block_id, []).append(Caller(m, match, len(cands)))
        for lst in reverse.values():
            lst.sort(key=lambda c: (c.mention.file, c.mention.line, c.mention.block_id))
        self.reverse = reverse

    def scoped_definitions(self, name: str, origin_path: str | None) -> list[Definition]:
        """Definitions of `name` inside the module an import resolved to (or, to follow a re-exporting index file,
        inside that module's directory). Empty when there is no such scope."""
        if not origin_path:
            return []
        cands = self.definitions.get(name, [])
        parent = str(PurePosixPath(origin_path).parent)
        return [d for d in cands if _within(d.file, origin_path)] or \
               ([d for d in cands if _within(d.file, parent)] if parent != "." else [])

    # ---- queries -----------------------------------------------------------------------------------------
    def definitions_of(self, name: str) -> list[tuple[str, str, int]]:
        return [(d.block_id, d.file, d.line) for d in self.definitions.get(name, [])]

    def mentions_of(self, name: str) -> list[tuple[str, int]]:
        return [m.as_tuple() for m in self.mentions.get(name, [])]

    def callers_of(self, block_id: str) -> list[Caller]:
        return self.reverse.get(block_id, [])

    def tags_of(self, file: str) -> FileTags:
        return self.tags[file]
