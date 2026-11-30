"""Edges between blocks: Graphify's cross-file resolvers (via our adapter) + what the symbol table and the tree add.

    ix    = SymbolIndex.build(snapshot)                  # Phase 6 tables
    graph = build_edges(ix)                              # every edge of the repo
    graph.outgoing("pkg/a.py::run", kinds=("call",))
    graph.strength(edge)                                 # kind weight x resolution

Resolution order (spec): what the syntax tree says -> same file -> follow imports -> receiver type for ``obj.method()``.
The first three and the receiver type for annotated / constructed receivers are Graphify's: the vendored
``extract()`` runs over the whole snapshot (it needs every file at once), ``adapter.adapt`` turns the result into our
edges, and its block ids are mapped onto the ids the symbol table already knows. We never override a target Graphify
resolved. What it could not resolve is settled with the Phase 6 tags, deterministically:

  external   the name / receiver is imported from a module that is not in the repo (``requests.get``), or is a language
             builtin used as a base class or type;
  known      Graphify did not resolve it but its import resolves into the repo and exactly ONE definition of the
             imported name lives there;
  ambiguous  several candidates (Graphify's own for calls; import-scoped definitions otherwise). Never one of them;
  unknown    everything else.

Things Graphify does not give, added from our parse: lines for edges that have none, source blocks for edges raised
inside a nested named function (Graphify attributes them to the enclosing block), containment for every block (also
nested functions and overloads), base classes / interfaces it drops (``edge_facts``), real external names for imports
(G7), and shared state.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from adapter.graphify_adapter import adapt
from adapter.schema import Edge
from symbols.resolve import SKIP_DIRS
from symbols.table import SymbolIndex
from vendor.graphify_core.base import _LANGUAGE_BUILTIN_GLOBALS, _PYTHON_BUILTIN_NAMES

from .config import EdgeConfig
from .state import StateAccess, collect_accesses, state_edges

# manifests / configs the vendored resolvers read to follow aliases and workspace packages
_CONFIG_NAMES = {"package.json", "pnpm-workspace.yaml", "pyproject.toml", "setup.py", "setup.cfg", "tsconfig.json",
                 "jsconfig.json"}
_NO_VALUE = (None, "*", "default")
_TYPE_KINDS = {"class", "class_like", "interface", "type", "enum"}
# type names TypeScript's standard library provides (lib.d.ts); external, like a builtin base class in python
TS_BUILTIN_TYPES = frozenset({
    "Array", "ReadonlyArray", "Promise", "PromiseLike", "Record", "Partial", "Required", "Readonly", "Pick", "Omit",
    "Exclude", "Extract", "NonNullable", "ReturnType", "Parameters", "ConstructorParameters", "InstanceType",
    "Awaited", "Map", "Set", "WeakMap", "WeakSet", "Date", "Error", "RegExp", "Function", "Object", "Symbol",
    "Iterable", "Iterator", "AsyncIterable", "AsyncIterator", "Generator", "ArrayLike", "Uppercase", "Lowercase",
    "Capitalize", "Uncapitalize", "ThisType", "TemplateStringsArray", "PropertyKey", "BigInt", "Buffer"})


def _is_config(path: str) -> bool:
    name = PurePosixPath(path).name
    return (name in _CONFIG_NAMES or (name.startswith(("tsconfig", "jsconfig")) and name.endswith(".json"))) \
        and not any(part in SKIP_DIRS for part in path.split("/")[:-1])


def run_graphify(files: dict[str, bytes], configs: dict[str, bytes], gcache=None) -> dict:
    """Vendored ``extract()`` over every file at once. In a throwaway directory, or, with a ``GraphifyCache``, in its stable
    work directory with the per-file pass served from the cache for every file that has not changed."""
    from vendor.graphify_core import extract
    from vendor.graphify_core import pipeline as gp

    if gcache is not None:
        root = gcache.sync(files, configs)
        shas = {rel: hashlib.sha256(data).hexdigest() for rel, data in {**configs, **files}.items()}
        original = gp._extract_sequential
        gp._extract_sequential = gcache.wrapper(original, shas, gcache.env_digest(files, configs))
        cwd = os.getcwd()
        os.chdir(root)
        try:
            return extract([root / p for p in sorted(files)], root=root)
        finally:
            os.chdir(cwd)
            gp._extract_sequential = original
            gcache.prune(set(files))
            gcache.save()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for rel, data in {**configs, **files}.items():
            f = root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        cwd = os.getcwd()
        os.chdir(root)
        try:
            return extract([root / p for p in sorted(files)], root=root)
        finally:
            os.chdir(cwd)


def compute_line(lines: list[str], start: int | None, end: int | None, name: str | None) -> int:
    """First line (1-based) in [start, end] that mentions `name` as a word; else `start`; else 1."""
    lo, hi = (start or 1), (end or len(lines))
    if name:
        pat = re.compile(rf"\b{re.escape(name)}\b")
        for i in range(max(lo, 1), min(hi, len(lines)) + 1):
            if pat.search(lines[i - 1]):
                return i
    return lo


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


@dataclass
class EdgeSet:
    cfg: EdgeConfig
    edges: list[Edge] = field(default_factory=list)
    accesses: list[StateAccess] = field(default_factory=list)       # shared-state writes and reads, separately
    diagnostics: list[str] = field(default_factory=list)
    _out: dict | None = field(default=None, repr=False)
    _in: dict | None = field(default=None, repr=False)
    _hubs: dict = field(default_factory=dict, repr=False)          # facts.hubs cache: HubConfig -> HubSet

    def _index(self):
        if self._out is None:
            self._out, self._in = defaultdict(list), defaultdict(list)
            for e in self.edges:
                self._out[e.source].append(e)
                if e.target_block:
                    self._in[e.target_block].append(e)
        return self._out, self._in

    def outgoing(self, block_id: str, kinds=None) -> list[Edge]:
        return [e for e in self._index()[0].get(block_id, []) if kinds is None or e.kind in kinds]

    def incoming(self, block_id: str, kinds=None) -> list[Edge]:
        return [e for e in self._index()[1].get(block_id, []) if kinds is None or e.kind in kinds]

    def strength(self, e: Edge) -> float:
        return self.cfg.strength(e)

    def counts(self) -> Counter:
        return Counter((e.kind, e.status) for e in self.edges)


def edgeset_to_json(g: EdgeSet) -> dict:
    return {"edges": [dataclasses.asdict(e) for e in g.edges], "accesses": [dataclasses.asdict(a) for a in g.accesses],
            "diagnostics": g.diagnostics}


def edgeset_from_json(d: dict, cfg: EdgeConfig) -> EdgeSet:
    edges = [Edge(**{**e, "candidates": tuple(e.get("candidates") or ())}) for e in d["edges"]]
    return EdgeSet(cfg, edges, [StateAccess(**a) for a in d["accesses"]], list(d["diagnostics"]))


class _Builder:
    def __init__(self, index: SymbolIndex, cfg: EdgeConfig, gcache=None):
        self.ix, self.cfg, self.gcache = index, cfg, gcache
        self.out = EdgeSet(cfg)
        self.blocks = {p: [b for b in r.blocks] for p, r in index.records.items()}       # file -> block dicts
        self.by_id = {b["id"]: b for bs in self.blocks.values() for b in bs}
        self.lines: dict[str, list[str]] = {}

    def note(self, msg: str) -> None:
        self.out.diagnostics.append(msg)

    def src_lines(self, path: str) -> list[str]:
        if path not in self.lines:
            try:
                self.lines[path] = self.ix.snapshot.read(path).decode("utf8", "replace").splitlines()
            except Exception:
                self.lines[path] = []
        return self.lines[path]

    # ---- graphify blocks -> our block ids ---------------------------------------------------------------------
    def block_map(self, gblocks) -> dict[str, str]:
        gmap: dict[str, str] = {}
        for gb in gblocks:
            if gb.kind == "file":
                gmap[gb.id] = f"{gb.file}::"
                continue
            cands = [b for b in self.blocks.get(gb.file, []) if b["name_path"] == gb.name_path and b["kind"] != "file"]
            if not cands:
                self.note(f"{gb.id}: Graphify block has no declaration in our parse; edges to it keep Graphify's id")
                continue
            gmap[gb.id] = min(cands, key=lambda b: abs((b["start"] or 0) - (gb.start_line or 0)))["id"]
        return gmap

    def innermost(self, file: str, line: int) -> dict | None:
        best = None
        for b in self.blocks.get(file, []):
            if b["kind"] != "file" and b["start"] is not None and b["end"] is not None and b["start"] <= line <= b["end"]:
                if best is None or (b["end"] - b["start"]) < (best["end"] - best["start"]):
                    best = b
        return best

    # ---- classification of names Graphify could not resolve ---------------------------------------------------
    def external_name(self, tag, text: str, root: str) -> str:
        rest = text.split(".", 1)[1] if "." in text and text.split(".", 1)[0] == root else None
        base = tag.module if tag.imported in _NO_VALUE else f"{tag.module}.{tag.imported}"
        return f"{base}.{rest}" if rest else base

    def same_file_defs(self, file: str, name: str, kinds=None) -> list[dict]:
        """Top-level declarations called `name` in `file`. Overloads share a name path and count as one target (the
        first declaration stands for them, as in Graphify)."""
        out = [b for b in self.blocks[file] if b["kind"] != "file" and b["name_path"] == name
               and (kinds is None or b["kind"] in kinds) and b["start"] is not None]
        return sorted(out, key=lambda b: b["start"])[:1]

    def classify(self, file: str, root: str, name: str, text: str, *, receiver: bool, kind: str,
                 same_file: bool = False):
        """-> (status, target_block, target_external, target_name, candidates). `same_file` adds the 'same file' step
        for references Graphify never saw (module scope, TypeScript types); for Graphify's own leftovers it would
        wrongly bind a shadowed name."""
        names = self.ix.tags[file].names
        tag = names.get(root)
        lang = self.ix.records[file].language
        builtins = _PYTHON_BUILTIN_NAMES if lang == "python" else (
            _LANGUAGE_BUILTIN_GLOBALS | TS_BUILTIN_TYPES if lang in ("typescript", "tsx") else _LANGUAGE_BUILTIN_GLOBALS)
        if tag is not None and tag.tag == "external":
            return "external", None, self.external_name(tag, text, root), None, ()
        if tag is None and same_file and not receiver:
            here = self.same_file_defs(file, name, _TYPE_KINDS if kind == "type_ref" else None)
            if here:
                return "known", here[0]["id"], None, None, ()
        if tag is not None and tag.tag == "internal" and not receiver:
            want = tag.imported if (root == name and tag.imported not in _NO_VALUE) else name
            seen: dict[tuple, str] = {}
            for d in self.ix.scoped_definitions(want, tag.path):       # overloads: one target per (file, name path)
                seen.setdefault((d.file, d.name_path), d.block_id)
            cands = sorted(seen.values())
            if len(cands) == 1:
                return "known", cands[0], None, None, ()
            if len(cands) > 1:
                return "ambiguous", None, None, name, tuple(cands)
            return "unknown", None, None, name, ()
        if tag is None and not receiver and kind != "call" and name in builtins:
            return "external", None, name, None, ()
        return "unknown", None, None, name, ()

    def dotted_root(self, file: str, line: int | None, name: str) -> tuple[str, str] | None:
        lines = self.src_lines(file)
        if line is None or not (0 < line <= len(lines)):
            return None
        m = re.search(rf"([A-Za-z_]\w*)((?:\.\w+)*)\.{re.escape(name)}\b", lines[line - 1])
        return (m.group(1), m.group(0)) if m else None

    # ---- per-edge refinement ----------------------------------------------------------------------------------
    def refine_import(self, e: Edge, file: str) -> Edge:
        if e.status != "external" or not e.target_external:
            return e
        rec = self.ix.records[file]
        b = rec.bindings
        at = [x["module"] for x in b["imports"] + b["modules"] if x["line"] == e.line and x["module"]]
        at = list(dict.fromkeys(at))
        want = _norm(e.target_external.removeprefix("ref_"))
        pick = at[0] if len(at) == 1 else next((m for m in at if _norm(m) == want), None) or \
            next((m for m in at if want and (want in _norm(m) or _norm(m) in want)), None)
        if pick is None:
            self.note(f"{file}:{e.line}: import of {e.target_external!r}: original specifier not found")
            return e
        mod = next((m for m in self.ix.tags[file].modules if m.module == pick and m.line == e.line), None) or \
            next((m for m in self.ix.tags[file].modules if m.module == pick), None)
        tag = mod.tag if mod else "unknown"
        if tag == "external":
            return dataclasses.replace(e, target_external=pick)
        if tag == "internal":
            self.note(f"{file}:{e.line}: Graphify saw {pick!r} as external, the tags resolve it into the repo")
        return dataclasses.replace(e, status="unknown", target_external=None, target_name=pick)

    def refine_ref(self, e: Edge, file: str, same_file: bool = False) -> Edge:
        """Edge without a target block (unknown / ambiguous call, external or unresolved stub)."""
        name = e.target_name or e.target_external
        if not name:
            return e
        if e.receiver:
            root, text, receiver = e.receiver, f"{e.receiver}.{name}", True
        else:
            dotted = None if name in self.ix.tags[file].names else self.dotted_root(file, e.line, name)
            root, text, receiver = (dotted[0], dotted[1], False) if dotted else (name, name, False)
        status, tb, ext, tn, cands = self.classify(file, root, name, text, receiver=receiver, kind=e.kind,
                                                   same_file=same_file)
        if status == "unknown":
            if e.target_block is None and e.target_external is not None:
                # Graphify's stub for a name it could not place is not evidence that the name is external
                return dataclasses.replace(e, status="unknown", target_external=None, target_name=name)
            return e                                        # nothing in the tags settles it: keep Graphify's answer
        return dataclasses.replace(e, status=status, target_block=tb, target_external=ext, target_name=tn,
                                   candidates=cands)

    # ---- the build --------------------------------------------------------------------------------------------
    def run(self) -> EdgeSet:
        ix = self.ix
        files = {p: ix.snapshot.read(p) for p in sorted(ix.records)}
        configs = {p: ix.snapshot.read(p) for p in ix.snapshot.paths if _is_config(p) and p not in files}
        result = run_graphify(files, configs, self.gcache)
        for failed in result.get("failed_sources", ()):
            self.note(f"Graphify extracted nothing from {failed}")
        adapted = adapt(result)
        self.out.diagnostics.extend(d for d in adapted.diagnostics if "no start line" not in d)
        gmap = self.block_map(adapted.blocks)

        def mp(x):
            return gmap.get(x, x) if x else x

        edges: list[Edge] = []
        for e in adapted.edges:
            if e.kind == "containment":
                continue                                    # derived below for every block
            src = mp(e.source)
            file = src.split("::", 1)[0]
            if file not in ix.records:
                continue
            e = dataclasses.replace(e, source=src, target_block=mp(e.target_block),
                                    candidates=tuple(mp(c) for c in e.candidates))
            if e.line is not None and e.kind != "import":
                inner = self.innermost(file, e.line)
                srcb = self.by_id.get(src)
                if inner and srcb and inner["id"] != src and (
                        inner["name_path"].startswith(srcb["name_path"] + ".") if srcb["name_path"]
                        else False):
                    e = dataclasses.replace(e, source=inner["id"])
            if e.kind == "import":
                e = self.refine_import(e, file)
            elif e.target_block is None:
                e = self.refine_ref(e, file)
            edges.append(e)

        edges = self.heritage(edges)
        edges.extend(self.derived_refs())
        edges.extend(self.containment())
        state = collect_accesses(ix.records, module_level_writes=self.cfg.module_level_writes)
        self.out.accesses = state
        edges.extend(state_edges(state))
        self.out.edges = self.finish(edges)
        return self.out

    def heritage(self, edges: list[Edge]) -> list[Edge]:
        """Base classes / interfaces: keep Graphify's resolved edges, replace its stubs, add what it dropped."""
        add: list[Edge] = []
        drop: set[int] = set()
        for path, rec in sorted(self.ix.records.items()):
            for h in rec.heritage:
                same = [(i, e) for i, e in enumerate(edges) if e.source == h["block"] and e.kind == h["kind"]]
                def last(e):
                    t = self.by_id.get(e.target_block) if e.target_block else None
                    return t["name"] if t else (e.target_external or e.target_name or "").rsplit(".", 1)[-1]
                mine = [(i, e) for i, e in same if last(e) == h["name"]]
                if any(e.target_block and e.status == "known" for _, e in mine):
                    continue
                drop.update(i for i, _ in mine)
                status, tb, ext, tn, cands = self.classify(path, h["root"], h["name"], h["text"], receiver=False,
                                                           kind=h["kind"])
                add.append(Edge(source=h["block"], target_block=tb, target_external=ext, kind=h["kind"], status=status,
                                line=h["line"], graphify_relation="", graphify_confidence=None,
                                graphify_confidence_score=None, graphify_context="tree-sitter: class heritage",
                                target_name=tn if tn is not None else (h["text"] if status != "external" else None),
                                candidates=cands))
        return [e for i, e in enumerate(edges) if i not in drop] + add

    def derived_refs(self) -> list[Edge]:
        """References Graphify never reports: calls at module scope (G9) and TypeScript type names (G11)."""
        out = []
        for path, rec in sorted(self.ix.records.items()):
            for m in rec.mentions:
                if m.get("module_scope"):
                    e = Edge(source=m["block"], target_block=None, target_external=None, kind="call", status="unknown",
                             line=m["line"], graphify_relation="", graphify_confidence=None,
                             graphify_confidence_score=None, graphify_context="tree-sitter: module-scope call",
                             target_name=m["name"], receiver=m["receiver"])
                    out.append(self.refine_ref(e, path, same_file=True))
            for r in rec.type_refs:
                status, tb, ext, tn, cands = self.classify(path, r["root"], r["name"], r["text"], receiver=False,
                                                           kind="type_ref", same_file=True)
                if tb == r["block"]:
                    continue                                # a block naming its own type
                out.append(Edge(source=r["block"], target_block=tb, target_external=ext, kind="type_ref", status=status,
                                line=r["line"], graphify_relation="", graphify_confidence=None,
                                graphify_confidence_score=None, graphify_context="tree-sitter: type reference",
                                target_name=tn, candidates=cands))
        return out

    def containment(self) -> list[Edge]:
        """Parent -> child for every block, from our parse (Graphify misses nested functions and overloads).
        Parent = the block named by the child's name path minus its last part; else the smallest enclosing range;
        else the file block."""
        out = []
        for path, bs in self.blocks.items():
            decls = [b for b in bs if b["kind"] != "file"]
            by_np: dict[str, list[dict]] = defaultdict(list)
            for b in decls:
                by_np[b["name_path"]].append(b)
            for c in decls:
                parent = f"{path}::"
                named = [p for p in by_np.get(c["name_path"].rpartition(".")[0], []) if p is not c] \
                    if "." in c["name_path"] else []
                if len(named) > 1 and c["start"] is not None:
                    inside = [p for p in named if p["start"] is not None and p["end"] is not None
                              and p["start"] <= c["start"] <= p["end"]]
                    named = inside or named
                if named:
                    parent = named[0]["id"]
                elif c["start"] is not None and c["end"] is not None:
                    enc = [p for p in decls if p is not c and p["start"] is not None and p["end"] is not None
                           and p["start"] <= c["start"] and p["end"] >= c["end"]
                           and (p["start"], p["end"]) != (c["start"], c["end"])]
                    if enc:
                        parent = min(enc, key=lambda p: (p["end"] - p["start"], p["id"]))["id"]
                out.append(Edge(source=parent, target_block=c["id"], target_external=None, kind="containment",
                                status="known", line=c["start"], graphify_relation="", graphify_confidence=None,
                                graphify_confidence_score=None, graphify_context="tree-sitter: declaration nesting"))
        return out

    def finish(self, edges: list[Edge]) -> list[Edge]:
        """Fill missing lines, drop duplicates, sort."""
        seen: dict[tuple, Edge] = {}
        for e in edges:
            if e.line is None:
                file = e.source.split("::", 1)[0]
                src = self.by_id.get(e.source) or {}
                tgt = self.by_id.get(e.target_block) if e.target_block else None
                if tgt is not None:
                    name = tgt["name"] or PurePosixPath(tgt["id"].split("::", 1)[0]).stem
                else:
                    name = (e.target_external or e.target_name or "").rsplit(".", 1)[-1] or None
                whole = e.kind == "import"
                line = compute_line(self.src_lines(file), None if whole else src.get("start"),
                                    None if whole else src.get("end"), name)
                self.note(f"{e.source} -> {e.target_block or e.target_external or e.target_name} ({e.kind}): "
                          f"Graphify gave no line; computed line {line} from our parse")
                e = dataclasses.replace(e, line=line)
            key = (e.source, e.kind, e.target_block, e.target_external, e.target_name, e.receiver, e.line, e.status,
                   e.state_key)
            seen.setdefault(key, e)
        return sorted(seen.values(), key=lambda e: (e.source, e.line or 0, e.kind, e.target_block or "",
                                                    e.target_external or e.target_name or ""))


def build_edges(index: SymbolIndex, cfg: EdgeConfig | None = None, gcache=None) -> EdgeSet:
    """All edges of the snapshot the index was built from (base commit + PR changes). `gcache`: a ``GraphifyCache``
    (edges/gcache.py) that serves Graphify's per-file extraction of unchanged files."""
    return _Builder(index, cfg or EdgeConfig(), gcache).run()
