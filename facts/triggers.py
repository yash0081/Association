"""Mark triggers based on criteria (docs/spec_indexing.md, "Mark triggers based on criteria").

Every trigger carries kind, source, evidence and confidence. Levels:

  certain         language mains (python ``if __name__ == "__main__":`` / ``__main__.py``, Go ``func main``, Rust ``fn main``),
                  manifest/config targets (facts/manifests.py), test functions (kind "test"), exports of library repos
                  (kind "public_api"; repo type from the manifests)
  likely          0 known callers (test callers ignored) + an external decorator;  0 known callers + passed into an external call;
                  file-based route conventions (app/**/page.tsx, app/**/route.ts, pages/**). Kind is "unknown" until
                  Phase 10, except for the route conventions where the path says it (page -> ui_entry, route and pages/api
                  -> http_route).
  root_candidate  0 known callers and none of the above, and no known incoming type_ref / inheritance / implements edge
                  (something that refers to it is not a root); file-level blocks, dunder methods, test and generated
                  paths are excluded

Fixed kind list: process_entry cli http_route event scheduled ui_entry serverless lifecycle_plugin public_api test
(+ "unknown" for likely/root triggers until Phase 10).

``pattern_key`` is what Phase 10 groups on (``decorator:app.get``, ``passed_into:app.get#1``, ``route:app/page.tsx``,
``manifest:package.json:bin`` ...): one classification per pattern instead of one per block.

Public API surface of a library repo
  js/ts   top-level exported blocks of the entry files (main / module / exports) and, transitively, of the modules they
          ``export ... from`` (kind "reexport" in the file tags)
  python  top-level exported blocks of the top-level packages' ``__init__.py``, plus the internal names imported there
          (the exported rule of facts/blocks.py applies: no leading ``_``, in ``__all__`` if present)
"""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field

from edges import EdgeSet
from symbols.table import SymbolIndex

from .blocks import BlockFacts, _resolve_arg, is_test_path
from .manifests import Manifests

KINDS = ("process_entry", "cli", "http_route", "event", "scheduled", "ui_entry", "serverless", "lifecycle_plugin",
         "public_api", "test")
LEVELS = ("certain", "likely", "root_candidate")

_APP_ROUTE = re.compile(r"(^|/)(src/)?app/(.*/)?(page|route)\.(tsx|ts|jsx|js)$")
_PAGES = re.compile(r"(^|/)(src/)?pages/(.*/)?[^/]+\.(tsx|ts|jsx|js)$")
_PY_MAIN = re.compile(r"^if\s+__name__\s*==\s*[\"']__main__[\"']\s*:", re.M)
_PY_ALL = re.compile(r"^__all__\s*=\s*[\[(]([^\])]*)[\])]", re.M)
_JS_TEST_CALL = re.compile(r"^\s*(describe|it|test)(\.\w+)?\s*\(", re.M)


@dataclass
class TriggerConfig:
    certain: float = 0.95
    certain_library: float = 0.9
    likely_decorator: float = 0.7
    likely_passed_into: float = 0.6
    likely_route: float = 0.7
    root_candidate: float = 0.2
    # decorators that change a function but never register it as an entry
    ignore_decorators: frozenset[str] = frozenset({
        "property", "staticmethod", "classmethod", "abstractmethod", "setter", "getter", "deleter", "wraps", "lru_cache", "cache",
        "cached_property", "dataclass", "overload", "final", "override", "total_ordering", "contextmanager",
        "asynccontextmanager", "fixture", "validator", "field_validator", "model_validator", "computed_field", "unique",
        "dataclass_transform", "runtime_checkable"})


@dataclass(frozen=True)
class Evidence:
    file: str
    line: int | None
    text: str


@dataclass(frozen=True)
class Trigger:
    block_id: str
    level: str                      # certain | likely | root_candidate
    kind: str                       # KINDS or "unknown"
    source: str                     # what produced it: "python:__main__", "manifest:package.json:bin", "decorator", ...
    evidence: Evidence
    confidence: float
    pattern_key: str


@dataclass
class Triggers:
    all: list[Trigger] = field(default_factory=list)

    def of(self, block_id: str) -> list[Trigger]:
        return [t for t in self.all if t.block_id == block_id]

    def level(self, level: str) -> list[Trigger]:
        return [t for t in self.all if t.level == level]


def _line(text: str, pattern: re.Pattern) -> int | None:
    m = pattern.search(text)
    if not m:
        return None
    first = m.start() + len(m.group()) - len(m.group().lstrip())          # the pattern may begin with blank lines
    return text[:first].count("\n") + 1


def _library_surface(index: SymbolIndex, manifests: Manifests, facts: dict[str, BlockFacts]) -> dict[str, str]:
    """block id -> why it is public (a library repo's exports)."""
    out: dict[str, str] = {}
    for root, rt in manifests.repo_types.items():
        if rt.kind != "library":
            continue
        under = lambda f: root == "" or f == root or f.startswith(root + "/")
        files: dict[str, str] = {}
        if rt.manifest.endswith("package.json"):
            work = list(manifests.entry_files.get(root, []))
            for f in work:
                files[f] = "entry file"
            while work:                                              # follow `export ... from` re-exports
                f = work.pop()
                for m in index.tags[f].modules if f in index.tags else ():
                    if m.kind == "reexport" and m.tag == "internal" and m.path in index.records and m.path not in files:
                        files[m.path] = f"re-exported from {f}"
                        work.append(m.path)
        elif rt.manifest.endswith("pyproject.toml"):
            for f in sorted(index.records):
                if f.endswith("/__init__.py") and under(f):
                    pkg_dir = posixpath.dirname(f)
                    if posixpath.join(posixpath.dirname(pkg_dir), "__init__.py") not in index.records:   # a top-level package
                        files[f] = "top-level package"
        for f, why in files.items():
            for b in index.records[f].blocks:
                bf = facts.get(b["id"])
                if bf and bf.exported and "." not in bf.name_path and bf.kind != "file":
                    out.setdefault(b["id"], f"exported from {f} ({why})")
            if f.endswith(".py"):                                    # internal names imported into the package namespace
                names = index.tags[f].names
                m = _PY_ALL.search((index.snapshot.read(f) or b"").decode("utf8", "replace"))
                all_names = set(re.findall(r"[\"'](\w+)[\"']", m.group(1))) if m else None
                for name, tag in names.items():
                    if tag.tag != "internal" or name.startswith("_") or (all_names is not None and name not in all_names):
                        continue
                    target = _resolve_arg(index, f, f"{f}::", name)
                    if target and target in facts:
                        out.setdefault(target, f"imported into {f} ({why})")
    return out


def _is_py_test(bf: BlockFacts) -> bool:
    """A `test*` function of a test file, or a `test*` method of a class in a test file (pytest `Test*` classes and
    unittest TestCase subclasses of any name)."""
    if bf.kind == "file" or not bf.file.endswith(".py") or not bf.is_test_path or posixpath.basename(bf.file) == "conftest.py":
        return False
    parts = bf.name_path.split(".")
    return bf.kind in ("function", "method") and len(parts) in (1, 2) and parts[-1].startswith("test")


def detect_triggers(index: SymbolIndex, graph: EdgeSet, facts: dict[str, BlockFacts], manifests: Manifests,
                    cfg: TriggerConfig | None = None) -> Triggers:
    cfg = cfg or TriggerConfig()
    res = Triggers()
    snap = index.snapshot

    def add(block_id, level, kind, source, file, line, text, conf, key):
        res.all.append(Trigger(block_id, level, kind, source, Evidence(file, line, text), conf, key))

    # ---- certain --------------------------------------------------------------------------------------------
    for path, rec in sorted(index.records.items()):
        fb = next((b["id"] for b in rec.blocks if b["kind"] == "file"), f"{path}::")
        text = (snap.read(path) or b"").decode("utf8", "replace")
        if path.endswith(".py"):
            if posixpath.basename(path) == "__main__.py":
                add(fb, "certain", "process_entry", "python:__main__.py", path, 1, "__main__.py", cfg.certain, "python:__main__.py")
            elif (ln := _line(text, _PY_MAIN)) is not None and not is_test_path(path):
                add(fb, "certain", "process_entry", "python:__main__", path, ln,
                    text.splitlines()[ln - 1].strip(), cfg.certain, "python:__main__")
        elif is_test_path(path) and _JS_TEST_CALL.search(text):
            ln = _line(text, _JS_TEST_CALL)
            add(fb, "certain", "test", "test:js-file", path, ln, text.splitlines()[ln - 1].strip(), cfg.certain, "test:js-file")
    for t in manifests.targets:
        kind = t.kind
        src = f"manifest:{t.source}"
        add(t.block_id, "certain", kind, src, t.manifest, t.line, t.text, cfg.certain_library if kind == "public_api" else cfg.certain,
            src)
    for bid, bf in sorted(facts.items()):
        if _is_py_test(bf):
            add(bid, "certain", "test", "test:function", bf.file, bf.start, bf.signature or bf.name_path, cfg.certain, "test:function")
    for bid, why in sorted(_library_surface(index, manifests, facts).items()):
        bf = facts[bid]
        add(bid, "certain", "public_api", "library:export", bf.file, bf.start, why, cfg.certain_library,
            "library:export")

    # ---- likely ---------------------------------------------------------------------------------------------
    for bid, bf in sorted(facts.items()):
        if bf.kind == "file" or bf.known_callers_non_test or bf.is_generated_path:
            continue
        for d in bf.decorators:
            name = re.split(r"[(\s]", d.text, maxsplit=1)[0]
            if d.external and name.rsplit(".", 1)[-1] not in cfg.ignore_decorators:
                rows = (snap.read(bf.file) or b"").decode("utf8", "replace").splitlines()
                ln = next((n for n in range(bf.start or 1, min(len(rows), (bf.start or 1) + 30) + 1)
                           if rows[n - 1].strip().startswith("@" + name)), bf.start)        # a block may have several decorators
                add(bid, "likely", "unknown", "decorator", bf.file, ln, "@" + d.text, cfg.likely_decorator, f"decorator:{name}")
        for p in bf.passed_into:
            if p.callee_external:
                caller_file = p.by.split("::", 1)[0]               # the call (and its line) lives in the caller's file
                rows = (snap.read(caller_file) or b"").decode("utf8", "replace").splitlines()
                text = rows[p.line - 1].strip() if 0 < p.line <= len(rows) else f"{p.callee}(...)"
                add(bid, "likely", "unknown", "passed_into", caller_file, p.line, text, cfg.likely_passed_into,
                    f"passed_into:{p.callee}#{p.keyword or p.position}")
    for path in sorted(index.records):
        m = _APP_ROUTE.search(path)
        pm = None if m else _PAGES.search(path)
        if not (m or pm) or is_test_path(path):
            continue
        kind = "http_route" if (m and m.group(4) == "route") or (pm and re.search(r"(^|/)pages/api/", path)) else "ui_entry"
        key = f"route:{'app/page' if m and m.group(4) == 'page' else 'app/route' if m else 'pages'}"
        exported = [bf for bf in facts.values() if bf.file == path and bf.exported and "." not in bf.name_path and bf.kind != "file"]
        whole = [facts[f"{path}::"]] if f"{path}::" in facts else []
        for bf in exported or whole:
            add(bf.block_id, "likely", kind, "file_route", path, bf.start or 1, path, cfg.likely_route, key)

    # ---- root candidates ------------------------------------------------------------------------------------
    marked = {t.block_id for t in res.all}
    for bid, bf in sorted(facts.items()):
        if bid in marked or bf.kind == "file" or bf.known_callers_non_test or bf.is_test_path or bf.is_generated_path:
            continue
        leaf = bf.name_path.rsplit(".", 1)[-1]
        if leaf.startswith("__") and leaf.endswith("__"):
            continue
        if any(e.status == "known" and not is_test_path(e.source.split("::", 1)[0])
               for e in graph.incoming(bid, kinds=("type_ref", "inheritance", "implements"))):
            continue                                         # used as a type / base class: something refers to it
        add(bid, "root_candidate", "unknown", "no_known_callers", bf.file, bf.start, bf.signature or bf.name_path,
            cfg.root_candidate, "root_candidate")
    return res
