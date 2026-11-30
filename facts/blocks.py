"""Per block facts (docs/spec_indexing.md, "Per block facts").

From the parse (stored on the blocks by ``adapter/ts_pass.py``): decorators, exported, signature. Here they are joined
with what needs the tags and the edges:

  decorators     text + whether the decorator's root name is external (imported from outside the repo, or a variable
                 created from such a name: ``app = FastAPI()`` makes ``@app.get(...)`` external). A root that is a
                 builtin, a same-file name or an internal import is not external.
  exported       python: top-level, no leading ``_``, in ``__all__`` if the module has one; js/ts: a top-level
                 declaration inside an export statement (or named in ``export { a }`` / ``export default a``).
                 Members of a class are not exported on their own.
  signature      declaration text up to where the body begins (``def f(a: A) -> B``).
  filepath       + ``is_test_path`` (test/tests/__tests__/spec directories, test_*.py, *_test.py, *.test.* / *.spec.*,
                 conftest.py) and ``is_generated_path`` (the path patterns of changes/segment.py).
  passed_into    the block is *referenced, not called* as an argument of another call: callee, argument position
                 (+ keyword), line, the block that makes the call, and whether the callee's root name is external. The
                 argument is resolved to a block through the same file, the file's internal imports, ``self.m`` /
                 ``this.m`` (a method of the enclosing class) or ``module.fn``; a name that does not resolve to exactly
                 one block is dropped. Builtin callees (``map``, ``sorted``) are NOT external here, only imported ones.
  known_callers  number of known incoming ``call`` edges (``known_callers_non_test``: the same without callers in test paths;
                 a route function that only a test calls directly is still an entry).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from changes.segment import Config as ChangesConfig
from changes.segment import path_is_generated
from edges import EdgeSet
from symbols.table import SymbolIndex

_NO_VALUE = (None, "*", "default")
_TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "e2e"}
_TEST_FILE = re.compile(r"(^test_.*\.py$|.*_test\.py$|^conftest\.py$|.*\.(test|spec)\.[cm]?[jt]sx?$)")


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    return bool(set(parts[:-1]) & _TEST_DIRS) or bool(_TEST_FILE.match(parts[-1]))


@dataclass(frozen=True)
class Decorator:
    text: str
    root: str | None
    external: bool


@dataclass(frozen=True)
class PassedInto:
    callee: str                      # as written (`app.get`)
    callee_external: bool
    position: int
    keyword: str | None
    line: int
    by: str                          # block that makes the call


@dataclass
class BlockFacts:
    block_id: str
    file: str
    name_path: str
    kind: str
    start: int | None
    decorators: tuple[Decorator, ...] = ()
    exported: bool = False
    signature: str | None = None
    is_test_path: bool = False
    is_generated_path: bool = False
    passed_into: list[PassedInto] = field(default_factory=list)
    known_callers: int = 0
    known_callers_non_test: int = 0      # the same, ignoring callers that live in test paths (what the trigger rules use)


def _collapse(defs) -> list:
    seen: dict[tuple, object] = {}
    for d in defs:                                      # overloads share a name path: one target
        seen.setdefault((d.file, d.name_path), d)
    return list(seen.values())


def _resolve_arg(index: SymbolIndex, file: str, owner: str, arg: str) -> str | None:
    parts = arg.split(".")
    names = index.tags[file].names
    blocks = index.records[file].blocks
    tag = names.get(parts[0])
    if len(parts) == 1:
        if tag is None:
            hit = [b for b in blocks if b["name_path"] == arg and b["kind"] != "file"]
            return hit[0]["id"] if hit else None
        if tag.tag == "internal":
            want = tag.imported if tag.imported not in _NO_VALUE else arg
            c = _collapse(index.scoped_definitions(want, tag.path))
            return c[0].block_id if len(c) == 1 else None
        return None
    if parts[0] in ("self", "this", "cls") and len(parts) == 2:
        owner_np = next((b["name_path"] for b in blocks if b["id"] == owner), "")
        segs = owner_np.split(".")[:-1]
        while segs:                                     # the innermost enclosing class that has this member
            hit = [b for b in blocks if b["name_path"] == ".".join(segs + [parts[1]])]
            if hit:
                return hit[0]["id"]
            segs.pop()
        return None
    if tag is not None and tag.tag == "internal" and len(parts) == 2:
        c = _collapse(index.scoped_definitions(parts[1], tag.path))
        return c[0].block_id if len(c) == 1 else None
    return None


def build_block_facts(index: SymbolIndex, graph: EdgeSet) -> dict[str, BlockFacts]:
    gen_patterns = ChangesConfig().generated_path_patterns
    out: dict[str, BlockFacts] = {}
    for path, rec in sorted(index.records.items()):
        names = index.tags[path].names
        test, gen = is_test_path(path), path_is_generated(path, gen_patterns)
        for b in rec.blocks:
            decs = tuple(Decorator(text, root, bool(root and (t := names.get(root)) is not None and t.tag == "external"))
                         for text, root in b.get("decorators", ()))
            out[b["id"]] = BlockFacts(
                block_id=b["id"], file=path, name_path=b["name_path"], kind=b["kind"], start=b["start"],
                decorators=decs, exported=bool(b.get("exported")), signature=b.get("signature"),
                is_test_path=test, is_generated_path=gen)
    for f in out.values():
        callers = [e.source.split("::", 1)[0] for e in graph.incoming(f.block_id, kinds=("call",)) if e.status == "known"]
        f.known_callers = len(callers)
        f.known_callers_non_test = sum(1 for c in callers if not is_test_path(c))
    for path, rec in sorted(index.records.items()):
        names = index.tags[path].names
        for r in rec.arg_refs:
            target = _resolve_arg(index, path, r["block"], r["arg_text"])
            if target is None or target not in out:
                continue
            tag = names.get(r["callee_root"])
            out[target].passed_into.append(PassedInto(
                callee=r["callee_text"], callee_external=bool(tag is not None and tag.tag == "external"),
                position=r["position"], keyword=r["keyword"], line=r["line"], by=r["block"]))
    for f in out.values():
        f.passed_into.sort(key=lambda p: (p.by, p.line, p.position))
    return out
