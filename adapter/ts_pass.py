"""Tree-sitter pass over ONE source file: declaration ranges, hashes, parameter digests, metadata.

Graphify gives us block names and start lines but no end line, no content hash, no parameter digest, no
class-vs-interface kind and no overload declarations (gaps G1/G2/G3/G8 of Phase 4). This module fills them,
with the same grammars Graphify uses (``tree-sitter-python/javascript/typescript``). Nothing here calls Graphify.

Declarations (innermost NAMED ones are what changed lines map to; anonymous functions, lambdas and closures
are never declarations, so their lines belong to the enclosing named block):
  python      function_definition, class_definition (decorators belong to the declaration)
  js/ts/tsx   function/generator declarations, TS function overload signatures, class (incl. abstract),
              interface, type alias, enum, class methods (and TS method overload signatures), class fields holding
              a function, and ``const x = <arrow|function expression|class>`` (named after the variable).
              ``export`` belongs to the declaration it wraps.
Kinds: function | method | class | interface | type | enum.

Hashes
  content hash  sha256[:16] of the declaration's *own* tokens: comments dropped, whitespace irrelevant, the
                declaration's own name replaced by a placeholder (so a pure rename keeps the hash) and nested
                named declarations replaced by a placeholder (so editing a method does not change its class).
  param digest  sha1[:8] of the parameter list with whitespace removed (None for classes/types/enums).
Metadata: top-level imports, and exports that are not declarations (``export { a }``, ``export * from``),
are file metadata, not blocks; their lines are owned by nobody (``META``).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import tree_sitter as ts
import tree_sitter_javascript as _tsjs
import tree_sitter_python as _tspy
import tree_sitter_typescript as _tsts

META = -2          # line owner: file metadata (imports / non-declaration exports)
FILE = -1          # line owner: the file-level block (module-level code)

LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".tsx": "tsx",
}
_LANG_PTR = {"python": _tspy.language, "javascript": _tsjs.language,
             "typescript": _tsts.language_typescript, "tsx": _tsts.language_tsx}
_PARSERS: dict[str, ts.Parser] = {}

_FUNC_VALUES = {"arrow_function", "function_expression", "function", "generator_function"}
_CLASS_VALUES = {"class", "class_expression"}
_JS_DECL_KIND = {
    "function_declaration": "function", "generator_function_declaration": "function",
    "function_signature": "function",
    "class_declaration": "class", "abstract_class_declaration": "class",
    "interface_declaration": "interface", "type_alias_declaration": "type", "enum_declaration": "enum",
    "method_definition": "method",
}
_PY_DECL_KIND = {"function_definition": "function", "class_definition": "class"}


def language_of(path: str) -> str | None:
    return LANGUAGE_BY_SUFFIX.get(PurePosixPath(path).suffix.lower())


def _parser(lang: str) -> ts.Parser:
    if lang not in _PARSERS:
        _PARSERS[lang] = ts.Parser(ts.Language(_LANG_PTR[lang]()))
    return _PARSERS[lang]


@dataclass
class Decl:
    name: str
    name_path: str
    kind: str
    start: int                  # 1-based inclusive, of the outermost wrapper (decorators / export included)
    end: int
    node_line: int              # line of the declaration node proper (what Graphify reports as its start)
    digest: str | None
    tokens: tuple[str, ...]
    content_hash: str
    parent: "Decl | None" = None
    wrap_range: tuple[int, int] = (0, 0)      # byte range of the wrapper node
    # per-block facts (Phase 9)
    decorators: tuple[tuple[str, str | None], ...] = ()    # (text without "@", root identifier)
    signature: str = ""                       # declaration text from its start up to where the body begins
    exported: bool = False                    # python: top-level, no leading "_", in __all__ if present;
                                              # js/ts: top-level declaration inside an export statement or export list
    # internal
    _name_range: tuple[int, int] = (0, 0)
    _wrap: object = None
    _node: object = None


@dataclass
class FileFacts:
    language: str
    line_count: int
    decls: list[Decl] = field(default_factory=list)
    owner: list[int] = field(default_factory=list)       # per line (index = line-1): decl index, FILE or META
    file_tokens: tuple[str, ...] = ()
    file_hash: str = ""
    imports: list[tuple[int, str]] = field(default_factory=list)    # (line, normalized text)
    exports: list[tuple[int, str]] = field(default_factory=list)
    errors: bool = False        # the tree contains syntax errors
    py_all: frozenset[str] | None = None        # names in a module-level __all__ (None: the module has none)
    js_exported_names: frozenset[str] = frozenset()    # `export { a, b as c }` / `export default a`, local names


def _h(tokens, n=16) -> str:
    return hashlib.sha256("\x1f".join(tokens).encode()).hexdigest()[:n]


def _end_line(node) -> int:
    row, col = node.end_point
    return row if (col == 0 and row > node.start_point[0]) else row + 1


def _tokens(node, skip: dict[tuple[int, int], str]) -> list[str]:
    """Leaf tokens of `node`; `skip` maps byte ranges to a placeholder emitted in their place."""
    out: list[str] = []
    stack = [node]
    while stack:
        n = stack.pop()
        placeholder = skip.get((n.start_byte, n.end_byte))
        if placeholder is not None:
            out.append(placeholder)
            continue
        if n.type == "comment":
            continue
        if n.child_count == 0:
            text = n.text.decode("utf8", "replace")
            out.append(" ".join(text.split()) if n.type == "jsx_text" else text)
            continue
        stack.extend(reversed(n.children))
    return [t for t in out if t != ""]


def _params_digest(node) -> str | None:
    p = node.child_by_field_name("parameters") or node.child_by_field_name("parameter")
    if p is None:
        return hashlib.sha1(b"").hexdigest()[:8]
    return hashlib.sha1("".join(p.text.decode("utf8", "replace").split()).encode()).hexdigest()[:8]


def _name_text(node) -> str | None:
    return node.text.decode("utf8", "replace") if node is not None else None


class _Walker:
    def __init__(self, lang: str, source: bytes, root):
        self.lang, self.source, self.root = lang, source, root
        self.decls: list[Decl] = []
        self.meta: list[tuple[int, int, str, str]] = []          # (start, end, "import"|"export", text)
        self.meta_ranges: set[tuple[int, int]] = set()
        self.children_of: dict[int, list[tuple[int, int]]] = {}  # decl index -> nested wrapper byte ranges

    # ---- declarations ---------------------------------------------------------------------
    def add(self, kind, name, name_node, node, wrap, parent: Decl | None, *, params_node=None, digest_from=None):
        path = (parent.name_path + "." if parent else "") + name
        d = Decl(
            name=name, name_path=path, kind=kind, start=wrap.start_point[0] + 1, end=_end_line(wrap),
            node_line=node.start_point[0] + 1,
            digest=_params_digest(digest_from) if digest_from is not None else None,
            tokens=(), content_hash="", parent=parent, wrap_range=(wrap.start_byte, wrap.end_byte),
        )
        d._name_range = (name_node.start_byte, name_node.end_byte) if name_node is not None else (-1, -1)
        d._wrap = wrap
        d._node = node
        self.decls.append(d)
        return d, wrap

    def walk(self, node, parent: Decl | None):
        for child in node.children:
            if child.is_named:
                self.visit(child, parent)

    def visit(self, node, parent: Decl | None):
        if self.lang == "python":
            return self.visit_py(node, parent)
        return self.visit_js(node, parent, node.type)

    # python
    def visit_py(self, node, parent):
        t = node.type
        if parent is None and node.parent is not None and node.parent.type == "module" and t in (
                "import_statement", "import_from_statement", "future_import_statement"):
            self.meta.append((node.start_point[0] + 1, _end_line(node), "import", _norm_text(node)))
            return
        wrap = node
        inner = node
        if t == "decorated_definition":
            inner = node.child_by_field_name("definition")
            if inner is None:
                return self.walk(node, parent)
            wrap, t = node, inner.type
        kind = _PY_DECL_KIND.get(t)
        if kind is None:
            return self.walk(node, parent)
        name_node = inner.child_by_field_name("name")
        if name_node is None:
            return self.walk(node, parent)
        if kind == "function" and parent is not None and parent.kind == "class":
            kind = "method"
        d, _ = self.add(kind, _name_text(name_node), name_node, inner, wrap, parent,
                        digest_from=inner if kind != "class" else None)
        self._nest(d, parent)
        self.walk(inner.child_by_field_name("body") or inner, d)

    # js / ts / tsx
    def visit_js(self, node, parent, t):
        top = node.parent is not None and node.parent.type == "program"
        if top and t == "import_statement":
            self.meta.append((node.start_point[0] + 1, _end_line(node), "import", _norm_text(node)))
            return
        wrap = node
        if t == "export_statement":
            decl = node.child_by_field_name("declaration")
            if decl is None:
                if top and any(c.type in ("export_clause", "namespace_export", "string") for c in node.children):
                    self.meta.append((node.start_point[0] + 1, _end_line(node), "export", _norm_text(node)))
                    return
                return self.walk(node, parent)      # `export default <expression>`: module-level code
            return self.visit_js_decl(decl, parent, node)
        return self.visit_js_decl(node, parent, node)

    def visit_js_decl(self, node, parent, wrap):
        t = node.type
        in_class_body = node.parent is not None and node.parent.type == "class_body"
        kind = _JS_DECL_KIND.get(t)
        if t in ("method_signature", "abstract_method_signature") and in_class_body:
            kind = "method"
        if t == "method_definition" and not in_class_body:
            kind = None             # object-literal method: not a declaration, belongs to the enclosing block
        if kind is not None:
            name_node = node.child_by_field_name("name")
            if name_node is None:                   # `export default function () {}`, anonymous class
                return self.walk(node, parent)
            name = _name_text(name_node)
            dig = node if kind in ("function", "method") else None
            d, _ = self.add(kind, name, name_node, node, wrap, parent, digest_from=dig)
            self._nest(d, parent)
            body = node.child_by_field_name("body")
            return self.walk(body if body is not None else node, d) if t != "function_signature" else None
        if t in ("lexical_declaration", "variable_declaration"):
            decls = [c for c in node.children if c.type == "variable_declarator"]
            for c in decls:
                nm, val = c.child_by_field_name("name"), c.child_by_field_name("value")
                if nm is not None and nm.type == "identifier" and val is not None and (
                        val.type in _FUNC_VALUES or val.type in _CLASS_VALUES):
                    w = wrap if len(decls) == 1 else c
                    knd = "class" if val.type in _CLASS_VALUES else "function"
                    d, _ = self.add(knd, _name_text(nm), nm, c, w, parent,
                                    digest_from=val if knd == "function" else None)
                    self._nest(d, parent)
                    self.walk(val, d)
                else:
                    self.walk(c, parent)
            return
        if t in ("public_field_definition", "field_definition") and in_class_body:
            nm, val = node.child_by_field_name("name") or node.child_by_field_name("property"), node.child_by_field_name("value")
            if nm is not None and val is not None and val.type in _FUNC_VALUES:
                d, _ = self.add("method", _name_text(nm), nm, node, wrap, parent, digest_from=val)
                self._nest(d, parent)
                return self.walk(val, d)
        return self.walk(node, parent)

    def _nest(self, d: Decl, parent: Decl | None):
        if parent is not None:
            self.children_of.setdefault(id(parent), []).append(d.wrap_range)


def _norm_text(node) -> str:
    return " ".join(_tokens(node, {}))


def _squash(text: str) -> str:
    return " ".join(text.split())


def _expr_root(n) -> str | None:
    while n is not None:
        t = n.type
        if t in ("identifier", "type_identifier"):
            return _name_text(n)
        if t == "call" or t == "call_expression":
            n = n.child_by_field_name("function")
        elif t in ("attribute", "member_expression"):
            n = n.child_by_field_name("object")
        elif t == "parenthesized_expression":
            n = next((c for c in n.children if c.is_named), None)
        else:
            return None
    return None


def _decorators(node, wrap) -> tuple[tuple[str, str | None], ...]:
    found = [c for c in wrap.children if c.type == "decorator"] if wrap is not node else []
    found += [c for c in node.children if c.type == "decorator"]
    prev = node.prev_sibling                                 # TS methods: decorators are preceding siblings
    lead = []
    while prev is not None and prev.type == "decorator":
        lead.append(prev)
        prev = prev.prev_sibling
    found = list(reversed(lead)) + found
    out = []
    seen = set()
    for c in found:
        if c.start_byte in seen:
            continue
        seen.add(c.start_byte)
        expr = next((x for x in c.children if x.is_named), None)
        out.append((_squash(_name_text(c)).lstrip("@").strip(), _expr_root(expr)))
    return tuple(out)


def _signature(node, source: bytes) -> str:
    """Declaration text from its start to where the body begins (the whole declaration when it has no body)."""
    start = node.start_byte
    if node.type == "variable_declarator" and node.parent is not None and len(
            [c for c in node.parent.children if c.type == "variable_declarator"]) == 1:
        start = node.parent.start_byte                       # `const f = (a) => ...` reads from `const`
    body = node.child_by_field_name("body")
    if body is None:
        val = node.child_by_field_name("value")              # `const f = (a) => ...`, `f = class {...}`
        body = val.child_by_field_name("body") if val is not None else None
    end = body.start_byte if body is not None else node.end_byte
    text = _squash(source[start:end].decode("utf8", "replace"))
    return text[:-1].rstrip() if text.endswith(":") else text


def _py_all(root) -> frozenset[str] | None:
    names: set[str] | None = None
    for st in root.children:
        a = st.children[0] if st.type == "expression_statement" and st.children else None
        if a is None or a.type not in ("assignment", "augmented_assignment"):
            continue
        left, right = a.child_by_field_name("left"), a.child_by_field_name("right")
        if left is None or right is None or _name_text(left) != "__all__" or right.type not in ("list", "tuple"):
            continue
        names = (names or set()) | {
            _name_text(c)[1:-1] for c in right.children if c.type == "string" and len(_name_text(c)) >= 2}
    return frozenset(names) if names is not None else None


def _js_export_names(root) -> frozenset[str]:
    out: set[str] = set()
    for st in root.children:
        if st.type != "export_statement" or st.child_by_field_name("source") is not None:
            continue
        for c in st.children:
            if c.type == "export_clause":
                for sp in c.children:
                    if sp.type == "export_specifier":
                        out.add(_name_text(sp.child_by_field_name("name")))
            elif c.type == "identifier" and any(x.type == "default" for x in st.children):
                out.add(_name_text(c))
    return frozenset(out)


def analyze(path: str, source: bytes) -> FileFacts | None:
    """Parse `source` (file at repo-relative `path`); None when the extension has no grammar here."""
    lang = language_of(path)
    if lang is None:
        return None
    tree = _parser(lang).parse(source)
    root = tree.root_node
    n_lines = source.count(b"\n") + (0 if source.endswith(b"\n") or not source else 1)
    facts = FileFacts(language=lang, line_count=n_lines, errors=root.has_error)
    w = _Walker(lang, source, root)
    w.walk(root, None)

    for d in w.decls:
        skip = {r: "\u00a7D" for r in w.children_of.get(id(d), [])}
        if d._name_range != (-1, -1):
            skip[d._name_range] = "\u00a7N"
        d.tokens = tuple(_tokens(d._wrap, skip))
        d.content_hash = _h(d.tokens)
    facts.decls = w.decls
    if lang == "python":
        facts.py_all = _py_all(root)
    else:
        facts.js_exported_names = _js_export_names(root)
    for d in w.decls:
        d.signature = _signature(d._node, source)
        d.decorators = _decorators(d._node, d._wrap) if d._wrap is not None else ()
        if d.parent is not None:
            continue
        if lang == "python":
            d.exported = not d.name.startswith("_") and (facts.py_all is None or d.name in facts.py_all)
        else:
            d.exported = d._wrap.type == "export_statement" or d.name in facts.js_exported_names

    # line ownership: outer declarations first, inner ones overwrite
    owner = [FILE] * n_lines
    order = sorted(range(len(w.decls)), key=lambda i: (w.decls[i].start, -w.decls[i].end))
    for i in order:
        d = w.decls[i]
        for ln in range(d.start, min(d.end, n_lines) + 1):
            owner[ln - 1] = i
    for start, end, kind, text in w.meta:
        for ln in range(start, min(end, n_lines) + 1):
            owner[ln - 1] = META
        (facts.imports if kind == "import" else facts.exports).append((start, text))
    facts.owner = owner

    # file-level tokens: top-level nodes that are neither declaration wrappers nor metadata
    skip = {d.wrap_range: "" for d in w.decls if d.parent is None}
    toks: list[str] = []
    meta_lines = {ln for ln, o in enumerate(owner, 1) if o == META}
    for child in root.children:
        if child.start_point[0] + 1 in meta_lines and _end_line(child) in meta_lines:
            continue
        toks.extend(_tokens(child, skip))
    facts.file_tokens = tuple(toks)
    facts.file_hash = _h(toks)
    return facts
