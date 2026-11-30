"""Import bindings of one file, straight from the tree (module scope only for bindings).

Graphify loses the original import specifier (gap G7: ``from . import x`` becomes a normalised id) and cannot
say whether a module is in the repo, so internal/external tagging (``symbols/``) starts from this pass instead.

  imports  one RawImport per local name an import statement binds
           python  import a.b.c            -> name a,  module "a.b.c"
                   import a.b as x         -> name x,  module "a.b"
                   from ..m import n as k  -> name k,  module "..m", imported "n"   (relative = leading dots)
                   from m import *         -> name "*"
           js/ts   import d, {a as b} from "m", import * as ns, import x = require("m"),
                   const x = require("m"), const {a, b: c} = require("m")
  modules  specifiers that bind no module-scope name: side-effect imports, ``export ... from``, imports inside
           functions, dynamic ``import("x")``/``require("x")``; a non-literal argument gives module=None
           (kind "dynamic_unresolved", classified "unknown" downstream)
  aliases  module-scope ``name = <expression>`` whose expression is rooted in another name
           (``router = APIRouter()``, ``const app = express()``, ``client = httpx.Client()``): the root is
           the name the value was created from; tagging propagates "external" along these.
  module_calls  call / `new` sites at module scope (``router = APIRouter()``, decorators). Graphify records calls
           only inside function bodies (gap G9), so without this the symbol table would have no mention for
           module-level code. The caller attributes each to the block that owns its line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from vendor.graphify_core.base import _LANGUAGE_BUILTIN_GLOBALS, _PYTHON_BUILTIN_NAMES

from .ts_pass import _parser, language_of


@dataclass(frozen=True)
class RawImport:
    name: str               # local binding ("*" for a python star import)
    module: str             # specifier as written ("..m.n", "@acme/ui", "./util")
    imported: str | None    # original name ("default", "*" for a namespace, None for `import a.b`)
    line: int
    kind: str               # import | from | require


@dataclass(frozen=True)
class RawModule:
    module: str | None
    line: int
    kind: str               # side_effect | reexport | nested | dynamic | require | dynamic_unresolved


@dataclass(frozen=True)
class RawAlias:
    name: str
    root: str
    line: int


@dataclass(frozen=True)
class RawCall:
    name: str               # callee simple name (`get` in `router.get(...)`, `Foo` in `new Foo()`)
    receiver: str | None    # root identifier of the object it is called on (`router`)
    line: int


@dataclass
class Bindings:
    language: str
    imports: list[RawImport] = field(default_factory=list)
    modules: list[RawModule] = field(default_factory=list)
    aliases: list[RawAlias] = field(default_factory=list)
    module_calls: list[RawCall] = field(default_factory=list)   # call sites outside any function/class body


def _txt(n) -> str:
    return n.text.decode("utf8", "replace")


def _str_lit(n) -> str | None:
    """Text of a plain string literal node, else None (templates with substitutions are not literals)."""
    if n is None or n.type != "string":
        return None
    frags = [c for c in n.children if c.type in ("string_fragment", "string_content")]
    if len(frags) > 1 or any(c.type == "escape_sequence" for c in n.children):
        return _txt(n)[1:-1]
    return _txt(frags[0]) if frags else ""


def _line(n) -> int:
    return n.start_point[0] + 1


# ---- python ----------------------------------------------------------------------------------------------
def _py_module_name(n) -> str:
    if n.type == "relative_import":
        prefix = next((c for c in n.children if c.type == "import_prefix"), None)
        dotted = next((c for c in n.children if c.type == "dotted_name"), None)
        return (_txt(prefix) if prefix else "") + (_txt(dotted) if dotted else "")
    return _txt(n)


def _py_root(n) -> str | None:
    while n is not None:
        t = n.type
        if t == "identifier":
            return _txt(n)
        if t == "call":
            n = n.child_by_field_name("function")
        elif t == "attribute":
            n = n.child_by_field_name("object")
        elif t == "subscript":
            n = n.child_by_field_name("value")
        elif t in ("await", "parenthesized_expression"):
            n = next((c for c in n.children if c.is_named), None)
        else:
            return None
    return None


def _py(root) -> Bindings:
    b = Bindings("python")
    stack = [(root, True)]
    while stack:
        node, scope = stack.pop()
        t = node.type
        if t == "import_statement":
            for c in node.children_by_field_name("name"):
                if c.type == "aliased_import":
                    mod = _txt(c.child_by_field_name("name"))
                    alias = _txt(c.child_by_field_name("alias"))
                    (b.imports.append(RawImport(alias, mod, None, _line(node), "import")) if scope
                     else b.modules.append(RawModule(mod, _line(node), "nested")))
                else:
                    mod = _txt(c)
                    (b.imports.append(RawImport(mod.split(".")[0], mod, None, _line(node), "import")) if scope
                     else b.modules.append(RawModule(mod, _line(node), "nested")))
            continue
        if t == "import_from_statement":
            mod = _py_module_name(node.child_by_field_name("module_name"))
            if not scope:
                b.modules.append(RawModule(mod, _line(node), "nested"))
                continue
            if any(c.type == "wildcard_import" for c in node.children):
                b.imports.append(RawImport("*", mod, "*", _line(node), "from"))
            for c in node.children_by_field_name("name"):
                if c.type == "aliased_import":
                    b.imports.append(RawImport(_txt(c.child_by_field_name("alias")), mod,
                                               _txt(c.child_by_field_name("name")), _line(node), "from"))
                else:
                    b.imports.append(RawImport(_txt(c), mod, _txt(c), _line(node), "from"))
            continue
        if t == "future_import_statement":
            b.modules.append(RawModule("__future__", _line(node), "side_effect"))
            continue
        if t == "call":
            fn = node.child_by_field_name("function")
            ftxt = _txt(fn) if fn is not None else ""
            if scope and fn is not None:
                if fn.type == "identifier" and ftxt not in _PYTHON_BUILTIN_NAMES and ftxt not in _LANGUAGE_BUILTIN_GLOBALS:
                    b.module_calls.append(RawCall(ftxt, None, _line(node)))
                elif fn.type == "attribute":
                    b.module_calls.append(RawCall(_txt(fn.child_by_field_name("attribute")),
                                                  _py_root(fn.child_by_field_name("object")), _line(node)))
            if ftxt in ("__import__", "importlib.import_module"):
                args = node.child_by_field_name("arguments")
                first = next((c for c in args.children if c.is_named), None) if args is not None else None
                lit = _str_lit(first)
                b.modules.append(RawModule(lit, _line(node), "dynamic" if lit is not None else "dynamic_unresolved"))
        if scope and t == "assignment":
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            if left is not None and left.type == "identifier" and right is not None:
                r = _py_root(right)
                if r and r != _txt(left):
                    b.aliases.append(RawAlias(_txt(left), r, _line(node)))
        inner = scope and t not in ("function_definition", "class_definition", "lambda")
        for c in reversed(node.children):
            stack.append((c, inner))
    return b


# ---- js / ts ---------------------------------------------------------------------------------------------
_JS_SCOPES = {"function_declaration", "generator_function_declaration", "function_expression", "arrow_function",
              "method_definition", "class_body", "function", "generator_function"}


def _js_root(n) -> str | None:
    while n is not None:
        t = n.type
        if t == "identifier":
            return _txt(n)
        if t == "call_expression":
            n = n.child_by_field_name("function")
        elif t == "member_expression" or t == "subscript_expression":
            n = n.child_by_field_name("object")
        elif t == "new_expression":
            n = n.child_by_field_name("constructor")
        elif t in ("await_expression", "parenthesized_expression", "as_expression", "satisfies_expression",
                   "non_null_expression"):
            n = next((c for c in n.children if c.is_named), None)
        else:
            return None
    return None


def _require_call(n):
    """The `require("x")` call at the root of `n` (through `.prop` / `await`), with the property read from it."""
    prop = None
    while n is not None:
        if n.type == "call_expression":
            fn = n.child_by_field_name("function")
            return (n, prop) if fn is not None and _txt(fn) == "require" else (None, None)
        if n.type == "member_expression":
            prop = prop or _txt(n.child_by_field_name("property"))
            n = n.child_by_field_name("object")
        elif n.type in ("await_expression", "parenthesized_expression"):
            n = next((c for c in n.children if c.is_named), None)
        else:
            return None, None
    return None, None


def _first_arg(call):
    args = call.child_by_field_name("arguments")
    return next((c for c in args.children if c.is_named), None) if args is not None else None


def _js(root) -> Bindings:
    b = Bindings("js")
    consumed: set[tuple[int, int]] = set()
    stack = [(root, True)]
    while stack:
        node, scope = stack.pop()
        t = node.type
        if t == "import_statement" and scope:
            src = _str_lit(node.child_by_field_name("source"))
            clause = next((c for c in node.children if c.type == "import_clause"), None)
            req = next((c for c in node.children if c.type == "import_require_clause"), None)
            if req is not None:
                src = _str_lit(req.child_by_field_name("source"))
                name = next((c for c in req.children if c.type == "identifier"), None)
                if src is not None and name is not None:
                    b.imports.append(RawImport(_txt(name), src, "*", _line(node), "require"))
                continue
            if src is None:
                continue
            if clause is None:
                b.modules.append(RawModule(src, _line(node), "side_effect"))
                continue
            for c in clause.children:
                if c.type == "identifier":
                    b.imports.append(RawImport(_txt(c), src, "default", _line(node), "import"))
                elif c.type == "namespace_import":
                    ident = next((x for x in c.children if x.type == "identifier"), None)
                    if ident is not None:
                        b.imports.append(RawImport(_txt(ident), src, "*", _line(node), "import"))
                elif c.type == "named_imports":
                    for sp in c.children:
                        if sp.type == "import_specifier":
                            nm = sp.child_by_field_name("name")
                            al = sp.child_by_field_name("alias")
                            b.imports.append(RawImport(_txt(al or nm), src, _txt(nm), _line(node), "import"))
            continue
        if t == "export_statement":
            src = _str_lit(node.child_by_field_name("source"))
            if src is not None:
                b.modules.append(RawModule(src, _line(node), "reexport"))
        if scope and t == "variable_declarator":
            name, val = node.child_by_field_name("name"), node.child_by_field_name("value")
            call, prop = _require_call(val) if val is not None else (None, None)
            lit = _str_lit(_first_arg(call)) if call is not None else None
            if call is not None and lit is not None and name is not None:
                consumed.add((call.start_byte, call.end_byte))
                if name.type == "identifier":
                    b.imports.append(RawImport(_txt(name), lit, prop or "*", _line(node), "require"))
                elif name.type == "object_pattern":
                    for p in name.children:
                        if p.type == "shorthand_property_identifier_pattern":
                            b.imports.append(RawImport(_txt(p), lit, _txt(p), _line(node), "require"))
                        elif p.type == "pair_pattern":
                            k, v = p.child_by_field_name("key"), p.child_by_field_name("value")
                            if v is not None and v.type == "identifier":
                                b.imports.append(RawImport(_txt(v), lit, _txt(k), _line(node), "require"))
            elif name is not None and name.type == "identifier" and val is not None:
                r = _js_root(val)
                if r and r != _txt(name):
                    b.aliases.append(RawAlias(_txt(name), r, _line(node)))
        if scope and t == "assignment_expression":
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            if left is not None and left.type == "identifier" and right is not None:
                r = _js_root(right)
                if r and r != _txt(left):
                    b.aliases.append(RawAlias(_txt(left), r, _line(node)))
        if scope and t in ("call_expression", "new_expression"):
            fn = node.child_by_field_name("function" if t == "call_expression" else "constructor")
            if fn is not None and fn.type == "identifier" and _txt(fn) not in _LANGUAGE_BUILTIN_GLOBALS \
                    and _txt(fn) not in ("require", "super"):
                b.module_calls.append(RawCall(_txt(fn), None, _line(node)))
            elif fn is not None and fn.type == "member_expression":
                b.module_calls.append(RawCall(_txt(fn.child_by_field_name("property")),
                                              _js_root(fn.child_by_field_name("object")), _line(node)))
        if t == "call_expression" and (node.start_byte, node.end_byte) not in consumed:
            fn = node.child_by_field_name("function")
            if fn is not None and (fn.type == "import" or _txt(fn) == "require"):
                lit = _str_lit(_first_arg(node))
                kind = "dynamic" if fn.type == "import" else "require"
                b.modules.append(RawModule(lit, _line(node), kind if lit is not None else "dynamic_unresolved"))
        inner = scope and t not in _JS_SCOPES
        for c in reversed(node.children):
            stack.append((c, inner))
    return b


def extract_bindings(path: str, source: bytes) -> Bindings | None:
    """None when the extension has no grammar in this slice."""
    lang = language_of(path)
    if lang is None:
        return None
    root = _parser(lang).parse(source).root_node
    b = _py(root) if lang == "python" else _js(root)
    b.language = lang
    b.imports.sort(key=lambda i: (i.line, i.name))
    b.modules.sort(key=lambda m: (m.line, m.module or ""))
    b.aliases.sort(key=lambda a: (a.line, a.name))
    b.module_calls.sort(key=lambda c: (c.line, c.name))
    return b
