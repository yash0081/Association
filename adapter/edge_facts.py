"""Tree-sitter facts for edges that Graphify does not give us (Phase 7). One parse per file, no Graphify here.

  heritage   every base class / implemented interface as written (``class A(requests.Session)``,
             ``class A extends Component implements Foo``, ``interface I extends J``). Graphify emits an edge only
             when the base resolves in the repo (or is a plain python name), so external and unresolved bases would
             otherwise be missing (gap G10).
  type_refs  TypeScript only: every type name used in an annotation, ``as``, type argument or type alias. Graphify emits
             no type_ref edge for TypeScript at all (gap G11); for Python it does, so nothing is added there.
  arg_refs   names passed as call arguments (the raw material of "passed into"; resolved to blocks by facts/)
  accesses   shared-state reads and writes, kept separate:
               attr    ``self.x`` / ``this.x`` inside the methods of a class (key = class + attribute)
               global  a module-level variable written at module scope or, in a function, through ``global x`` (Python)
                       or a plain assignment (JS/TS), and every read of it that is not shadowed by a local
                       (key = module + name)

Approximations, all on purpose: a name bound anywhere in a function shadows a global for the whole function and for
the functions nested in it; ``self.x.append(1)`` and ``self.x[0] = 1`` count as reads of ``x``, not writes;
class-level attributes and field declarations (``count = 0;``) are not writes; ``self.x`` in a subclass is keyed by
the subclass, not by the base that wrote it; python globals bound by ``for``/``with`` at module scope are ignored.
Block attribution (which block owns a line) is done by the caller, from our own declaration ranges.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .imports_pass import _line, _py_root, _txt
from .ts_pass import _parser, language_of


@dataclass(frozen=True)
class Heritage:
    cls_name: str
    cls_line: int
    kind: str           # inheritance | implements
    name: str           # last component of the base (`Session` in `requests.Session`)
    root: str           # first identifier (`requests`)
    text: str           # as written, without type arguments
    line: int


@dataclass(frozen=True)
class TypeRef:
    name: str
    root: str
    text: str
    line: int


@dataclass(frozen=True)
class ArgRef:
    """A bare name or dotted name (never a call result) passed as an argument: ``app.get("/x", handler)``."""
    callee: str             # last component of the callee (`get`)
    callee_root: str        # first identifier of the callee (`app`)
    callee_text: str        # as written (`app.get`)
    position: int           # index among the call's arguments
    keyword: str | None     # python keyword argument name (`target` in `Thread(target=fn)`)
    arg_text: str           # as written (`handler`, `self.on_done`, `utils.fn`)
    line: int


@dataclass(frozen=True)
class Access:
    scope: str          # attr | global
    name: str
    mode: str           # write | read
    line: int
    cls_name: str | None = None
    cls_line: int | None = None


@dataclass
class EdgeFacts:
    language: str
    heritage: list[Heritage] = field(default_factory=list)
    type_refs: list[TypeRef] = field(default_factory=list)
    arg_refs: list[ArgRef] = field(default_factory=list)
    accesses: list[Access] = field(default_factory=list)


def _walk(node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


@dataclass(frozen=True)
class _St:
    shadow: frozenset = frozenset()
    gl: frozenset = frozenset()          # python: names declared `global` in an enclosing function
    in_fn: bool = False
    in_cls_body: bool = False            # python: directly in a class body
    cls: tuple | None = None             # (class name, class line)
    me: str | None = None                # python: name of `self`; js: "this" when `this` is the instance


# ---- python ---------------------------------------------------------------------------------------------------
_PY_SKIP = {"import_statement", "import_from_statement", "future_import_statement", "global_statement",
            "nonlocal_statement"}
_PY_COMP = {"list_comprehension", "set_comprehension", "dictionary_comprehension", "generator_expression"}
_PY_MODULE_BLOCKS = {"if_statement", "elif_clause", "else_clause", "try_statement", "except_clause", "finally_clause",
                     "with_statement", "for_statement", "while_statement", "block", "expression_statement"}


def _py_targets(n):
    t = n.type
    if t == "identifier":
        yield n
    elif t in ("pattern_list", "tuple_pattern", "list_pattern", "tuple", "list", "parenthesized_expression",
               "list_splat_pattern"):
        for c in n.named_children:
            yield from _py_targets(c)


def _py_param_names(params) -> list[str]:
    out = []
    for c in params.named_children if params is not None else []:
        t = c.type
        if t == "identifier":
            out.append(_txt(c))
        elif t in ("default_parameter", "typed_default_parameter"):
            nm = c.child_by_field_name("name")
            if nm is not None and nm.type == "identifier":
                out.append(_txt(nm))
        elif t in ("typed_parameter", "list_splat_pattern", "dictionary_splat_pattern"):
            first = next((x for x in c.named_children if x.type == "identifier"), None)
            if first is not None:
                out.append(_txt(first))
    return out


def _py_locals(fn) -> tuple[set[str], set[str]]:
    """(names bound in this function, names declared global/nonlocal). Does not enter nested scopes."""
    names, gdecl = set(_py_param_names(fn.child_by_field_name("parameters"))), set()
    stack = list(fn.child_by_field_name("body").children) if fn.child_by_field_name("body") is not None else []
    while stack:
        n = stack.pop()
        t = n.type
        if t in ("function_definition", "class_definition"):
            nm = n.child_by_field_name("name")
            if nm is not None:
                names.add(_txt(nm))
            continue
        if t == "lambda":
            continue
        if t in ("global_statement", "nonlocal_statement"):
            gdecl.update(_txt(c) for c in n.named_children if c.type == "identifier")
            continue
        if t in ("assignment", "augmented_assignment", "for_statement", "for_in_clause"):
            left = n.child_by_field_name("left")
            if left is not None:
                names.update(_txt(x) for x in _py_targets(left))
        elif t == "named_expression":
            nm = n.child_by_field_name("name")
            if nm is not None:
                names.add(_txt(nm))
        elif t in ("as_pattern", "import_statement", "import_from_statement"):
            for c in _walk(n):
                if c.type == "as_pattern_target" or (c.type == "identifier" and c.parent is not None
                                                     and c.parent.type in ("aliased_import",)):
                    names.add(_txt(c))
            if t == "import_statement":
                names.update(_txt(c).split(".")[0] for c in n.children_by_field_name("name") if c.type == "dotted_name")
            elif t == "import_from_statement":
                names.update(_txt(c) for c in n.children_by_field_name("name") if c.type == "dotted_name")
        elif t == "except_clause":
            names.update(_txt(c) for c in n.named_children if c.type == "identifier")
        stack.extend(n.children)
    return names - gdecl, gdecl


def _py_module_vars(root) -> dict[str, int]:
    """Names assigned at module scope (outside def/class) -> first line."""
    out: dict[str, int] = {}
    stack = list(root.children)
    while stack:
        n = stack.pop()
        t = n.type
        if t == "assignment" or t == "augmented_assignment":
            left = n.child_by_field_name("left")
            if left is not None and (t == "augmented_assignment" or n.child_by_field_name("right") is not None):
                for x in _py_targets(left):
                    out.setdefault(_txt(x), _line(n))
        elif t in _PY_MODULE_BLOCKS:
            stack.extend(n.children)
    return out


_DOTTED = re.compile(r"^[A-Za-z_$][\w$]*(\.[A-Za-z_$][\w$]*)*$")


def _arg_refs(call, callee, args, f: EdgeFacts, is_py: bool) -> None:
    if callee is None or args is None:
        return
    text = "".join(_txt(callee).split())
    if not _DOTTED.match(text):
        return
    parts = text.split(".")
    i = 0
    for a in args.named_children:
        if a.type == "comment":
            continue
        kw, v = None, a
        if is_py and a.type == "keyword_argument":
            kw, v = _txt(a.child_by_field_name("name")), a.child_by_field_name("value")
        if v is not None and v.type in ("identifier", "attribute", "member_expression"):
            at = "".join(_txt(v).split())
            if _DOTTED.match(at):
                f.arg_refs.append(ArgRef(parts[-1], parts[0], text, i, kw, at, _line(a)))
        i += 1


def _py_facts(root, f: EdgeFacts) -> None:
    for n in _walk(root):
        if n.type == "call":
            _arg_refs(n, n.child_by_field_name("function"), n.child_by_field_name("arguments"), f, True)
    for n in _walk(root):
        if n.type == "class_definition":
            sup = n.child_by_field_name("superclasses")
            nm = _txt(n.child_by_field_name("name"))
            for c in sup.named_children if sup is not None else []:
                if c.type == "subscript":
                    c = c.child_by_field_name("value")
                if c.type == "identifier":
                    text = name = rt = _txt(c)
                elif c.type == "attribute":
                    text, name, rt = _txt(c), _txt(c.child_by_field_name("attribute")), _py_root(c)
                else:
                    continue                                    # keyword argument (metaclass=...), call, ...
                f.heritage.append(Heritage(nm, _line(n), "inheritance", name, rt or name, text, _line(c)))

    mvars = _py_module_vars(root)

    def acc(scope, name, mode, node, st):
        f.accesses.append(Access(scope, name, mode, _line(node), *(st.cls if scope == "attr" else (None, None))))

    def visit(n, st: _St) -> None:
        t = n.type
        if t in _PY_SKIP:
            return
        if t == "function_definition":
            params = n.child_by_field_name("parameters")
            loc, gdecl = _py_locals(n)
            me = st.me
            par = n.parent
            if par is not None and par.type == "decorated_definition":
                par = par.parent
            if st.in_cls_body and par is not None and par.type == "block":
                decos = [_txt(d) for d in n.parent.children if d.type == "decorator"] if n.parent.type == \
                    "decorated_definition" else []
                first = _py_param_names(params)[:1]
                me = first[0] if first and not any("staticmethod" in d for d in decos) else None
            ns = _St((st.shadow - gdecl) | loc, st.gl | gdecl, True, False, st.cls, me)
            if params is not None:
                for p in params.named_children:
                    if p.type in ("default_parameter", "typed_default_parameter"):
                        visit(p.child_by_field_name("value"), st)
                    if p.type in ("typed_parameter", "typed_default_parameter"):
                        ty = p.child_by_field_name("type")
                        if ty is not None:
                            visit(ty, st)
            rt = n.child_by_field_name("return_type")
            if rt is not None:
                visit(rt, st)
            body = n.child_by_field_name("body")
            if body is not None:
                visit(body, ns)
            return
        if t == "lambda":
            ns = _St(st.shadow | set(_py_param_names(n.child_by_field_name("parameters"))), st.gl, True, False,
                     st.cls, st.me)
            visit(n.child_by_field_name("body"), ns)
            return
        if t == "class_definition":
            ns = _St(st.shadow, st.gl, st.in_fn, True, (_txt(n.child_by_field_name("name")), _line(n)), None)
            for c in n.children:
                if c.type == "block":
                    visit(c, ns)
                elif c.type == "argument_list":
                    visit(c, st)
            return
        if t in _PY_COMP:
            bound = {_txt(x) for c in n.children if c.type == "for_in_clause"
                     for x in _py_targets(c.child_by_field_name("left"))}
            st = _St(st.shadow | bound, st.gl, st.in_fn, st.in_cls_body, st.cls, st.me)
        if t in ("assignment", "augmented_assignment"):
            left, right = n.child_by_field_name("left"), n.child_by_field_name("right")
            aug = t == "augmented_assignment"
            has_value = right is not None
            targets = []
            if left is not None:
                stack = [left]
                while stack:
                    x = stack.pop()
                    if x.type in ("pattern_list", "tuple_pattern", "list_pattern", "tuple", "list",
                                  "parenthesized_expression", "list_splat_pattern"):
                        stack.extend(x.named_children)
                    else:
                        targets.append(x)
            for x in targets:
                if x.type == "identifier":
                    nm = _txt(x)
                    if nm in mvars and has_value and ((not st.in_fn and not st.in_cls_body)
                                                     or (st.in_fn and nm in st.gl)):
                        acc("global", nm, "write", x, st)
                    if aug and nm in mvars and nm not in st.shadow:
                        acc("global", nm, "read", x, st)
                elif x.type == "attribute" and st.me and x.child_by_field_name("object") is not None \
                        and x.child_by_field_name("object").type == "identifier" \
                        and _txt(x.child_by_field_name("object")) == st.me and st.cls:
                    nm = _txt(x.child_by_field_name("attribute"))
                    if has_value:
                        acc("attr", nm, "write", x, st)
                    if aug:
                        acc("attr", nm, "read", x, st)
                else:
                    visit(x, st)
            for fld in ("right", "type"):
                c = n.child_by_field_name(fld)
                if c is not None:
                    visit(c, st)
            return
        if t == "attribute":
            obj = n.child_by_field_name("object")
            if st.me and st.cls and obj is not None and obj.type == "identifier" and _txt(obj) == st.me:
                p = n.parent
                if not (p is not None and p.type == "call" and p.child_by_field_name("function") == n):
                    acc("attr", _txt(n.child_by_field_name("attribute")), "read", n, st)
                return
            visit(obj, st)
            return
        if t == "keyword_argument":
            visit(n.child_by_field_name("value"), st)
            return
        if t == "identifier":
            nm = _txt(n)
            if nm in mvars and nm not in st.shadow:
                acc("global", nm, "read", n, st)
            return
        for c in n.named_children:
            visit(c, st)

    visit(root, _St())


# ---- javascript / typescript -----------------------------------------------------------------------------------
_JS_FUNCS = {"function_declaration", "function_expression", "function", "generator_function",
             "generator_function_declaration"}
_JS_FNISH = _JS_FUNCS | {"arrow_function", "class", "class_declaration", "abstract_class_declaration"}
_JS_CLASSES = {"class_declaration", "abstract_class_declaration", "class"}


def _js_names(n) -> list[str]:
    if n is None:
        return []
    t = n.type
    if t in ("identifier", "shorthand_property_identifier_pattern"):
        return [_txt(n)]
    if t in ("required_parameter", "optional_parameter"):
        return _js_names(n.child_by_field_name("pattern"))
    if t == "assignment_pattern":
        return _js_names(n.child_by_field_name("left"))
    if t == "pair_pattern":
        return _js_names(n.child_by_field_name("value"))
    if t in ("object_pattern", "array_pattern", "rest_pattern"):
        return [x for c in n.named_children for x in _js_names(c)]
    return []


def _js_param_names(fn) -> set[str]:
    out: set[str] = set()
    p = fn.child_by_field_name("parameters")
    if p is not None:
        for c in p.named_children:
            out.update(_js_names(c))
    one = fn.child_by_field_name("parameter")
    out.update(_js_names(one))
    return out


def _js_locals(fn) -> set[str]:
    names = _js_param_names(fn)
    body = fn.child_by_field_name("body")
    stack = [body] if body is not None else []
    while stack:
        n = stack.pop()
        t = n.type
        if t in _JS_FUNCS or t in _JS_CLASSES or t == "arrow_function" or t == "method_definition":
            nm = n.child_by_field_name("name")
            if nm is not None and t != "method_definition":
                names.add(_txt(nm))
            continue
        if t == "variable_declarator":
            names.update(_js_names(n.child_by_field_name("name")))
        elif t == "catch_clause":
            names.update(_js_names(n.child_by_field_name("parameter")))
        elif t == "for_in_statement" and n.child_by_field_name("kind") is not None:
            names.update(_js_names(n.child_by_field_name("left")))
        stack.extend(n.children)
    return names


def _js_is_value_fn(v) -> bool:
    return v is not None and v.type in _JS_FNISH


def _js_is_require(v) -> bool:
    return v is not None and v.type == "call_expression" and v.child_by_field_name("function") is not None \
        and _txt(v.child_by_field_name("function")) == "require"


def _js_module_vars(root) -> dict[str, int]:
    out: dict[str, int] = {}
    stack = list(root.children)
    while stack:
        n = stack.pop()
        t = n.type
        if t == "export_statement":
            stack.extend(n.children)
        elif t in ("lexical_declaration", "variable_declaration"):
            for d in n.named_children:
                if d.type != "variable_declarator":
                    continue
                v = d.child_by_field_name("value")
                if _js_is_value_fn(v) or _js_is_require(v):
                    continue
                for nm in _js_names(d.child_by_field_name("name")):
                    out.setdefault(nm, _line(d))
    return out


def _js_heritage_target(c):
    """(name, root, text) of a base-class / interface expression, or None."""
    t = c.type
    if t in ("identifier", "type_identifier"):
        s = _txt(c)
        return s, s, s
    if t == "generic_type":
        return _js_heritage_target(c.child_by_field_name("name"))
    if t in ("member_expression", "nested_type_identifier"):
        txt = "".join(_txt(c).split())
        parts = [p for p in txt.split(".") if p]
        return (parts[-1], parts[0], ".".join(parts)) if parts else None
    return None


_TS_DECLS = {"class_declaration", "abstract_class_declaration", "interface_declaration", "type_alias_declaration",
             "enum_declaration", "class"}
_TS_HERITAGE = {"extends_clause", "implements_clause", "extends_type_clause"}


def _ts_is_heritage_target(n) -> bool:
    cur = n
    while cur.parent is not None and cur.parent.type in ("generic_type", "nested_type_identifier") and \
            (cur.parent.type == "nested_type_identifier" or cur.parent.child_by_field_name("name") == cur):
        cur = cur.parent
    return cur.parent is not None and cur.parent.type in _TS_HERITAGE


def _ts_type_refs(root, f: EdgeFacts) -> None:
    tparams = {_txt(x.child_by_field_name("name")) for x in _walk(root)
               if x.type == "type_parameter" and x.child_by_field_name("name") is not None}
    for n in _walk(root):
        t = n.type
        if t == "nested_type_identifier":
            parts = [p for p in "".join(_txt(n).split()).split(".") if p]
            if parts and not _ts_is_heritage_target(n):
                f.type_refs.append(TypeRef(parts[-1], parts[0], ".".join(parts), _line(n)))
        elif t == "type_identifier":
            p = n.parent
            if p is None or p.type in ("nested_type_identifier", "type_parameter"):
                continue
            if p.type in _TS_DECLS and p.child_by_field_name("name") == n:
                continue
            if _txt(n) in tparams or _ts_is_heritage_target(n):
                continue
            f.type_refs.append(TypeRef(_txt(n), _txt(n), _txt(n), _line(n)))


def _js_facts(root, f: EdgeFacts) -> None:
    for n in _walk(root):
        if n.type == "call_expression":
            _arg_refs(n, n.child_by_field_name("function"), n.child_by_field_name("arguments"), f, False)
        elif n.type == "new_expression":
            _arg_refs(n, n.child_by_field_name("constructor"), n.child_by_field_name("arguments"), f, False)
    if f.language in ("typescript", "tsx"):
        _ts_type_refs(root, f)
    for n in _walk(root):
        t = n.type
        if t in _JS_CLASSES or t == "interface_declaration":
            nm = n.child_by_field_name("name")
            if nm is None:
                continue
            name, line = _txt(nm), _line(n)
            for c in n.children:
                groups = []
                if c.type == "class_heritage":
                    for h in c.named_children:
                        if h.type == "extends_clause":
                            groups.append(("inheritance", [x for x in h.named_children if x.type != "type_arguments"]))
                        elif h.type == "implements_clause":
                            groups.append(("implements", list(h.named_children)))
                        else:
                            groups.append(("inheritance", [h]))             # plain javascript: `extends <expr>`
                elif c.type == "extends_type_clause":
                    groups.append(("inheritance", [x for x in c.named_children if x.type != "type_arguments"]))
                for kind, items in groups:
                    for x in items:
                        tgt = _js_heritage_target(x)
                        if tgt:
                            f.heritage.append(Heritage(name, line, kind, tgt[0], tgt[1], tgt[2], _line(x)))

    mvars = _js_module_vars(root)

    def acc(scope, name, mode, node, st):
        f.accesses.append(Access(scope, name, mode, _line(node), *(st.cls if scope == "attr" else (None, None))))

    def this_member(x, st) -> str | None:
        if st.me == "this" and st.cls and x.type == "member_expression":
            o, p = x.child_by_field_name("object"), x.child_by_field_name("property")
            if o is not None and o.type == "this" and p is not None \
                    and p.type in ("property_identifier", "private_property_identifier"):
                return _txt(p)
        return None

    def write_target(x, st, aug: bool) -> bool:
        if x.type == "identifier":
            nm = _txt(x)
            if nm in mvars and nm not in st.shadow:
                acc("global", nm, "write", x, st)
                if aug:
                    acc("global", nm, "read", x, st)
            return True
        nm = this_member(x, st)
        if nm is not None:
            acc("attr", nm, "write", x, st)
            if aug:
                acc("attr", nm, "read", x, st)
            return True
        return False

    def visit(n, st: _St) -> None:
        t = n.type
        if t in ("import_statement", "export_clause", "import_clause"):
            return
        if t in _JS_FUNCS or t == "arrow_function" or t == "method_definition":
            ns = _St(st.shadow | _js_locals(n), st.gl, True, False, st.cls,
                     "this" if t == "method_definition" and st.cls else (st.me if t == "arrow_function" else None))
            for fld in ("parameters", "parameter"):
                p = n.child_by_field_name(fld)
                if p is not None and p.type == "formal_parameters":
                    for c in p.named_children:
                        d = c.child_by_field_name("value")
                        if d is not None:
                            visit(d, st)
            body = n.child_by_field_name("body")
            if body is not None:
                visit(body, ns)
            return
        if t in _JS_CLASSES:
            nm = n.child_by_field_name("name")
            ns = _St(st.shadow, st.gl, st.in_fn, False, (_txt(nm), _line(n)) if nm is not None else None, None)
            for c in n.children:
                if c.type == "class_body":
                    for m in c.named_children:
                        if m.type in ("public_field_definition", "field_definition"):
                            v = m.child_by_field_name("value")
                            if v is not None:
                                visit(v, _St(st.shadow, st.gl, True, False, ns.cls, "this" if ns.cls else None))
                        else:
                            visit(m, ns)
                elif c.type == "class_heritage":
                    visit(c, st)
            return
        if t in ("lexical_declaration", "variable_declaration"):
            for d in n.named_children:
                if d.type != "variable_declarator":
                    continue
                v = d.child_by_field_name("value")
                nm = d.child_by_field_name("name")
                if v is not None:
                    if nm is not None and nm.type == "identifier" and not st.in_fn and _txt(nm) in mvars \
                            and not _js_is_value_fn(v) and not _js_is_require(v):
                        acc("global", _txt(nm), "write", nm, st)
                    visit(v, st)
            return
        if t in ("assignment_expression", "augmented_assignment_expression"):
            left, right = n.child_by_field_name("left"), n.child_by_field_name("right")
            aug = t == "augmented_assignment_expression"
            if left is not None and not write_target(left, st, aug):
                visit(left, st)
            if right is not None:
                visit(right, st)
            return
        if t == "update_expression":
            arg = n.child_by_field_name("argument")
            if arg is not None and not write_target(arg, st, True):
                visit(arg, st)
            return
        if t == "member_expression":
            nm = this_member(n, st)
            if nm is not None:
                p = n.parent
                if not (p is not None and p.type == "call_expression" and p.child_by_field_name("function") == n):
                    acc("attr", nm, "read", n, st)
                return
            visit(n.child_by_field_name("object"), st)
            return
        if t in ("identifier", "shorthand_property_identifier"):
            nm = _txt(n)
            if nm in mvars and nm not in st.shadow:
                acc("global", nm, "read", n, st)
            return
        for c in n.named_children:
            visit(c, st)

    visit(root, _St())


def extract_edge_facts(path: str, source: bytes) -> EdgeFacts | None:
    lang = language_of(path)
    if lang is None:
        return None
    root = _parser(lang).parse(source).root_node
    f = EdgeFacts(lang)
    (_py_facts if lang == "python" else _js_facts)(root, f)
    f.heritage.sort(key=lambda h: (h.line, h.name))
    f.type_refs.sort(key=lambda r: (r.line, r.text))
    f.arg_refs.sort(key=lambda r: (r.line, r.position))
    f.accesses.sort(key=lambda a: (a.line, a.scope, a.name, a.mode))
    return f
