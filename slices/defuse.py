"""Definitions and uses of local names inside one function (tree-sitter: python, javascript, typescript, tsx).

``analyze`` lists every definition (parameter, assignment, loop target, ``with ... as``, ``except ... as``, import, nested function / class name,
declaration) with the lines of the statement that makes it, and every use of a name. ``reaching(name, line)`` is the nearest preceding definition:
control flow is ignored (an ``if`` / ``else`` pair counts as the later of the two), which is enough to say which part of a block a later part needs.
Names that are not defined inside the function (globals, builtins, imports of other scopes) have no definition and are ignored.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sections.syntax import FUNC_TYPES, Tree

PATTERN_LEAVES = {"identifier", "shorthand_property_identifier_pattern"}
SKIP_IN_PATTERN = {"attribute", "subscript", "member_expression", "subscript_expression"}


@dataclass(frozen=True)
class Def:
    name: str
    line: int                                  # where the name is bound
    first: int                                 # the lines of the whole defining statement
    last: int


@dataclass
class DefUse:
    defs: list[Def] = field(default_factory=list)
    uses: list[tuple[str, int]] = field(default_factory=list)

    def reaching(self, name: str, line: int) -> Def | None:
        cands = [d for d in self.defs if d.name == name and d.line < line]
        return max(cands, key=lambda d: (d.line, d.first)) if cands else None


def _pattern_names(tree: Tree, node) -> list:
    """The identifier nodes a pattern binds (``a``, ``(a, b)``, ``{a, b: c}``, ``*rest``); attribute and subscript targets bind nothing."""
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        if n is None or n.type in SKIP_IN_PATTERN:
            continue
        if n.type in PATTERN_LEAVES:
            out.append(n)
        elif n.type == "pair_pattern":
            stack.append(n.child_by_field_name("value"))
        elif n.type == "object_assignment_pattern":
            stack.append(n.child_by_field_name("left"))
        else:
            stack.extend(n.named_children)
    return out


def analyze(tree: Tree, fn) -> DefUse:
    du = DefUse()
    bound: set[int] = set()                    # node ids of identifiers that are definitions, or names that are not uses

    def add(ident, stmt_first: int, stmt_last: int) -> None:
        bound.add(ident.id)
        du.defs.append(Def(tree.text(ident), tree.first(ident), stmt_first, stmt_last))

    def header(n) -> tuple[int, int]:
        body = n.child_by_field_name("body")
        first = tree.first(n)
        return first, max(first, (tree.first(body) - 1) if body is not None and tree.first(body) > first else first)

    def bind(pattern, first: int, last: int) -> None:
        for ident in _pattern_names(tree, pattern):
            add(ident, first, last)

    # the parameters of the function itself and of nested ones: bound at the header
    stack = [fn]
    while stack:
        n = stack.pop()
        t = n.type
        stack.extend(n.children)
        if t in FUNC_TYPES:
            first, last = header(n)
            p = n.child_by_field_name("parameters") or n.child_by_field_name("parameter")
            if p is not None:
                if p.type in ("identifier",):
                    add(p, first, last)
                for c in p.named_children:
                    inner = c
                    if c.type in ("default_parameter", "typed_default_parameter"):
                        inner = c.child_by_field_name("name")
                    elif c.type in ("typed_parameter", "required_parameter", "optional_parameter"):
                        inner = c.child_by_field_name("pattern") or next((x for x in c.named_children if x.type != "type"), None)
                    elif c.type == "assignment_pattern":
                        inner = c.child_by_field_name("left")
                    if inner is not None and inner.type in ("list_splat_pattern", "dictionary_splat_pattern", "rest_pattern"):
                        bind(inner, first, last)
                    elif inner is not None:
                        bind(inner, first, last)
            name = n.child_by_field_name("name")
            if name is not None and n is not fn and name.type == "identifier":
                add(name, tree.first(n), first)
            elif name is not None:
                bound.add(name.id)
        elif t == "class_definition" or t == "class_declaration":
            name = n.child_by_field_name("name")
            if name is not None:
                first, last = header(n)
                add(name, first, last)
        elif t == "assignment" or t == "augmented_assignment":
            left = n.child_by_field_name("left")
            if left is not None:
                bind(left, tree.first(n), tree.last(n))
                if t == "augmented_assignment":                                    # ``x += 1`` reads x as well
                    du.uses += [(tree.text(i), tree.first(i)) for i in _pattern_names(tree, left)]
        elif t == "named_expression":
            name = n.child_by_field_name("name")
            if name is not None:
                add(name, tree.first(n), tree.last(n))
        elif t in ("for_statement", "for_in_statement"):
            left = n.child_by_field_name("left")
            if left is not None:
                first, last = header(n)
                bind(left, first, last)
        elif t == "for_in_clause":
            left = n.child_by_field_name("left")
            if left is not None:
                bind(left, tree.first(n), tree.last(n))
        elif t == "as_pattern":                                                    # with open(f) as g / except E as e
            target = next((c for c in n.named_children if c.type == "as_pattern_target"), None)
            if target is not None:
                bind(target, tree.first(n), tree.last(n))
        elif t in ("variable_declarator",):
            name = n.child_by_field_name("name")
            if name is not None:
                stmt = n.parent
                first, last = (tree.first(stmt), tree.last(stmt)) if stmt is not None and stmt.type in ("lexical_declaration", "variable_declaration") else (tree.first(n), tree.last(n))
                bind(name, first, last)
        elif t in ("assignment_expression", "augmented_assignment_expression"):
            left = n.child_by_field_name("left")
            if left is not None and left.type == "identifier":
                add(left, tree.first(n), tree.last(n))
                if t == "augmented_assignment_expression":
                    du.uses.append((tree.text(left), tree.first(left)))
        elif t == "catch_clause":
            p = n.child_by_field_name("parameter")
            if p is not None:
                bind(p, tree.first(n), tree.first(n))
        elif t in ("import_statement", "import_from_statement"):
            for ident in _import_names(tree, n):
                add(ident, tree.first(n), tree.last(n))

    # uses: every identifier that is not a definition, not an attribute / keyword / property name and not inside an import
    stack = [fn]
    while stack:
        n = stack.pop()
        if n.type in ("import_statement", "import_from_statement"):
            continue
        stack.extend(n.children)
        if n.type in ("identifier", "shorthand_property_identifier") and n.id not in bound and not _is_label(n):
            du.uses.append((tree.text(n), tree.first(n)))
    du.defs.sort(key=lambda d: (d.line, d.name))
    du.uses.sort(key=lambda u: (u[1], u[0]))
    return du


def _is_label(n) -> bool:
    p = n.parent
    if p is None:
        return False
    if p.type == "attribute" and p.child_by_field_name("attribute") is not None and p.child_by_field_name("attribute").id == n.id:
        return True
    if p.type == "keyword_argument" and p.child_by_field_name("name") is not None and p.child_by_field_name("name").id == n.id:
        return True
    if p.type in ("function_definition", "class_definition", "function_declaration", "class_declaration", "method_definition") \
            and p.child_by_field_name("name") is not None and p.child_by_field_name("name").id == n.id:
        return True
    return False


def _import_names(tree: Tree, n) -> list:
    """The identifier nodes an import binds: ``import a.b`` -> a, ``from m import x as y`` -> y, ``import {b as c}`` -> c, ``import * as ns`` -> ns."""
    out = []
    module = n.child_by_field_name("module_name") if n.type == "import_from_statement" else None
    stack = [c for c in n.named_children if module is None or c.id != module.id]
    while stack:
        c = stack.pop()
        if c.type in ("aliased_import", "import_specifier"):
            alias = c.child_by_field_name("alias")
            name = c.child_by_field_name("name")
            pick = alias if alias is not None else name
            if pick is not None:
                out.append(pick.named_children[0] if pick.type == "dotted_name" and pick.named_children else pick)
        elif c.type == "dotted_name":
            if c.named_children:
                out.append(c.named_children[0])
        elif c.type == "identifier":
            out.append(c)
        elif c.type in ("import_clause", "named_imports", "namespace_import", "wildcard_import"):
            stack.extend(c.named_children)
    return out
