"""What the labeling needs from the syntax tree (tree-sitter, the grammars the indexer already uses: python, javascript, typescript, tsx).

  find_function    the function / method node that is a block
  find_branches    if / elif / else chains, switch and match statements, as arms with a line range and a condition expression
  params_of        a function's parameters (name, default text, rest / keyword-only)
  calls_at         the calls of one name on one line, with their arguments

A file in another language (go, rust, ...) or one that does not parse gives no tree; the callers then fall back to line-based chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from adapter.ts_pass import _end_line, _parser, language_of

FUNC_TYPES = {"function_definition", "function_declaration", "generator_function_declaration", "method_definition", "arrow_function",
              "function_expression", "function", "generator_function"}
BRANCH_TYPES = {"if_statement", "switch_statement", "match_statement"}
CALL_TYPES = {"call", "call_expression", "new_expression"}
_STOPS = {"break_statement", "return_statement", "throw_statement", "continue_statement", "raise_statement"}


class Tree:
    def __init__(self, text: str, path: str):
        self.language = language_of(path)
        self.src = text.encode("utf8")
        self.lines = text.splitlines()
        self.root = _parser(self.language).parse(self.src).root_node if self.language else None

    def text(self, node) -> str:
        return self.src[node.start_byte:node.end_byte].decode("utf8", "replace")

    @staticmethod
    def first(node) -> int:
        return node.start_point[0] + 1

    @staticmethod
    def last(node) -> int:
        return _end_line(node)


class Syntax:
    """Parsed files, kept for the run. ``text(file)`` gives the source."""

    def __init__(self, text: Callable[[str], str | None]):
        self._text, self._trees = text, {}

    def tree(self, file: str) -> Tree | None:
        if file not in self._trees:
            t = self._text(file)
            tree = Tree(t, file) if t is not None else None
            self._trees[file] = tree if tree is not None and tree.root is not None else None
        return self._trees[file]


# ---- functions -----------------------------------------------------------------------------------------------------------------------
def find_function(tree: Tree, start: int, end: int):
    """The outermost function node that ends on ``end`` and does not start before ``start``."""
    best, stack = None, [tree.root]
    while stack:
        n = stack.pop()
        if n.type in FUNC_TYPES and tree.first(n) >= start and tree.last(n) == end and (best is None or n.start_byte < best.start_byte):
            best = n
        stack.extend(n.children)
    return best


def body_nodes(tree: Tree, fn) -> list:
    body = fn.child_by_field_name("body") if fn is not None else None
    return list(body.named_children) if body is not None and body.type in ("block", "statement_block") else []


# ---- branches ------------------------------------------------------------------------------------------------------------------------
@dataclass
class Arm:
    start: int                                 # header line; the arm runs to the line before the next header (the last one to the branch end)
    end: int
    kind: str                                  # if | elif | else | case | default
    cond: str | None                           # a condition expression (python syntax after to_python), None = cannot be evaluated
    label: str                                 # for outlines: ``if kind == "a"``
    body: list = field(default_factory=list)   # the statement nodes inside the arm


@dataclass
class Branch:
    start: int
    end: int
    arms: list[Arm]


def _strip_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        for i, ch in enumerate(s):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and i < len(s) - 1:
                return s
        s = s[1:-1].strip()
    return s


def _stmts(node) -> list:
    if node is None:
        return []
    return list(node.named_children) if node.type in ("block", "statement_block") else [node]


def _tile(arms: list[Arm], branch_end: int) -> Branch | None:
    """Arms run header to header; None when two headers share a line (``if a: f()  else: g()``): not usable as arms."""
    if not arms or any(b.start <= a.start for a, b in zip(arms, arms[1:])):
        return None
    for a, b in zip(arms, arms[1:]):
        a.end = b.start - 1
    arms[-1].end = branch_end
    return Branch(arms[0].start, branch_end, arms)


def _if_arms(tree: Tree, node, kind: str, arms: list[Arm]) -> None:
    cond = _strip_parens(tree.text(node.child_by_field_name("condition")))
    arms.append(Arm(tree.first(node), tree.last(node), kind, cond, f"{kind} {cond}", _stmts(node.child_by_field_name("consequence"))))
    for alt in node.children_by_field_name("alternative"):
        if alt.type == "elif_clause":                                         # python
            c = _strip_parens(tree.text(alt.child_by_field_name("condition")))
            arms.append(Arm(tree.first(alt), tree.last(alt), "elif", c, f"elif {c}", _stmts(alt.child_by_field_name("consequence"))))
        elif alt.type == "else_clause":
            inner = next((c for c in alt.named_children if c.type == "if_statement"), None)
            if inner is not None:                                              # js / ts: else if
                before = len(arms)
                _if_arms(tree, inner, "elif", arms)
                arms[before].start = tree.first(alt)
            else:
                body = alt.child_by_field_name("body") or (alt.named_children[0] if alt.named_children else None)
                arms.append(Arm(tree.first(alt), tree.last(alt), "else", "True", "else", _stmts(body)))


def _eq(subject: str, lit: str) -> str:
    return f"({subject}) == ({lit})"


def _pattern_expr(subject: str, pattern: str) -> str | None:
    alts = [p.strip() for p in re.split(r"\|(?![^()\[\]{}]*[)\]}])", pattern)]
    out = []
    for p in alts:
        if re.fullmatch(r"_|[a-z_]\w*", p) and p not in ("None", "True", "False"):
            out.append("True")                                                # wildcard / capture: always matches
        elif re.fullmatch(r"""-?\d+(\.\d+)?|"[^"\\]*"|'[^'\\]*'|None|True|False""", p):
            out.append(_eq(subject, p))
        else:
            return None
    return " or ".join(out)


def _match_branch(tree: Tree, node) -> Branch | None:
    subject = tree.text(node.child_by_field_name("subject")).strip()
    body = node.child_by_field_name("body")
    arms: list[Arm] = []
    for c in (body.named_children if body is not None else []):
        if c.type != "case_clause":
            continue
        pats = [tree.text(p) for p in c.named_children if p.type == "case_pattern"]
        expr = _pattern_expr(subject, pats[0]) if pats else None
        guard = c.child_by_field_name("guard")
        if expr is not None and guard is not None:
            g = re.sub(r"^if\s+", "", tree.text(guard).strip())
            expr = f"({expr}) and ({g})"
        arms.append(Arm(tree.first(c), tree.last(c), "case", expr, "case " + (pats[0].strip() if pats else "?"), _stmts(c.child_by_field_name("consequence"))))
    return _tile(arms, tree.last(node))


def _switch_branch(tree: Tree, node) -> Branch | None:
    subject = _strip_parens(tree.text(node.child_by_field_name("value")))
    body = node.child_by_field_name("body")
    cases = [c for c in (body.named_children if body is not None else []) if c.type in ("switch_case", "switch_default")]
    arms: list[Arm] = []
    pending: list[str] = []
    first_line = None
    for i, c in enumerate(cases):
        stmts = [x for x in c.named_children if x.id != (c.child_by_field_name("value").id if c.child_by_field_name("value") is not None else None)]
        first_line = first_line if first_line is not None else tree.first(c)
        if c.type == "switch_case":
            pending.append(_eq(subject, tree.text(c.child_by_field_name("value")).strip()))
        else:
            pending.append("True")
        if not stmts and i < len(cases) - 1:
            continue                                                         # an empty case falls into the next one: they share a body
        expr: str | None = " or ".join(pending)
        if stmts and i < len(cases) - 1 and stmts[-1].type not in _STOPS:
            expr = None                                                      # falls through into the next case: the arm's rows are not the case's
        label = ("default" if c.type == "switch_default" and len(pending) == 1 else "case " + " / ".join(pending))
        arms.append(Arm(first_line, tree.last(c), "default" if c.type == "switch_default" else "case", expr, label, stmts))
        pending, first_line = [], None
    return _tile(arms, tree.last(node))


def branch_of(tree: Tree, node) -> Branch | None:
    if node.type == "if_statement":
        arms: list[Arm] = []
        _if_arms(tree, node, "if", arms)
        return _tile(arms, tree.last(node))
    if node.type == "match_statement":
        return _match_branch(tree, node)
    if node.type == "switch_statement":
        return _switch_branch(tree, node)
    return None


def find_branches(tree: Tree, nodes: list, lo: int, hi: int, descend: bool) -> list[Branch]:
    """The branches among ``nodes`` that lie inside lines lo..hi; with ``descend`` also the shallowest ones inside other statements."""
    out: list[Branch] = []
    for n in nodes:
        if tree.last(n) < lo or tree.first(n) > hi:
            continue
        if n.type in BRANCH_TYPES:
            b = branch_of(tree, n)
            if b is not None and lo <= b.start and b.end <= hi:
                out.append(b)
                continue
        if descend and n.named_child_count:
            out.extend(find_branches(tree, list(n.named_children), lo, hi, True))
    return sorted(out, key=lambda b: b.start)


# ---- parameters and call sites ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Param:
    name: str | None                           # None: a destructured parameter (it takes a position but has no name)
    default: str | None = None                 # the default as written
    rest: bool = False                         # *args / ...rest
    keyword_only: bool = False


def params_of(tree: Tree, fn) -> list[Param]:
    node = fn.child_by_field_name("parameters") if fn is not None else None
    if node is None:
        return []
    out: list[Param] = []
    kw_only = False
    for c in node.named_children:
        t = c.type
        if t in ("identifier",):
            out.append(Param(tree.text(c), None, False, kw_only))
        elif t in ("default_parameter", "typed_default_parameter"):
            out.append(Param(tree.text(c.child_by_field_name("name")), tree.text(c.child_by_field_name("value")), False, kw_only))
        elif t == "typed_parameter":
            inner = next((x for x in c.named_children if x.type in ("identifier", "list_splat_pattern", "dictionary_splat_pattern")), None)
            if inner is not None and inner.type == "identifier":
                out.append(Param(tree.text(inner), None, False, kw_only))
            elif inner is not None and inner.type == "list_splat_pattern":
                out.append(Param(tree.text(inner).lstrip("*"), None, True, True))
                kw_only = True
        elif t == "list_splat_pattern":
            out.append(Param(tree.text(c).lstrip("*"), None, True, True))
            kw_only = True
        elif t == "keyword_separator":
            kw_only = True
        elif t in ("required_parameter", "optional_parameter"):
            pat = c.child_by_field_name("pattern")
            val = c.child_by_field_name("value")
            if pat is not None and pat.type == "rest_pattern":
                out.append(Param(tree.text(pat).lstrip("."), None, True, True))
            else:
                out.append(Param(tree.text(pat) if pat is not None and pat.type == "identifier" else None, tree.text(val) if val is not None else None))
        elif t == "assignment_pattern":
            left = c.child_by_field_name("left")
            out.append(Param(tree.text(left) if left.type == "identifier" else None, tree.text(c.child_by_field_name("right"))))
        elif t == "rest_pattern":
            out.append(Param(tree.text(c).lstrip("."), None, True, True))
        elif t in ("object_pattern", "array_pattern"):
            out.append(Param(None))
    return out


@dataclass
class CallArgs:
    positional: list[str]                      # argument source texts, in order
    keywords: dict[str, str]
    spread: bool = False                       # *args / **kwargs / ...spread among the arguments: what they bind is unknown


def _callee_name(tree: Tree, call) -> str | None:
    f = call.child_by_field_name("constructor") if call.type == "new_expression" else call.child_by_field_name("function")
    if f is None:
        return None
    if f.type in ("identifier", "property_identifier", "type_identifier"):
        return tree.text(f)
    attr = f.child_by_field_name("attribute") or f.child_by_field_name("property")
    return tree.text(attr) if attr is not None else None


def calls_at(tree: Tree, line: int, names: set[str]) -> list[CallArgs]:
    """The calls on ``line`` whose callee's last name is one of ``names`` (a call that starts on an earlier line counts when its callee does)."""
    out: list[CallArgs] = []
    stack = [tree.root]
    while stack:
        n = stack.pop()
        if n.type in CALL_TYPES and tree.first(n) <= line <= tree.last(n) and _callee_name(tree, n) in names:
            f = n.child_by_field_name("constructor") if n.type == "new_expression" else n.child_by_field_name("function")
            if f is not None and tree.first(f) <= line <= tree.last(f):
                args = n.child_by_field_name("arguments")
                ca = CallArgs([], {})
                for a in (args.named_children if args is not None else []):
                    if a.type in ("list_splat", "dictionary_splat", "spread_element"):
                        ca.spread = True
                    elif a.type == "keyword_argument":
                        ca.keywords[tree.text(a.child_by_field_name("name"))] = tree.text(a.child_by_field_name("value"))
                    elif a.type != "comment":
                        ca.positional.append(tree.text(a))
                out.append(ca)
        stack.extend(n.children)
    return sorted(out, key=lambda c: (c.positional, sorted(c.keywords.items())))
