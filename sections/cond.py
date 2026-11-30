"""Evaluating a branch condition against the constant / typed arguments a caller passes.

Three-valued: True, False, or None (undecided). A name bound to a known value (a parameter the call site gave a literal, or a parameter's
literal default) is known; every other name, attribute, call or subscript is unknown. Typed arguments: ``Foo(...)`` / ``new Foo(...)`` for a class
of the repository is a ``TypeVal``; ``isinstance(x, Foo)`` / ``x instanceof Foo`` is true for the same class and undecided otherwise (a subclass
may pass), and ``typeof x`` works for literals.

JS / TS conditions are rewritten to Python syntax first (outside string literals) and evaluated the same way.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any


class _Undef:
    def __repr__(self):
        return "UNDEF"


UNDEF = _Undef()


@dataclass(frozen=True)
class TypeVal:
    """An instance of a class of the repository. ``ancestors``: the names of all its base classes; ``complete``: whether the whole chain was resolved
    (a base outside the repository, or one not found, leaves it open: a name that is not an ancestor may still be one)."""
    name: str
    ancestors: frozenset = frozenset()
    complete: bool = False


_STRING = re.compile(r"""("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')""")
_JS_SWAPS = ((re.compile(r"===|!=="), lambda m: "==" if m.group(0) == "===" else "!="),
             (re.compile(r"&&"), lambda m: " and "), (re.compile(r"\|\|"), lambda m: " or "),
             (re.compile(r"!(?!=)"), lambda m: " not "),
             (re.compile(r"\bnull\b|\bundefined\b"), lambda m: "None"), (re.compile(r"\btrue\b"), lambda m: "True"),
             (re.compile(r"\bfalse\b"), lambda m: "False"),
             (re.compile(r"\btypeof\s+([\w.]+)"), lambda m: f"__typeof__({m.group(1)})"),
             (re.compile(r"([\w.]+)\s+instanceof\s+([\w.]+)"), lambda m: f"isinstance({m.group(1)}, {m.group(2)})"))
JS_LANGS = ("javascript", "typescript", "tsx")


def _outside_strings(text: str, fn) -> str:
    parts = _STRING.split(text)
    return "".join(p if i % 2 else fn(p) for i, p in enumerate(parts))


def to_python(text: str, language: str | None) -> str:
    """The condition as a Python expression (JS / TS operators rewritten); other languages are returned as they are."""
    text = " ".join(text.split())
    if language not in JS_LANGS:
        return text

    def swap(seg: str) -> str:
        for rx, f in _JS_SWAPS:
            seg = rx.sub(f, seg)
        return seg
    return _outside_strings(text, swap)


def const_of(text: str, language: str | None, classes: dict[str, tuple[frozenset[str], bool]] | None = None) -> Any:
    """The literal ``text`` stands for, a ``TypeVal`` for ``Foo(...)`` / ``new Foo(...)`` of a known class (``classes``: name -> (ancestors, complete)),
    else UNDEF."""
    t = text.strip()
    m = re.match(r"^(?:new\s+)?([A-Za-z_]\w*)\s*\(", t)
    if m and classes and m.group(1) in classes and t.endswith(")"):
        anc, complete = classes[m.group(1)]
        return TypeVal(m.group(1), frozenset(anc), complete)
    if language in JS_LANGS:
        if re.fullmatch(r"`[^`$\\]*`", t):
            t = '"' + t[1:-1] + '"'
        t = _outside_strings(t, lambda s: re.sub(r"\bnull\b|\bundefined\b", "None", re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", s))))
    try:
        v = ast.literal_eval(t)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return UNDEF
    return v if isinstance(v, (str, int, float, bool, type(None), bytes)) or _flat(v) else UNDEF


def _flat(v) -> bool:
    return isinstance(v, (tuple, list, set, frozenset)) and all(isinstance(x, (str, int, float, bool, type(None))) for x in v)


_BUILTIN_TYPES = {"str": str, "int": int, "float": float, "bool": bool, "list": list, "tuple": tuple, "dict": dict, "set": set, "bytes": bytes}


def _truth(v: Any) -> bool | None:
    return None if v is UNDEF else bool(v)


def _and(vals: list[bool | None]) -> bool | None:
    if any(v is False for v in vals):
        return False
    return True if all(v is True for v in vals) else None


def _or(vals: list[bool | None]) -> bool | None:
    if any(v is True for v in vals):
        return True
    return False if all(v is False for v in vals) else None


def _dotted(n: ast.AST) -> str | None:
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        base = _dotted(n.value)
        return None if base is None else f"{base}.{n.attr}"
    return None


class _Eval:
    def __init__(self, env: dict[str, Any]):
        self.env = env

    def val(self, n: ast.AST) -> Any:
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return self.env.get(n.id, UNDEF)
        if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
            return tuple(self.val(e) for e in n.elts)
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not):
                t = _truth(self.val(n.operand))
                return UNDEF if t is None else (not t)
            v = self.val(n.operand)
            if isinstance(n.op, ast.USub) and isinstance(v, (int, float)) and not isinstance(v, bool):
                return -v
            return UNDEF
        if isinstance(n, ast.BoolOp):
            vals = [_truth(self.val(v)) for v in n.values]
            r = _and(vals) if isinstance(n.op, ast.And) else _or(vals)
            return UNDEF if r is None else r
        if isinstance(n, ast.Compare):
            parts, left = [], n.left
            for op, right in zip(n.ops, n.comparators):
                parts.append(self.cmp(op, left, right))
                left = right
            r = _and(parts)
            return UNDEF if r is None else r
        if isinstance(n, ast.Call):
            return self.call(n)
        return UNDEF

    def cmp(self, op: ast.cmpop, ln: ast.AST, rn: ast.AST) -> bool | None:
        a, b = self.val(ln), self.val(rn)
        if isinstance(op, (ast.In, ast.NotIn)):
            if a is UNDEF or b is UNDEF or not isinstance(b, (tuple, str)):
                return None
            if isinstance(b, str):
                return None if not isinstance(a, str) else (a in b) == isinstance(op, ast.In)
            if any(x == a for x in b if x is not UNDEF):
                return isinstance(op, ast.In)
            return None if any(x is UNDEF for x in b) else isinstance(op, ast.NotIn)
        if a is UNDEF or b is UNDEF:
            return None
        if isinstance(op, (ast.Eq, ast.Is)):
            return a == b
        if isinstance(op, (ast.NotEq, ast.IsNot)):
            return a != b
        both_num = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b))
        if both_num or (isinstance(a, str) and isinstance(b, str)):
            return {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b}.get(type(op))
        return None

    def call(self, n: ast.Call) -> Any:
        fn = _dotted(n.func)
        if fn == "__typeof__" and len(n.args) == 1:
            v = self.val(n.args[0])
            if isinstance(v, TypeVal):
                return "object"
            if v is UNDEF or v is None:
                return UNDEF
            return "boolean" if isinstance(v, bool) else "number" if isinstance(v, (int, float)) else "string" if isinstance(v, str) else UNDEF
        if fn == "isinstance" and len(n.args) == 2:
            v = self.val(n.args[0])
            names = [_dotted(e) for e in (n.args[1].elts if isinstance(n.args[1], ast.Tuple) else [n.args[1]])]
            if v is UNDEF or None in names:
                return UNDEF
            last = [x.rsplit(".", 1)[-1] for x in names]
            if isinstance(v, TypeVal):
                if v.name in last or v.ancestors & set(last):
                    return True
                return False if v.complete and not any(x in _BUILTIN_TYPES for x in last) else UNDEF
            builtins = tuple(_BUILTIN_TYPES[x] for x in last if x in _BUILTIN_TYPES)
            return isinstance(v, builtins) if builtins else False
        return UNDEF


def evaluate(expr: str | None, env: dict[str, Any], language: str | None = "python") -> bool | None:
    """True / False / None for the condition ``expr`` with the known values in ``env``."""
    if expr is None:
        return None
    try:
        tree = ast.parse("(" + to_python(expr, language) + ")", mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    return _truth(_Eval(env).val(tree.body))
