"""A YAML subset reader (stdlib only; PyYAML is not a dependency).

Supports what config/models.yaml and the component model use: nested mappings by indentation, block lists (``- item``,
including lists of mappings: ``- id: a`` followed by more keys indented under it), scalars (quoted or plain strings, ints,
floats, true/false, null/~, and the empty flow forms ``[]`` / ``{}``), and ``#`` comments. Double-quoted strings take JSON
escapes; single-quoted ones ``''``. Anything else (anchors, other flow style, multi-line strings) raises ``ValueError``
instead of being half-read. ``dump_yaml`` writes the same subset (strings always double-quoted), so ``parse_yaml(dump_yaml(x)) == x``
for dicts / lists / str / int / float / bool / None with string keys.
"""
from __future__ import annotations

import json
import re

_INT = re.compile(r"[-+]?\d+$")
_FLOAT = re.compile(r"[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?$")


def _strip_comment(line: str) -> str:
    quote = None
    for i, ch in enumerate(line):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
    return line


def _scalar(text: str):
    t = text.strip()
    if t in ("", "null", "~", "Null", "NULL"):
        return None
    if t in ("true", "True"):
        return True
    if t in ("false", "False"):
        return False
    if t == "[]":
        return []
    if t == "{}":
        return {}
    if len(t) >= 2 and t[0] == t[-1] == '"':
        try:
            return json.loads(t)
        except ValueError:
            return t[1:-1]
    if len(t) >= 2 and t[0] == t[-1] == "'":
        return t[1:-1].replace("''", "'")
    if t[0] in "[{&*|>!\"'":
        raise ValueError(f"unsupported YAML value {t!r}")
    if _INT.match(t):
        return int(t)
    if _FLOAT.match(t):
        return float(t)
    return t


def parse_yaml(text: str):
    lines = []
    for raw in text.splitlines():
        s = _strip_comment(raw).rstrip()
        if s.strip():
            if "\t" in s[: len(s) - len(s.lstrip())]:
                raise ValueError("tabs are not allowed for indentation")
            lines.append((len(s) - len(s.lstrip(" ")), s.strip()))
    if not lines:
        return {}
    value, i = _block(lines, 0, lines[0][0])
    if i != len(lines):
        raise ValueError(f"unexpected indentation at {lines[i][1]!r}")
    return value


def _is_entry(text: str) -> bool:
    """``key: value`` / ``key:`` outside quotes (a plain scalar may not contain ': ')."""
    if not text or text[0] in "\"'":
        if not text or text[0] not in "\"'":
            return False
        q = text.find(text[0], 1)                                 # a quoted key
        return q > 0 and text[q + 1:].startswith(":") and (len(text) == q + 2 or text[q + 2] == " ")
    return text.endswith(":") or ": " in text


def _block(lines, i, indent):
    if lines[i][1].startswith("- ") or lines[i][1] == "-":
        out = []
        while i < len(lines) and lines[i][0] == indent and (lines[i][1].startswith("- ") or lines[i][1] == "-"):
            item = lines[i][1][1:].strip()
            if _is_entry(item):                                   # "- key: v": the item is a mapping indented under the dash
                lines[i] = (indent + 2, item)
                value, i = _block(lines, i, indent + 2)
                out.append(value)
            else:
                out.append(_scalar(item))
                i += 1
        return out, i
    out = {}
    while i < len(lines) and lines[i][0] == indent:
        key, sep, rest = lines[i][1].partition(":")
        if not sep or (rest and not rest.startswith(" ")):
            raise ValueError(f"expected 'key: value', got {lines[i][1]!r}")
        key = _scalar(key)
        i += 1
        if rest.strip():
            out[key] = _scalar(rest)
        elif i < len(lines) and lines[i][0] > indent:
            out[key], i = _block(lines, i, lines[i][0])
        else:
            out[key] = None
    if i < len(lines) and lines[i][0] > indent:
        raise ValueError(f"unexpected indentation at {lines[i][1]!r}")
    return out, i


_PLAIN_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*$")


def _dump_scalar(v) -> str:
    if v is None:
        return "null"
    if v is True or v is False:
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    raise ValueError(f"cannot dump {type(v).__name__}")


def dump_yaml(value, indent: int = 0) -> str:
    """The subset ``parse_yaml`` reads (two-space indentation, strings always double-quoted)."""
    pad = " " * indent
    if isinstance(value, dict) and value:
        out = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("only string keys can be dumped")
            key = k if _PLAIN_KEY.match(k) and k not in ("null", "true", "false", "~") else json.dumps(k, ensure_ascii=False)
            if isinstance(v, (dict, list)) and v:
                out.append(f"{pad}{key}:\n{dump_yaml(v, indent + 2)}")
            else:
                out.append(f"{pad}{key}: {'[]' if v == [] and isinstance(v, list) else '{}' if v == {} and isinstance(v, dict) else _dump_scalar(v)}")
        return "\n".join(out)
    if isinstance(value, list) and value:
        out = []
        for v in value:
            if isinstance(v, dict) and v:
                body = dump_yaml(v, indent + 2).split("\n")
                body[0] = f"{pad}- " + body[0][indent + 2:]
                out.append("\n".join(body))
            elif isinstance(v, list) and v:
                raise ValueError("lists of lists cannot be dumped")
            else:
                out.append(f"{pad}- {'[]' if isinstance(v, list) else '{}' if isinstance(v, dict) else _dump_scalar(v)}")
        return "\n".join(out)
    return pad + ("[]" if isinstance(value, list) else "{}" if isinstance(value, dict) else _dump_scalar(value))
