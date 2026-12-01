"""EARS statements and the checks on what the writer returns for one cell.

Templates (the value of ``template`` in an answer):
  ubiquitous   The <x> shall <y>.                           starts with "The"
  event        When <trigger>, the <x> shall <y>.            starts with "When"
  state        While <state>, the <x> shall <y>.             starts with "While"
  unwanted     If <condition>, then the <x> shall <y>.       starts with "If", has ", then the"
  optional     Where <feature>, the <x> shall <y>.           starts with "Where"
Every statement also has to contain "shall".

Checks on a cell's statements (``check_cell``), each a ``Problem`` the writer is told about when it retries:
  schema / count     the answer's shape; 1..max statements
  no_cites           a statement cites nothing
  unknown_cite       a cite that is no block or slice of any cell
  foreign_cite       a cite that is an item of another cell and not shown in this one (a reference shown here may be cited, it is never required)
  bad_lines          a cited line range that is not N or N-M inside the cited item
  uncited_changed    a changed item that owns code in the cell and is cited by no statement
  template           the text does not start the way the declared template says
  unknown_name       an identifier-looking name in the text that appears in none of the cited code
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from harness.llm import parse_reply
from harness.tools import obj

from .config import RequirementsConfig
from .model import CellDoc, Item

TEMPLATES = ("ubiquitous", "event", "state", "unwanted", "optional")
STARTS = {"ubiquitous": "The ", "event": "When ", "state": "While ", "unwanted": "If ", "optional": "Where "}

STATEMENT_SCHEMA = {"type": "array", "items": obj({"id": {"type": "string"}, "template": {"type": "string", "enum": list(TEMPLATES)}, "text": {"type": "string"},
                                                    "cites": {"type": "array", "items": obj({"id": {"type": "string"}, "lines": {"type": "string"}}, ["id", "lines"])}},
                                                   ["id", "template", "text", "cites"])}


@dataclass
class Problem:
    kind: str
    message: str
    statement: int | None = None                       # index in the answer, when it is about one statement


def template_problem(template: str, text: str) -> str | None:
    t = text.strip()
    if template not in STARTS:
        return f"template {template!r} is not one of {', '.join(TEMPLATES)}"
    if not t.startswith(STARTS[template]):
        return f"a {template} statement starts with {STARTS[template].strip()!r}, this one starts with {t.split(' ', 1)[0]!r}"
    if " shall " not in t:
        return "the statement has no 'shall'"
    if template == "unwanted" and ", then the " not in t:
        return "an unwanted-behavior statement reads 'If <condition>, then the <x> shall <y>'"
    if template != "ubiquitous" and ", the " not in t.split(" shall ", 1)[0] and ", then the " not in t.split(" shall ", 1)[0]:
        return f"a {template} statement reads '{STARTS[template].strip()} <...>, the <x> shall <y>'"
    return None


_BACKTICK = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\(\))?")


def names_in(text: str) -> list[str]:
    """The identifier-looking names of a statement: anything in backticks, and words with an underscore, an inner capital (``getOrder``,
    ``OrderService``) or a call mark (``f()``). Plain words are not names."""
    out: list[str] = []
    for m in _BACKTICK.finditer(text):
        out += [w.group(0) for w in _WORD.finditer(m.group(1))]
    rest = _BACKTICK.sub(" ", text)
    for m in _WORD.finditer(rest):
        w = m.group(0)
        core = w[:-2] if w.endswith("()") else w
        if w.endswith("()") or "_" in core or re.search(r"[a-z0-9][A-Z]", core):
            out.append(w)
    seen: dict[str, None] = {}
    for w in out:
        for part in (w[:-2] if w.endswith("()") else w).split("."):
            if part:
                seen.setdefault(part)
    return list(seen)


def appears(name: str, code: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", code) is not None


def cited_code(items: list[Item]) -> str:
    """What a statement may name: the code of the cited items and, for every one, its name and signature."""
    return "\n".join(f"{i.name}\n{i.signature or ''}\n{i.code}" for i in items)


def parse_lines(spec: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"\s*L?(\d+)\s*(?:[-–]\s*L?(\d+))?\s*", str(spec))
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else a
    return (a, b) if a <= b else None


_TEMPLATE_ALIASES = {
    "when": "event", "event-driven": "event", "event_driven": "event",
    "while": "state", "state-driven": "state", "state_driven": "state",
    "if": "unwanted", "unwanted behavior": "unwanted", "unwanted_behavior": "unwanted",
    "where": "optional", "optional feature": "optional", "optional_feature": "optional",
    "the": "ubiquitous", "shall": "ubiquitous",
}


def parse_answer(text: str | None) -> tuple[list[dict] | None, str | None]:
    data, err = parse_reply(text, STATEMENT_SCHEMA)
    if err and text:
        raw, rerr = parse_reply(text, {"type": "array"})
        if not rerr and isinstance(raw, list) and all(isinstance(x, dict) for x in raw):
            changed = False
            for x in raw:
                t = x.get("template")
                if isinstance(t, str):
                    norm = _TEMPLATE_ALIASES.get(t.strip().lower()) or t.strip().lower()
                    if norm != t and norm in TEMPLATES:
                        x["template"] = norm
                        changed = True
            if changed:
                import json as _json
                return parse_reply(_json.dumps(raw), STATEMENT_SCHEMA)
    return data, err


def check_cell(statements: list[dict], doc: CellDoc, owner_of: dict[str, str], cfg: RequirementsConfig) -> list[Problem]:
    """The problems with a cell's statements. ``owner_of``: item id -> the cell that shows it, for every cell (to tell another cell's item from nonsense)."""
    problems: list[Problem] = []
    if not (cfg.min_statements <= len(statements) <= cfg.max_statements):
        problems.append(Problem("count", f"write {cfg.min_statements}-{cfg.max_statements} statements, not {len(statements)}"))
    here = {i.id: i for i in doc.items}
    cited: set[str] = set()
    for n, s in enumerate(statements):
        label = f"statement {n + 1}"
        if not s["cites"]:
            problems.append(Problem("no_cites", f"{label} cites no block or slice", n))
        used: list[Item] = []
        for c in s["cites"]:
            item = here.get(c["id"])
            if item is None:
                other = owner_of.get(c["id"])
                if other is not None and other != doc.cell.id:
                    problems.append(Problem("foreign_cite", f"{label} cites {c['id']}, which belongs to cell {other}, not to this cell", n))
                else:
                    problems.append(Problem("unknown_cite", f"{label} cites {c['id']}, which is no block or slice you were given", n))
                continue
            cited.add(item.id)
            used.append(item)
            lines = parse_lines(c["lines"])
            if lines is None or lines[0] < item.start or lines[1] > item.end:
                problems.append(Problem("bad_lines", f"{label}: lines {c['lines']!r} for {item.id} must be N or N-M inside {item.start}-{item.end}", n))
        why = template_problem(s["template"], s["text"])
        if why:
            problems.append(Problem("template", f"{label}: {why}", n))
        if used:
            code = cited_code(used)
            for name in names_in(s["text"]):
                if not appears(name, code):
                    problems.append(Problem("unknown_name", f"{label} uses the name {name!r}, which appears in none of the code it cites", n))
    for item in doc.required:
        if item.id not in cited:
            problems.append(Problem("uncited_changed", f"the changed {item.kind} {item.id} (lines {item.start}-{item.end}) is cited by no statement"))
    return problems


def check_parents(requirement: dict, row_ids: set[str], column_ids: set[str]) -> list[str]:
    """The parent links of a cell requirement that point at nothing."""
    p = requirement.get("parents") or {}
    out = []
    if p.get("row") not in row_ids:
        out.append(f"{requirement['id']}: parent row requirement {p.get('row')!r} does not exist")
    if p.get("column") not in column_ids:
        out.append(f"{requirement['id']}: parent column responsibility {p.get('column')!r} does not exist")
    return out


def top_problem(kind: str, text: str) -> str | None:
    """Row statements are event-driven 'When <trigger>, the system shall <outcome>'; column statements are ubiquitous 'The <x> shall <y>'."""
    t = text.strip()
    if kind == "row":
        if not t.startswith("When ") or ", the system shall " not in t:
            return "a row requirement reads 'When <trigger>, the system shall <outcome>'"
    elif not t.startswith("The ") or " shall " not in t:
        return "a column responsibility reads 'The <component> shall <responsibility>'"
    return None
