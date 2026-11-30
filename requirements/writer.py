"""The model calls of the requirements phase.

  rows and columns   one STRONG call each: row requirements (one event-driven statement per row) and column responsibilities (1-3 ubiquitous
                     statements per column); one retry with the problems, then an auto-generated statement from the HLD text.
  cells              one CHEAP call per cell (prompts/ears_writer.md), cells ranked by their changed blocks, the call budget (``max_cells``,
                     ``Budget``) spent in rank order. A cell whose answer fails a check is retried once on the cheap tier with the problems listed, then once
                     on the STRONG tier; still failing, or never reached, it gets a stub: one generated statement that lists its blocks.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from harness.llm import LLMError, parse_reply
from harness.tools import obj
from harness.util import est_tokens

from .config import RequirementsConfig
from .ears import Problem, check_cell, parse_answer, top_problem
from .model import CellDoc, Item
from .prompts import ears_top_prompt, ears_writer_prompt

ROW_SCHEMA = {"type": "array", "items": obj({"row": {"type": "string"}, "text": {"type": "string"}}, ["row", "text"])}
COLUMN_SCHEMA = {"type": "array", "items": obj({"column": {"type": "string"}, "statements": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}},
                                                ["column", "statements"])}


# ---- rows and columns ----------------------------------------------------------------------------------------------------------------
@dataclass
class TopOut:
    texts: dict[str, list[str]] = field(default_factory=dict)       # key -> statements
    source: dict[str, str] = field(default_factory=dict)            # key -> model | auto
    problems: dict[str, list[str]] = field(default_factory=dict)
    calls: int = 0


def _text(text: str) -> str:
    return " ".join((text or "").split())


def auto_row(name: str, overview: str) -> str:
    """The row statement written by code when the model never produced a valid one: it quotes the HLD overview."""
    o = _text(overview)
    return f"When the {name} flow is triggered, the system shall " + (f"carry it out as described: {o}" if o else f"complete the {name} flow.")


def auto_column(name: str, responsibility: str) -> str:
    r = _text(responsibility)
    return f"The {name} shall " + (f"fulfil its responsibility as described: {r}" if r else "implement its part of the changed flows.")


def _row_prompt(rows: list[dict]) -> str:
    out = ["Part to write: ROW REQUIREMENTS. One entry per row below, in this shape:",
           '[{"row": "<row id as given>", "text": "When <row trigger>, the system shall <row outcome>."}]', ""]
    for r in rows:
        out.append(f"Row {r['id']}: {r['name']}  (type {r['type']})")
        if r["description"]:
            out.append(f"  description: {r['description']}")
        for t in r["triggers"]:
            out.append(f"  trigger: {t}")
        out.append(f"  overview: {r['overview'] or '(none)'}")
    return "\n".join(out)


def _column_prompt(cols: list[dict]) -> str:
    out = ["Part to write: COLUMN RESPONSIBILITIES. One entry per column below, 1-3 statements each, in this shape:",
           '[{"column": "<column id as given>", "statements": ["The <component> shall <responsibility>."]}]', ""]
    for c in cols:
        out.append(f"Column {c['id']}: {c['name']}  (kind {c['kind']})")
        if c["description"]:
            out.append(f"  description: {c['description']}")
        out.append(f"  responsibility: {c['responsibility'] or '(none)'}")
    return "\n".join(out)


async def _top_call(llm, system: str, user: str, kind: str, keys: list[str], budget, cfg: RequirementsConfig, out: TopOut) -> dict[str, list[str]]:
    """The statements per key from the strong tier; one retry with the problems. Keys that never got a valid answer are missing from the result."""
    schema, field_ = (ROW_SCHEMA, "row") if kind == "row" else (COLUMN_SCHEMA, "column")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    best: dict[str, list[str]] = {}
    for _ in range(2 if cfg.retry else 1):
        if budget is not None and budget.exhausted():
            break
        try:
            resp = await llm.chat(messages, tier="strong", schema=None, budget=budget, agent="ears_writer", purpose="top")
        except LLMError as e:
            for k in keys:
                out.problems.setdefault(k, []).append(f"the call failed ({str(e)[:100]})")
            break
        out.calls += 1
        data, err = parse_reply(resp.content, schema)
        problems: list[str] = []
        got: dict[str, list[str]] = {}
        if err:
            problems.append(f"the answer is not valid ({err})")
        else:
            for e in data:
                k = e[field_]
                texts = e["statements"] if kind == "column" else [e["text"]]
                bad = next((w for w in map(lambda t: top_problem(kind, t), texts) if w), None)
                if k not in keys:
                    problems.append(f"{k!r} is not one of the ids given")
                elif k in got:
                    problems.append(f"{k} is answered twice")
                elif k in best:
                    pass
                elif bad:
                    problems.append(f"{k}: {bad}")
                else:
                    got[k] = texts
            problems += [f"{k} is missing" for k in keys if k not in got and k not in best]
        for k, v in got.items():
            best.setdefault(k, v)
        if not problems:
            break
        for k in keys:
            if k not in best:
                out.problems[k] = problems
        messages = messages + [{"role": "assistant", "content": resp.content or ""},
                               {"role": "user", "content": "Problems with your answer:\n" + "\n".join("- " + p for p in problems) + "\nAnswer again, complete."}]
    return best


async def write_top(llm, rows: list[dict], cols: list[dict], cfg: RequirementsConfig, budget=None, prompt_dir=None) -> TopOut:
    """``rows``: id, name, type, description, triggers, overview; ``cols``: id, name, kind, description, responsibility. Keys of the result: row ids, column ids."""
    out = TopOut()
    system = ears_top_prompt(prompt_dir)
    if rows:
        got = await _top_call(llm, system, _row_prompt(rows), "row", [r["id"] for r in rows], budget, cfg, out)
        for r in rows:
            if r["id"] in got:
                out.texts[r["id"]], out.source[r["id"]] = got[r["id"]][:1], "model"
            else:
                out.texts[r["id"]], out.source[r["id"]] = [auto_row(r["name"], r["overview"])], "auto"
    if cols:
        got = await _top_call(llm, system, _column_prompt(cols), "column", [c["id"] for c in cols], budget, cfg, out)
        for c in cols:
            if c["id"] in got:
                out.texts[c["id"]], out.source[c["id"]] = got[c["id"]][:cfg.column_statements[1]], "model"
            else:
                out.texts[c["id"]], out.source[c["id"]] = [auto_column(c["name"], c["responsibility"])], "auto"
    return out


# ---- cells ---------------------------------------------------------------------------------------------------------------------------
def rank_cells(docs: dict[str, CellDoc]) -> list[CellDoc]:
    """Most changed blocks first; ties: more items, then doc order."""
    order = {cid: n for n, cid in enumerate(docs)}
    return sorted(docs.values(), key=lambda d: (-d.changed_count, -len(d.items), order[d.cell.id]))


def _numbered(code: str, start: int, limit: int) -> str:
    lines = code.splitlines()
    out = [f"{start + n:>5}| {ln}" for n, ln in enumerate(lines[:limit])]
    if len(lines) > limit:
        out.append(f"      | ... ({len(lines) - limit} more lines, up to line {start + len(lines) - 1})")
    return "\n".join(out)


def render_item(i: Item, limit: int) -> str:
    tag = {"slice": "slice", "block": "block", "reference": "reference (code lives in another cell)"}[i.kind]
    head = f"### {tag} {i.id}  {i.name}  {i.file}:{i.start}-{i.end}  " + ("CHANGED" if i.changed else "unchanged")
    out = [head]
    if i.signature:
        out.append(f"signature: {i.signature}")
    for n in i.notes:
        out.append(f"note: {n}")
    if i.kind != "reference":
        out.append(_numbered(i.code, i.start, limit))
    for c in i.context:
        out.append(f"(grey context, not citable: lines {c['start']}-{c['end']} define {', '.join(c['names'])}) " + c["text"].replace("\n", " ⏎ "))
    return "\n".join(out)


def cell_prompt(doc: CellDoc, row_text: str, column_text: str, cfg: RequirementsConfig, previous: list[dict] | None = None, issues: list[str] | None = None) -> str:
    c = doc.cell
    limit = cfg.max_item_lines
    while True:
        out = [f"Row requirement {c.row}: {row_text}", f"Column responsibility {c.column}: {column_text}",
               f"Cell: {c.row_name} × {c.column_name}", ""]
        req = [i.id for i in doc.required]
        out.append("Changed items you must cite at least once: " + (", ".join(req) if req else "(none)"))
        out.append("")
        out += [render_item(i, limit) for i in doc.items]
        if doc.links:
            out += ["", "Revealed in earlier cells (not part of this cell): " + "; ".join(doc.links)]
        if issues:
            out += ["", "Your earlier requirements for this cell had problems; write them again so that these are fixed:"]
            out += [f"- {t}" for t in issues]
            if previous:
                out += ["Earlier statements:"] + [f"- {s['template']}: {s['text']} (cites {', '.join(c['id'] for c in s['cites'])})" for s in previous]
        out += ["", f"Write {cfg.min_statements}-{cfg.max_statements} statements. Return only the JSON array."]
        text = "\n".join(out)
        if est_tokens(text) <= cfg.cell_tokens or limit <= 10:
            return text
        limit = max(10, limit // 2)


@dataclass
class CellOut:
    cell: str
    statements: list[dict]
    source: str                                         # model | retry | strong | stub
    calls: int = 0
    tiers: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)   # what the last failed attempt got wrong (also kept for a stub)
    stub_reason: str | None = None


def stub_statements(doc: CellDoc) -> list[dict]:
    """One generated statement listing the cell's blocks; cites every item that owns code in the cell."""
    c = doc.cell
    mine = [i for i in doc.items if i.kind != "reference"]
    names = ", ".join(dict.fromkeys(i.name for i in mine)) or "no changed code"
    cites = [{"id": i.id, "lines": f"{i.start}-{i.end}"} for i in mine]
    return [{"id": "", "template": "ubiquitous", "text": f"The {c.column_name} component shall implement its part of the {c.row_name} flow in {names}.", "cites": cites}]


def _feedback(problems: list[Problem]) -> str:
    return "Problems with your answer:\n" + "\n".join("- " + p.message for p in problems) + "\nAnswer again with the complete corrected JSON array."


async def write_cell(llm, doc: CellDoc, texts: tuple[str, str], owner_of: dict[str, str], cfg: RequirementsConfig, budget=None,
                     prompt_dir=None, issues: list[str] | None = None, previous: list[dict] | None = None) -> CellOut:
    """``issues`` / ``previous``: a rewrite (the correction loop): the problems found with the earlier statements, which are shown to the writer."""
    out = CellOut(doc.cell.id, [], "stub")
    if not [i for i in doc.items if i.kind != "reference"]:
        out.stub_reason = "the cell shows no code"
        out.statements = []
        out.source = "empty"
        return out
    system = ears_writer_prompt(prompt_dir)
    user = cell_prompt(doc, texts[0], texts[1], cfg, previous, issues)
    stages = ["cheap", "cheap", "strong"] if cfg.retry else ["cheap"]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last: list[Problem] = []
    for n, tier in enumerate(stages):
        if budget is not None and budget.exhausted():
            out.stub_reason = f"budget exhausted ({budget.exhausted()})"
            break
        if n == 2:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user + "\n\n" + _feedback(last)}]
        try:
            resp = await llm.chat(messages, tier=tier, schema=None, budget=budget, agent="ears_writer", purpose="cell")
        except LLMError as e:
            last = [Problem("call", f"the call failed ({str(e)[:100]})")]
            out.stub_reason = last[0].message
            continue
        out.calls += 1
        out.tiers.append(tier)
        data, err = parse_answer(resp.content)
        last = [Problem("schema", f"the answer is not a valid JSON array of {{id, template, text, cites}} ({err})")] if err else check_cell(data, doc, owner_of, cfg)
        if not last:
            out.statements = data
            out.source = ["model", "retry", "strong"][n]
            out.problems = []
            out.stub_reason = None
            return out
        out.problems = [p.message for p in last]
        out.stub_reason = f"checks failed after {n + 1} attempt(s)" + (" (cheap, cheap, strong)" if n == 2 else "")
        if n == 0 and cfg.retry:
            messages = messages + [{"role": "assistant", "content": resp.content or ""}, {"role": "user", "content": _feedback(last)}]
    out.statements = stub_statements(doc)
    out.source = "stub"
    return out


async def write_cells(llm, docs: dict[str, CellDoc], tops: dict[str, tuple[str, str]], cfg: RequirementsConfig, budget=None, prompt_dir=None) -> tuple[dict[str, CellOut], list[str]]:
    """Every cell's statements, and the cells in rank order. ``tops``: cell id -> (row requirement text, column responsibility text)."""
    owner_of = {i.id: cid for cid, d in docs.items() for i in d.items if i.kind != "reference"}
    ranked = rank_cells(docs)
    results: dict[str, CellOut] = {}
    callable_ = [d for d in ranked if any(i.kind != "reference" for i in d.items)]
    allowed = callable_ if cfg.max_cells is None else callable_[:cfg.max_cells]
    allowed_ids = {d.cell.id for d in allowed}
    for d in ranked:
        if d.cell.id not in allowed_ids and any(i.kind != "reference" for i in d.items):
            results[d.cell.id] = CellOut(d.cell.id, stub_statements(d), "stub", stub_reason="beyond the cell budget (max_cells)")
        elif d.cell.id not in allowed_ids:
            results[d.cell.id] = CellOut(d.cell.id, [], "empty", stub_reason="the cell shows no code")
    for w in range(0, len(allowed), max(1, cfg.parallel)):
        wave = allowed[w:w + max(1, cfg.parallel)]
        outs = await asyncio.gather(*(write_cell(llm, d, tops.get(d.cell.id, ("", "")), owner_of, cfg, budget, prompt_dir) for d in wave))
        for o in outs:
            results[o.cell] = o
    return results, [d.cell.id for d in ranked]

