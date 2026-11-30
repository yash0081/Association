"""Level 2: the cheap tier labels the UNKNOWN sections that levels 0 and 1 could not decide (prompts/section_labeler.md).

Blocks are ranked by value and processed in that order until the budget is gone; what is not reached keeps the default (every row of the
enclosing section). Value = (lines of the block's UNKNOWN sections, a changed line counting double) x (the cells the block would also be
shown in after its home cell), the lines a later cell would be shown for nothing if the sections stay shared.

The model gets an outline (every section: line range, condition, callees, its label if it has one; each candidate row with its description
and how it calls the block) and may call view(lines), view_caller(row) and view_callee(name), at most ``SectionsConfig.tool_calls`` times.
Its answer is a JSON array of {range, rows | "all", reason}. Code checks every returned range is one of the UNKNOWN ranges of the outline and
every row a candidate; anything else, and "all", leaves the section shared. There is no retry: an unusable answer is the default.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from harness.llm import LLMError, parse_reply
from harness.tools import obj

from .config import SectionsConfig
from .label import BlockFacts, _callee_name
from .model import CALL_KINDS, Sec, SectionsInput
from .prompts import section_labeler_prompt

ANSWER_SCHEMA = {"type": "array", "items": obj({"range": {"type": "string"},
                                                "rows": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string", "enum": ["all"]}]},
                                                "reason": {"type": "string"}}, ["range", "rows", "reason"])}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": obj(properties, required)}}


TOOLS = [
    _tool("view", "Read a line range of the block, e.g. '40-58'.", {"lines": {"type": "string"}}, ["lines"]),
    _tool("view_caller", "See how the given row's callers call this block (the call sites with their surroundings).", {"row": {"type": "string"}}, ["row"]),
    _tool("view_callee", "Read the start of a function this block calls, by the name shown in the outline.", {"name": {"type": "string"}}, ["name"]),
]


@dataclass
class Outcome:
    updates: dict[tuple[int, int], Sec] = field(default_factory=dict)
    calls: int = 0
    tool_calls: int = 0
    rejected: list[str] = field(default_factory=list)
    note: str | None = None


# ---- ranking -------------------------------------------------------------------------------------------------------------------------
def value_of(f: BlockFacts, secs: list[Sec]) -> int:
    ctx = f.ctx
    later = max(0, len(ctx.cells) - 1)
    total = 0
    for s in secs:
        if s.rows is None:
            for ln in range(s.start, s.end + 1):
                total += 2 if (ctx.changed_lines is None and ctx.status == "changed") or (ctx.changed_lines is not None and ln in ctx.changed_lines) else 1
    return total * later


# ---- the outline -----------------------------------------------------------------------------------------------------------------------
def _numbered(text: str | None, lo: int, hi: int) -> str:
    lines = (text or "").splitlines()
    return "\n".join(f"{n:>5}| {lines[n - 1]}" for n in range(max(1, lo), min(hi, len(lines)) + 1))


def _line_text(inp: SectionsInput, file: str, line: int, limit: int) -> str:
    lines = (inp.text(file) or "").splitlines()
    return lines[line - 1].strip()[:limit] if 1 <= line <= len(lines) else ""


def callers_of_row(f: BlockFacts, inp: SectionsInput, row: str) -> list:
    have = inp.row_blocks.get(row, ())
    return sorted((c for c in f.ctx.callers if c.block in have and c.block != f.ctx.id), key=lambda c: (c.block, c.file, c.line))


def _section_calls(f: BlockFacts, inp: SectionsInput, s: Sec, limit: int = 6) -> list[str]:
    names: list[str] = []
    for ln in range(s.start, s.end + 1):
        for r in f.refs.get(ln, ()):
            if r.kind in CALL_KINDS:
                names.append(_callee_name(inp, r))
    return list(dict.fromkeys(names))[:limit]


def outline(f: BlockFacts, inp: SectionsInput, secs: list[Sec], cfg: SectionsConfig) -> str:
    ctx = f.ctx
    out = [f"Block: {ctx.id}  (lines {ctx.start}-{ctx.end}, column {ctx.column})", "", "Candidate rows:"]
    for r in ctx.rows:
        name, desc = inp.row_info.get(r, (r, ""))
        out.append(f"- {r}: {name}" + (f" - {desc}" if desc else ""))
        sites = callers_of_row(f, inp, r)
        if not sites:
            out.append("    called from: (no known call site in this row)")
        for c in sites[:3]:
            m = inp.meta.get(c.block)
            out.append(f"    called from {(m.name_path if m else None) or c.block} at {c.file}:{c.line}: {_line_text(inp, c.file, c.line, cfg.snippet_chars)}")
    out += ["", "Sections (line ranges):"]
    for s in secs:
        state = "UNKNOWN" if s.rows is None else ("rows: " + ", ".join(sorted(s.rows)) + f" [{s.method}]")
        calls = _section_calls(f, inp, s)
        out.append(f"- {s.start}-{s.end}  {state}" + (f"  {s.cond}" if s.cond else "") + (f"  calls: {', '.join(calls)}" if calls else ""))
    unknown = [f"{s.start}-{s.end}" for s in secs if s.rows is None]
    out += ["", "Decide the UNKNOWN sections: " + ", ".join(unknown) + ". Answer with one entry per section you can decide."]
    return "\n".join(out)


# ---- tools ---------------------------------------------------------------------------------------------------------------------------
def run_tool(f: BlockFacts, inp: SectionsInput, cfg: SectionsConfig, name: str, args: dict) -> str:
    ctx = f.ctx
    text = inp.text(ctx.file)
    if name == "view":
        m = re.fullmatch(r"\s*L?(\d+)\s*[-:]\s*L?(\d+)\s*", str(args.get("lines", "")))
        if not m:
            return "error: lines must look like '40-58'"
        lo, hi = max(int(m.group(1)), ctx.start), min(int(m.group(2)), ctx.end)
        if lo > hi:
            return f"error: the block spans lines {ctx.start}-{ctx.end}"
        hi = min(hi, lo + cfg.view_lines - 1)
        return _numbered(text, lo, hi)
    if name == "view_caller":
        row = str(args.get("row", ""))
        if row not in ctx.rows:
            return f"error: unknown row {row!r}; the rows are {', '.join(ctx.rows)}"
        sites = callers_of_row(f, inp, row)
        if not sites:
            return "no known call site of this block inside this row's trace"
        parts = []
        for c in sites[:3]:
            m = inp.meta.get(c.block)
            parts.append(f"{(m.name_path if m else None) or c.block}  {c.file}:{c.line}\n" + _numbered(inp.text(c.file), c.line - 3, c.line + 3))
        return "\n\n".join(parts)
    if name == "view_callee":
        want = str(args.get("name", "")).strip()
        seen = {}
        for rs in f.refs.values():
            for r in rs:
                if r.kind in CALL_KINDS:
                    seen.setdefault(_callee_name(inp, r), r)
        ref = seen.get(want) or next((r for n, r in seen.items() if n.endswith("." + want) or n.rsplit(".", 1)[-1] == want), None)
        if ref is None:
            return f"error: no callee {want!r}; the callees are {', '.join(sorted(seen)) or '(none)'}"
        m = inp.meta.get(ref.target) if ref.target else None
        if m is None:
            return f"{want} is not in the repository" + (f" ({ref.external})" if ref.external else "")
        return f"{m.file}:{m.start}-{m.end}\n" + _numbered(inp.text(m.file), m.start, min(m.end, m.start + cfg.view_lines - 1))
    return f"error: no tool named {name!r}"


# ---- answers -----------------------------------------------------------------------------------------------------------------------
def check_answer(content: str | None, f: BlockFacts, secs: list[Sec]) -> tuple[dict[tuple[int, int], Sec], list[str]]:
    data, err = parse_reply(content, ANSWER_SCHEMA)
    if err:
        return {}, [f"the answer is not a valid JSON array of {{range, rows, reason}} ({err})"]
    unknown = {(s.start, s.end): s for s in secs if s.rows is None}
    answers: dict[tuple[int, int], list[tuple[frozenset[str] | None, str]]] = {}
    rejected: list[str] = []
    for a in data:
        m = re.fullmatch(r"\s*L?(\d+)\s*[-:]\s*L?(\d+)\s*", a["range"])
        key = (int(m.group(1)), int(m.group(2))) if m else None
        if key not in unknown:
            rejected.append(f"range {a['range']!r} is not an UNKNOWN range of the outline")
            continue
        if a["rows"] == "all":
            answers.setdefault(key, []).append((None, a["reason"]))
            continue
        bad = [r for r in a["rows"] if r not in f.all_rows]
        rows = frozenset(a["rows"]) & (unknown[key].scope or f.all_rows)
        if bad or not rows:
            rejected.append(f"range {a['range']}: " + (f"rows {bad} are not candidates" if bad else "no row left inside the section's enclosing rows"))
            continue
        answers.setdefault(key, []).append((rows, a["reason"]))
    out: dict[tuple[int, int], Sec] = {}
    for key, got in answers.items():
        if len({g[0] for g in got}) > 1:
            rejected.append(f"range {key[0]}-{key[1]}: answered with different rows")
        elif got[0][0] is not None:
            s = unknown[key]
            out[key] = Sec(s.start, s.end, got[0][0], "llm", got[0][1].strip() or "decided by the model", s.cond, s.column, s.scope)
    return out, rejected


# ---- the call ------------------------------------------------------------------------------------------------------------------------
async def label_unknowns(llm, f: BlockFacts, secs: list[Sec], inp: SectionsInput, cfg: SectionsConfig, budget=None, prompt_dir=None) -> Outcome:
    out = Outcome()
    messages = [{"role": "system", "content": section_labeler_prompt(prompt_dir)}, {"role": "user", "content": outline(f, inp, secs, cfg)}]
    for _ in range(cfg.tool_calls + 3):
        if budget is not None and budget.exhausted():
            out.note = f"budget exhausted ({budget.exhausted()})"
            return out
        try:
            resp = await llm.chat(messages, tier="cheap", tools=TOOLS, budget=budget, agent="section_labeler", purpose="label")
        except LLMError as e:
            out.note = f"the call failed ({str(e)[:120]})"
            return out
        out.calls += 1
        if not resp.tool_calls:
            out.updates, out.rejected = check_answer(resp.content, f, secs)
            return out
        messages.append(resp.assistant_message())
        for c in resp.tool_calls:
            if c.error:
                body = f"error: {c.error}"
            elif out.tool_calls >= cfg.tool_calls:
                body = "error: the tool budget for this block is used up; answer now with what you know"
            else:
                out.tool_calls += 1
                body = run_tool(f, inp, cfg, c.name, c.arguments or {})
            messages.append({"role": "tool", "tool_call_id": c.id, "content": body})
    out.note = "the model kept calling tools and never answered"
    return out
