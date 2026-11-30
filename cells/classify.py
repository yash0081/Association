"""The cheap-tier classifier for blocks the loops cannot place (unreached, or an ambiguous column).

Candidates of a block = the home cells of the blocks it has known edges with, strongest neighbor first (only blocks already placed by
the rows and columns count; the classifier's own answers do not feed later blocks). A block with no placed neighbor has nothing to choose from
and is ``supporting`` without a call.

Rank = (2 if changed else 1) x the number of known edges touching the block. Batches are filled in rank order, each up to
``CellsConfig.batch_tokens``; before every call the budget is checked, and what the budget cannot reach is ``supporting``.

An answer is accepted only when its cell is one of the candidates shown for that block (or ``supporting`` / ``unsure``). Blocks whose
answer is not accepted (not JSON, a block missing or answered twice differently, a cell outside the list) are asked again once on the cheap tier,
then once on the strong tier; after that they are ``unsure``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from harness.llm import LLMError, parse_reply
from harness.tools import obj
from harness.util import est_tokens

from .config import CellsConfig
from .model import BlockInfo, Cell, CellsInput, Doc
from .prompts import cell_classifier_prompt

ANSWER_SCHEMA = {"type": "array", "items": obj({"block_id": {"type": "string"}, "cell": {"type": "string"}, "reason": {"type": "string"},
                                                  "also_cells": {"type": "array", "items": {"type": "string"}}},
                                                ["block_id", "cell", "reason"])}
SUPPORTING, UNSURE = "supporting", "unsure"


@dataclass
class Candidate:
    cell: Cell
    weight: float
    neighbors: list[tuple[float, str]]          # (edge weight, neighbor block) strongest first


@dataclass
class Item:
    block: BlockInfo
    flags: tuple[str, ...]
    rows: tuple[str, ...]
    column: str
    degree: int
    candidates: list[Candidate]

    @property
    def rank(self) -> float:
        return (2 if self.block.status == "changed" else 1) * self.degree


@dataclass
class Choice:
    block: str
    cell: str                                   # a cell id | supporting | unsure
    reason: str
    by: str                                     # model | no_neighbor | budget | invalid_answer | call_failed
    tier: str | None = None
    also_cells: tuple[str, ...] = ()


@dataclass
class ClassifyResult:
    choices: dict[str, Choice] = field(default_factory=dict)
    stats: dict = field(default_factory=lambda: {"blocks": 0, "batches": 0, "calls": 0, "retried": 0, "escalated": 0, "no_neighbor": 0,
                                                 "not_reached_by_budget": 0, "unsure": 0})


# ---- items ---------------------------------------------------------------------------------------------------------------------------
def build_items(inp: CellsInput, doc: Doc, todo: dict, home: dict[str, Cell]) -> tuple[list[Item], list[str]]:
    """(items with at least one candidate, ranked; blocks without a placed neighbor). ``todo``: block -> Natural, the ambiguous ones."""
    nb: dict[str, dict[str, float]] = {}
    degree: dict[str, int] = {}
    for u, v, w in inp.edges:
        nb.setdefault(u, {})[v] = nb.setdefault(u, {}).get(v, 0.0) + w
        nb.setdefault(v, {})[u] = nb.setdefault(v, {}).get(u, 0.0) + w
        degree[u] = degree.get(u, 0) + 1
        degree[v] = degree.get(v, 0) + 1
    items, bare = [], []
    for b, nat in todo.items():
        cands: dict[str, Candidate] = {}
        for n, w in nb.get(b, {}).items():
            c = home.get(n)
            if c is not None:
                cand = cands.setdefault(c.id, Candidate(c, 0.0, []))
                cand.weight += w
                cand.neighbors.append((w, n))
        if not cands:
            bare.append(b)
            continue
        for cand in cands.values():
            cand.neighbors.sort(key=lambda x: (-x[0], x[1]))
        ranked = sorted(cands.values(), key=lambda c: (-c.weight, c.cell.order))
        items.append(Item(inp.blocks[b], nat.flags, nat.rows, inp.block_map.get(b, "unmapped"), degree.get(b, 0), ranked))
    items.sort(key=lambda i: (-i.rank, i.block.id))
    return items, sorted(bare)


def render_item(it: Item, shown: int, neighbors_shown: int) -> str:
    b = it.block
    facts = [b.status]
    if b.exported:
        facts.append("exported")
    if b.decorators:
        facts.append("decorators: " + ", ".join(b.decorators))
    facts.append(f"known callers: {b.callers}")
    if b.is_test:
        facts.append("test file")
    facts.append("reached by rows: " + (", ".join(it.rows) if it.rows else "none"))
    facts.append("column: " + (it.column if "ambiguous_column" not in it.flags else f"ambiguous ({it.column})"))
    sig = (b.signature or b.name_path or "").replace("\n", " ")
    lines = [f"### {b.id}", f"file: {b.file or b.id.split('::', 1)[0]}   kind: {b.kind}", f"signature: {sig[:300]}", "facts: " + "; ".join(facts),
             "candidate cells (strongest neighbors first):"]
    for c in it.candidates[:shown]:
        via = ", ".join(f"{n} {w:g}" for w, n in c.neighbors[:neighbors_shown])
        lines.append(f"- {c.cell.id}  [{c.cell.row_name} / {c.cell.column_name}]  weight {c.weight:g}  via {via}")
    return "\n".join(lines)


def fit(it: Item, budget: int, neighbors_shown: int) -> tuple[str, list[str]]:
    """The block's text within ``budget`` tokens (the weakest candidates are dropped first, never the last one) and the cells shown."""
    shown = len(it.candidates)
    text = render_item(it, shown, neighbors_shown)
    while shown > 1 and est_tokens(text) > budget:
        shown -= 1
        text = render_item(it, shown, neighbors_shown)
    return text, [c.cell.id for c in it.candidates[:shown]]


# ---- answers -------------------------------------------------------------------------------------------------------------------------
def check_answers_full(text: str | None, asked: dict[str, list[str]]) -> tuple[dict[str, tuple[str, str, tuple[str, ...]]], dict[str, str]]:
    """(accepted block -> (cell, reason, also_cells), rejected block -> why). ``asked``: block -> the cells that were offered for it."""
    data, err = parse_reply(text, ANSWER_SCHEMA)
    if err:
        return {}, {b: f"the answer was not a valid JSON array of {{block_id, cell, reason}} ({err})" for b in asked}
    seen: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {}
    for a in data:
        raw_also = a.get("also_cells") or []
        also = tuple(dict.fromkeys(str(x).strip() for x in raw_also if str(x).strip()))
        seen.setdefault(a["block_id"], []).append((a["cell"].strip(), a["reason"].strip(), also))
    ok: dict[str, tuple[str, str, tuple[str, ...]]] = {}
    bad: dict[str, str] = {}
    for b, cells in asked.items():
        got = seen.get(b)
        if not got:
            bad[b] = "no answer for this block"
        elif len({c for c, _, _ in got}) > 1:
            bad[b] = "answered with different cells"
        elif got[0][0].lower() in (SUPPORTING, UNSURE):
            ok[b] = (got[0][0].lower(), got[0][1], ())
        elif got[0][0] not in cells:
            bad[b] = f"cell {got[0][0]!r} is not in the candidate list ({', '.join(cells)})"
        else:
            cell, reason, also = got[0]
            bad_also = [x for x in also if x not in cells]
            if bad_also:
                bad[b] = f"also_cells {bad_also!r} not in the candidate list ({', '.join(cells)})"
            else:
                # Keep only distinct extra cells in the same row as the chosen cell
                row_prefix = cell.split("/", 1)[0] if "/" in cell else ""
                extras = tuple(x for x in also if x != cell and (not row_prefix or x.split("/", 1)[0] == row_prefix))
                ok[b] = (cell, reason, extras)
    return ok, bad


def check_answers(text: str | None, asked: dict[str, list[str]]) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """(accepted block -> (cell, reason), rejected block -> why). ``asked``: block -> the cells that were offered for it."""
    ok, bad = check_answers_full(text, asked)
    return {b: (c, r) for b, (c, r, _) in ok.items()}, bad


def _messages(system: str, texts: list[str], note: dict[str, str] | None) -> list[dict]:
    head = (f"Place these {len(texts)} blocks. Answer with one object per block, copying block_id and the cell id exactly as written. "
            "A cell must be one of the block's candidate cells.")
    if note:
        head += "\n\nYour earlier answer was rejected for these blocks:\n" + "\n".join(f"- {b}: {why}" for b, why in note.items())
    return [{"role": "system", "content": system}, {"role": "user", "content": head + "\n\n" + "\n\n".join(texts)}]


# ---- the run -------------------------------------------------------------------------------------------------------------------------
async def classify(llm, items: list[Item], cfg: CellsConfig | None = None, budget=None, prompt_dir=None) -> ClassifyResult:
    cfg = cfg or CellsConfig()
    system = cell_classifier_prompt(prompt_dir)
    res = ClassifyResult()
    res.stats["blocks"] = len(items)
    stages = [("cheap", "initial")] + ([("cheap", "retry_invalid"), ("strong", "escalated")] if cfg.retry else [])
    i, down = 0, False
    while i < len(items):
        if down:                                                      # every attempt of the last batch failed to even get an answer
            for it in items[i:]:
                res.choices[it.block.id] = Choice(it.block.id, UNSURE, "the classifier could not be reached", "call_failed")
            break
        if budget is not None and budget.exhausted():
            for it in items[i:]:
                res.choices[it.block.id] = Choice(it.block.id, SUPPORTING, f"not classified: budget exhausted ({budget.exhausted()})", "budget")
            res.stats["not_reached_by_budget"] = len(items) - i
            break
        batch: list[tuple[Item, str, list[str]]] = []
        used = 0
        while i < len(items):
            text, shown = fit(items[i], cfg.batch_tokens, cfg.neighbors_shown)
            cost = est_tokens(text) + 1
            if batch and used + cost > cfg.batch_tokens:
                break
            batch.append((items[i], text, shown))
            used += cost
            i += 1
        res.stats["batches"] += 1
        pending = {it.block.id: (text, shown) for it, text, shown in batch}
        why: dict[str, str] = {}
        reached = False
        for tier, purpose in stages:
            if not pending:
                break
            if budget is not None and budget.exhausted():
                for b in pending:
                    res.choices[b] = Choice(b, SUPPORTING, f"not classified: budget exhausted ({budget.exhausted()})", "budget")
                res.stats["not_reached_by_budget"] += len(pending)
                pending = {}
                break
            res.stats["calls"] += 1
            if purpose == "retry_invalid":
                res.stats["retried"] += len(pending)
            elif purpose == "escalated":
                res.stats["escalated"] += len(pending)
            try:
                resp = await llm.chat(_messages(system, [t for t, _ in pending.values()], why or None), tier=tier, budget=budget,
                                      agent="cell_classifier", purpose=purpose)
            except LLMError as e:
                why = {b: f"the call failed ({str(e)[:120]})" for b in pending}
                continue
            reached = True
            ok, bad = check_answers_full(resp.content, {b: shown for b, (_, shown) in pending.items()})
            for b, (cell, reason, also) in ok.items():
                res.choices[b] = Choice(b, cell, reason, "model", tier, also)
            pending = {b: pending[b] for b in bad}
            why = bad
        for b in pending:
            res.choices[b] = Choice(b, UNSURE, "no valid answer: " + why.get(b, "unknown"), "invalid_answer" if reached else "call_failed")
        down = bool(pending) and not reached
    res.stats["unsure"] = sum(1 for c in res.choices.values() if c.cell == UNSURE)
    return res
