"""The critic: a STRONG-tier review of one cell's requirements against the code they cite (``prompts/critic.md``).

It must not be the model that wrote the cell: a cell is reviewed only when the critic tier's model differs from the model of the last tier the EARS writer
used for it (``allowed``; ``DocFixConfig.allow_same_model`` switches the guard off). Cells are reviewed in rank order (changed share x the severity of the
issues the cell already has) until the critic's budget is gone or ``critic_max_cells`` cells (per call) have been reviewed, ``critic_parallel`` at a time. A review is kept with a hash of what
was reviewed, so a cell is not reviewed again until its statements or its code change.

The answer is checked by code: every finding names an existing requirement of the cell (or null), evidence that is an item of the cell with a line range
inside it, and a severity; findings that fail are dropped and counted. One retry when the answer is not valid JSON.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from harness.llm import LLMError, parse_reply
from harness.tools import obj
from requirements.ears import parse_lines
from requirements.model import CellDoc, content_hash
from requirements.run import _order
from requirements.writer import CellOut, render_item

from .config import DocFixConfig
from .model import Derived, DocModel
from .prompts import critic_prompt

SEVERITIES = ("low", "medium", "high")
CRITIC_SCHEMA = {"type": "array", "items": obj({"requirement_id": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "problem": {"type": "string", "minLength": 1},
                                                "evidence": obj({"id": {"type": "string"}, "lines": {"type": "string"}}, ["id", "lines"]),
                                                "severity": {"type": "string", "enum": list(SEVERITIES)}}, ["requirement_id", "problem", "evidence", "severity"])}



@dataclass
class Review:
    cell: str
    findings: list[dict] | None                         # None: not reviewed
    reason: str | None = None                           # why not reviewed, or what was dropped
    model: str | None = None
    dropped: int = 0
    calls: int = 0
    hash: str = ""


@dataclass
class CriticStats:
    reviewed: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    dropped: int = 0
    calls: int = 0


def cell_prefixes(model: DocModel, d: Derived) -> dict[str, str]:
    """Cell id -> ``R<n>.C<m>``: the requirement id prefix, as the phase 25 outputs number them."""
    rows, cols = _order(d.inp)
    row_id = {r["id"]: f"R{n}" for n, r in enumerate(rows, 1)}
    col_id = {c["id"]: f"C{n}" for n, c in enumerate(cols, 1)}
    return {c.id: f"{row_id[c.row]}.{col_id[c.column]}" for c in d.cells}


def writer_model(llm, out: CellOut | None) -> str | None:
    """The model of the last tier the EARS writer used for the cell; None for a stub or a cell nobody wrote."""
    if out is None or not out.tiers:
        return None
    return llm.cfg.tier(out.tiers[-1]).model


def allowed(llm, cfg: DocFixConfig, out: CellOut | None) -> str | None:
    """None when the critic may review the cell, else why not."""
    mine = llm.cfg.tier(cfg.critic_tier).model
    if not cfg.allow_same_model and mine == writer_model(llm, out):
        return f"the critic's model ({mine}) wrote the cell"
    return None


def review_hash(doc: CellDoc, out: CellOut) -> str:
    return content_hash("\n".join([f"{s['template']}|{s['text']}|" + ",".join(f"{c['id']}:{c['lines']}" for c in s["cites"]) for s in out.statements]
                                  + [f"{i.id}:{content_hash(i.code)}" for i in doc.items]))


def rank_cells(model: DocModel, d: Derived, issues) -> list[str]:
    """Cells that have statements, by changed share x (1 + the severity of the open issues that concern the cell); ties in doc order."""
    order = {c.id: n for n, c in enumerate(d.cells)}
    score: dict[str, float] = {}
    for cid, doc in d.docs.items():
        o = model.stmts.get(cid)
        if o is None or not o.statements or o.source in ("stub", "empty") or not doc.items:
            continue
        blocks = {i.block for i in doc.items}
        sev = sum(i.severity for i in issues if cid in i.subjects or blocks & set(i.blocks))
        share = sum(1 for i in doc.items if i.changed and i.kind != "reference") / len(doc.items)
        score[cid] = share * (1.0 + sev)
    return sorted(score, key=lambda c: (-score[c], order.get(c, 0), c))


def render_cell(doc: CellDoc, out: CellOut, prefix: str, row_text: str, column_text: str, cfg: DocFixConfig) -> str:
    c = doc.cell
    lines = [f"Row requirement {c.row}: {row_text}", f"Column responsibility {c.column}: {column_text}", f"Cell: {c.row_name} × {c.column_name}", "", "Requirements:"]
    for k, s in enumerate(out.statements, 1):
        lines.append(f"{prefix}.{k} [{s['template']}] {s['text']}  (cites: " + ", ".join(f"{x['id']} lines {x['lines']}" for x in s["cites"]) + ")")
    lines += ["", "Code of the cell (changed items marked):"]
    lines += [render_item(i, cfg.critic_item_lines) for i in doc.items]
    return "\n".join(lines)


def check_findings(data: list[dict], doc: CellDoc, ids: set[str]) -> tuple[list[dict], list[str]]:
    items = {i.id: i for i in doc.items}
    kept, dropped = [], []
    for f in data:
        item = items.get(f["evidence"]["id"])
        lines = parse_lines(f["evidence"]["lines"])
        if f["requirement_id"] is not None and f["requirement_id"] not in ids:
            dropped.append(f"requirement {f['requirement_id']!r} is not in this cell")
        elif item is None:
            dropped.append(f"evidence {f['evidence']['id']!r} is no block or slice of this cell")
        elif lines is None or lines[0] < item.start or lines[1] > item.end:
            dropped.append(f"evidence lines {f['evidence']['lines']!r} are outside {item.start}-{item.end}")
        else:
            kept.append({"requirement_id": f["requirement_id"], "problem": f["problem"].strip(), "evidence": {"id": item.id, "lines": f["evidence"]["lines"].strip()},
                         "severity": f["severity"]})
    return kept, dropped


async def review_cell(llm, doc: CellDoc, out: CellOut, prefix: str, tops: tuple[str, str], cfg: DocFixConfig, budget=None, prompt_dir=None) -> Review:
    """One critic call (and one retry when the reply is not valid JSON)."""
    rev = Review(doc.cell.id, None, model=llm.cfg.tier(cfg.critic_tier).model, hash=review_hash(doc, out))
    messages = [{"role": "system", "content": critic_prompt(prompt_dir)}, {"role": "user", "content": render_cell(doc, out, prefix, tops[0], tops[1], cfg)}]
    ids = {f"{prefix}.{k}" for k in range(1, len(out.statements) + 1)}
    for attempt in range(2):
        if budget is not None and budget.exhausted():
            rev.reason = f"budget exhausted ({budget.exhausted()})"
            return rev
        try:
            resp = await llm.chat(messages, tier=cfg.critic_tier, budget=budget, agent="critic", purpose="review")
        except LLMError as e:
            rev.reason = f"the call failed ({str(e)[:100]})"
            return rev
        rev.calls += 1
        data, err = parse_reply(resp.content, CRITIC_SCHEMA)
        if err:
            rev.reason = f"the answer is not valid ({err})"
            messages = messages + [{"role": "assistant", "content": resp.content or ""},
                                   {"role": "user", "content": f"Your answer is not valid: {err}. Return only the JSON array."}]
            continue
        kept, dropped = check_findings(data, doc, ids)
        rev.findings, rev.dropped, rev.reason = kept, len(dropped), ("; ".join(dropped[:3]) if dropped else None)
        return rev
    return rev


async def review_cells(llm, model: DocModel, d: Derived, cells: list[str], cfg: DocFixConfig, budget=None, prompt_dir=None, force: bool = False) -> CriticStats:
    """Review ``cells`` in the order given. Findings go into ``model.critic``. A cell already reviewed with the same content is skipped unless ``force``."""
    st = CriticStats()
    prefixes = cell_prefixes(model, d)
    todo = []
    for cid in cells:
        doc, out = d.docs.get(cid), model.stmts.get(cid)
        if doc is None or out is None or not out.statements or out.source in ("stub", "empty"):
            st.skipped[cid] = "no statements written by the model"
            continue
        why = allowed(llm, cfg, out)
        if why:
            st.skipped[cid] = why
            continue
        if not force and cid in model.critic and model.critic[cid]["hash"] == review_hash(doc, out):
            continue
        todo.append(cid)
    if cfg.critic_max_cells is not None:
        st.skipped.update({c: "beyond critic_max_cells" for c in todo[cfg.critic_max_cells:]})
        todo = todo[:cfg.critic_max_cells]
    for w in range(0, len(todo), max(1, cfg.critic_parallel)):
        wave = todo[w:w + max(1, cfg.critic_parallel)]
        if budget is not None and budget.exhausted():
            for cid in todo[w:]:
                st.skipped[cid] = f"budget exhausted ({budget.exhausted()})"
            break
        revs = await asyncio.gather(*(review_cell(llm, d.docs[c], model.stmts[c], prefixes[c], (model.top.texts[d.docs[c].cell.row][0], " ".join(model.top.texts[d.docs[c].cell.column])),
                                                  cfg, budget, prompt_dir) for c in wave))
        for r in revs:
            st.calls += r.calls
            if r.findings is None:
                st.skipped[r.cell] = r.reason or "no answer"
                continue
            model.critic[r.cell] = {"hash": r.hash, "findings": r.findings, "model": r.model, "dropped": r.dropped}
            st.reviewed.append(r.cell)
            st.dropped += r.dropped
    return st
