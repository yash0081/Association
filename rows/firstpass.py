"""The batched first pass of the row loop (CHEAP tier, before the main loop).

The trigger groups (kind, prefix; sorted by score) go to the cheap model in batches of ``cfg.first_pass_batch`` (~20). For every group it
proposes ``{group -> row name, type, description, confidence}``: the confidence that every trigger of the group belongs to that row.
Proposals at or above ``cfg.first_pass_min_confidence`` are applied (one commit per batch: rows created or reused by name, the group's
triggers assigned); the others are kept as hints (``session.hints``) that the status header and the system prompt show next to the group,
and are left to the main agent. A batch the model cannot answer in valid JSON (after the harness's retry and escalation) is recorded and
its groups are left to the main agent as well.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from harness import LoopState
from harness.llm import InvalidJSON, LLMError, chat_json
from harness.tools import obj

from .config import RowConfig
from .prompts import row_base
from .session import RowSession

S = {"type": "string"}
FIRST_PASS_SCHEMA = obj({"proposals": {"type": "array", "items": obj({
    "group": {**S, "description": "the group key as given, kind:prefix"},
    "row": {**S, "description": "the row's name: what the system does, as a reader would name it"},
    "type": {"type": "string", "enum": ["capability", "system"]},
    "description": {**S, "description": "one line"},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1, "description": "that EVERY trigger of the group belongs to this row"}},
    ["group", "row", "type", "description", "confidence"])}}, ["proposals"])

FIRST_PASS_TASK = """This is the first pass, before the main agent starts. You get a batch of trigger groups (kind, prefix, how many
triggers, how many blocks they run, how much of that changed, how uncertain the entry points are, and a few example triggers), and the
rows that exist so far. For every group propose ONE row: its name, its type (capability or system), a one-line description, and your
confidence from 0 to 1 that EVERY trigger of the group belongs to that row. When the group belongs to a row that already exists, use
that row's name exactly. When the triggers of a group do different things, or you cannot tell, give a low confidence: the main agent
will look at the group. Reply with the JSON only: {"proposals": [one per group]}."""


@dataclass
class FirstPassResult:
    batches: int = 0
    applied: list[dict] = field(default_factory=list)          # {group, row, triggers, confidence}
    deferred: list[dict] = field(default_factory=list)         # {group, row, type, confidence}: proposals below the confidence threshold
    missing: list[str] = field(default_factory=list)           # groups the model said nothing about
    errors: list[str] = field(default_factory=list)
    state: LoopState | None = None

    def to_json(self) -> dict:
        return {"batches": self.batches, "applied": self.applied, "deferred": self.deferred, "missing": self.missing, "errors": self.errors,
                "usage": self.state.budget.snapshot() if self.state else None}


def _evidence(repo) -> dict[str, str]:
    try:
        return {e.block_id: e.text for e in repo.entries}
    except Exception:
        return {}


def batch_message(session: RowSession, groups, cfg: RowConfig, evidence: dict[str, str]) -> str:
    items = []
    for g in groups:
        items.append({"group": g.key, "kind": g.kind, "prefix": g.prefix, "triggers": len(g.triggers), "trace_blocks": g.size,
                      "changed_share": round(g.changed_share, 3), "uncertainty": round(g.uncertainty, 3),
                      "examples": [{"trigger": t, "entry": evidence.get(t, "")} for t in g.triggers[:cfg.first_pass_examples]]})
    rows = [{"name": r.name, "type": r.type, "description": r.description} for r in session.model.traced]
    return json.dumps({"existing_rows": rows, "groups": items}, indent=1)


async def first_pass(harness, session: RowSession, cfg: RowConfig, state: LoopState | None = None) -> FirstPassResult:
    """Run the batches (one after the other, so later batches see the rows of earlier ones). ``state``: the first pass's own loop state (its
    budget slice and its action log); one is made when none is given."""
    state = state or LoopState("first_pass", "first pass", budget=harness.budget.child(label="first_pass", **cfg.first_pass_budget))
    res = FirstPassResult(state=state)
    groups = list(session.open_groups)
    system = row_base().strip() + "\n\n" + FIRST_PASS_TASK
    evidence = _evidence(session.repo)
    size = max(1, cfg.first_pass_batch)
    for n, i in enumerate(range(0, len(groups), size), 1):
        if state.budget.exhausted():
            res.errors.append(f"budget exhausted ({state.budget.exhausted()}): {len(groups) - i} groups left to the main agent")
            break
        batch = groups[i:i + size]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": batch_message(session, batch, cfg, evidence)}]
        try:
            jr = await chat_json(harness.llm, messages, FIRST_PASS_SCHEMA, "cheap", schema_name="first_pass", budget=state.budget, agent="first_pass")
        except (InvalidJSON, LLMError) as e:
            res.errors.append(f"batch {n}: {type(e).__name__}: {e}")
            state.budget.charge(steps=1)
            continue
        state.budget.charge(steps=1)
        state.step += 1
        res.batches += 1
        keys = {g.key for g in batch}
        seen: dict[str, dict] = {}
        for p in jr.data["proposals"]:
            if p["group"] in keys and p["group"] not in seen:
                seen[p["group"]] = {**p, "confidence": min(1.0, max(0.0, float(p["confidence"])))}
        res.missing += [g.key for g in batch if g.key not in seen]
        high = [p for p in seen.values() if p["confidence"] >= cfg.first_pass_min_confidence]
        for p in seen.values():
            if p["confidence"] < cfg.first_pass_min_confidence:
                session.hints[p["group"]] = {"row": p["row"], "type": p["type"], "confidence": p["confidence"], "description": p["description"]}
                res.deferred.append({k: p[k] for k in ("group", "row", "type", "confidence")})
        if high:
            n_before = len(state.actions)
            session.apply_first_pass(high, state)
            res.applied += [a for rec in state.actions[n_before:] for a in rec.get("applied", [])]
    session.first_pass.append(res.to_json())
    return res
