"""Subagent kinds: a role, a restricted tool set, a result schema and a default budget.

``Harness.run_subagent(kind, task, budget, tier)`` (harness/loop.py) runs one as a child loop. The two kinds below are the column
loop's (``explore_area`` for Phase A, ``investigate_issue`` for Phase B); their roles and result shapes are minimal on purpose and
get their final wording with the loops (later phases). The row loop registers its own kinds with ``register_kind``.

A subagent never gets the tools that start subagents (no nesting) and never gets more budget than its parent has left.
"""
from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field

from .prompt import Role
from .state import StopConfig
from .tools import Tool, ToolContext, ToolRegistry, obj

S = {"type": "string"}
SPAWNING_TOOLS = ("explore_area", "investigate_issue")


@dataclass(frozen=True)
class SubagentKind:
    name: str
    role: Role
    tools: tuple[str, ...]
    result_schema: dict
    tier: str = "cheap"
    budget: dict = field(default_factory=lambda: {"tokens": 60_000, "cost": None, "steps": 12})
    stop: StopConfig = field(default_factory=StopConfig)
    base: str | None = None                  # base prompt for this kind (default: BASE_PROMPT)

    def __post_init__(self):
        if bad := [t for t in self.tools if t in SPAWNING_TOOLS]:
            raise ValueError(f"subagent kind {self.name!r} may not use {bad}: subagents do not start subagents")


_READ_ONLY = ("file_outline", "get_block", "neighbors", "grep", "read_doc", "list_entry_points", "expand_folder")

EXPLORE_AREA = SubagentKind(
    "explore_area",
    Role("explore_area (Phase A: survey one area)",
         good_result="A short summary of what the area is, a hypothesis for each part you are sure enough about, the open questions that "
                     "remain (with estimated block counts), and the block ids that back your claims.",
         exploration="Start from file_outline and neighbors; read code with get_block only where a decision depends on it. Stay inside "
                     "the area you were given. Prefer entry points and the most-connected blocks.",
         decision="Work on what is uncertain, covers many blocks, could change which component exists, and cannot be seen by the checker.",
         stop="You can state a hypothesis for the area, or you have used your budget. Then answer with the final JSON."),
    _READ_ONLY + ("set_hypothesis", "add_question", "resolve_question", "note"),
    obj({"summary": S, "hypotheses": {"type": "array", "items": obj({"scope": S, "text": S}, ["scope", "text"])},
         "new_questions": {"type": "array", "items": obj({"text": S, "est_blocks": {"type": "integer", "minimum": 0}}, ["text", "est_blocks"])},
         "evidence_blocks": {"type": "array", "items": S}},
        ["summary", "hypotheses", "new_questions", "evidence_blocks"]))

INVESTIGATE_ISSUE = SubagentKind(
    "investigate_issue",
    Role("investigate_issue (Phase B: judge one issue)",
         good_result="A verdict on the issue (real, not_real or unclear), the reason in two or three sentences, the block ids that "
                     "prove it, and the change you would make.",
         exploration="Call expand_issue first, then check the evidence blocks with get_block and neighbors.",
         decision="Decide from the code, not from the issue's wording. Say unclear rather than guess.",
         stop="You have a verdict backed by block ids, or you have used your budget."),
    _READ_ONLY + ("expand_issue", "note"),
    obj({"verdict": {"type": "string", "enum": ["real", "not_real", "unclear"]}, "summary": S,
         "evidence_blocks": {"type": "array", "items": S}, "suggested_action": S},
        ["verdict", "summary", "evidence_blocks", "suggested_action"]))

DEFAULT_KINDS = {k.name: k for k in (EXPLORE_AREA, INVESTIGATE_ISSUE)}


class OverlapGate:
    """Investigations of things whose evidence blocks overlap must not run at once (they would look at, and propose changes to, the
    same code): ``async with gate.hold(key, blocks)`` waits for every in-flight hold with the same key or an overlapping block set,
    then holds. Holds on disjoint evidence run in parallel."""

    def __init__(self):
        self._inflight: dict[str, tuple[set, asyncio.Event]] = {}

    @contextlib.asynccontextmanager
    async def hold(self, key: str, blocks):
        ev = set(blocks)
        while True:
            waits = [e for k, (b, e) in self._inflight.items() if k == key or (ev & b)]
            if not waits:
                break
            await asyncio.gather(*[e.wait() for e in waits])
        done = asyncio.Event()
        self._inflight[key] = (ev, done)                        # no await between the check and this line: no two overlapping holds start together
        try:
            yield
        finally:
            self._inflight.pop(key, None)
            done.set()


def _budget_arg(max_steps, max_tokens) -> dict | None:
    b = {k: v for k, v in (("steps", max_steps), ("tokens", max_tokens)) if v}
    return b or None


async def _explore_area(ctx: ToolContext, question: str, max_steps: int | None = None, max_tokens: int | None = None):
    return await _spawn(ctx, "explore_area", question, max_steps, max_tokens)


async def _investigate_issue(ctx: ToolContext, issue_id: str, max_steps: int | None = None, max_tokens: int | None = None):
    return await _spawn(ctx, "investigate_issue", f"Investigate issue {issue_id}.", max_steps, max_tokens)


async def _spawn(ctx: ToolContext, kind: str, task: str, max_steps, max_tokens):
    k = ctx.harness.kinds[kind]
    want = {**k.budget, **(_budget_arg(max_steps, max_tokens) or {})}
    res = await ctx.harness.run_subagent(kind, task, want, parent=ctx.state.budget)
    return {k_: res[k_] for k_ in ("agent", "status", "result", "steps", "usage") if k_ in res}


def register_subagent_tools(reg: ToolRegistry) -> ToolRegistry:
    """The two tools a parent loop uses to start subagents. Several calls in one model turn run in parallel."""
    n = {"max_steps": {"type": "integer", "minimum": 1}, "max_tokens": {"type": "integer", "minimum": 1000}}
    reg.register(Tool("explore_area", "Start a subagent that surveys one area of the repo and returns a summary, hypotheses and open "
                      "questions. Use for large areas; several calls in one turn run in parallel.",
                      obj({"question": S, **n}, ["question"]), _explore_area, "high", 2000))
    reg.register(Tool("investigate_issue", "Start a subagent that investigates one issue and returns a verdict with evidence.",
                      obj({"issue_id": S, **n}, ["issue_id"]), _investigate_issue, "high", 2000))
    return reg
