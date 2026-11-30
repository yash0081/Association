"""The harness: runs a loop (model call -> tool calls -> state update -> stop check) and subagents, which are the same loop with
a smaller tool set and a budget carved out of the parent's.

One step of ``Harness.run_loop``:
  1. stop check (budget, idle, no state change)            -> ``check_stop``
  2. status header regenerated from the state              -> ``spec.render(state)``
  3. messages = static prefix + header + conversation      -> ``prompt.assemble``
  4. model call (tools, plus the final JSON schema if any); tokens and dollars charged to the budget
  5. tool calls run (in parallel when there are several) and their results go back into the conversation;
     a reply with no tool call is the final answer (validated against ``final_schema``: retry once, then escalate a tier)
  6. ``state.end_step()`` records whether anything changed
A model mistake (bad tool arguments, unknown tool, handler error) is an ``error:`` tool result, not an exception.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .llm import InvalidJSON, LLMBase, LLMError, settle_json
from .prompt import PromptParts, Role, assemble
from .initial_context import build_initial_context
from .repo import RepoContext
from .shared_tools import register_shared_tools
from .state import Budget, LoopState, Run, StopConfig, check_stop, render_status_header
from .subagents import DEFAULT_KINDS, SubagentKind, register_subagent_tools
from .tools import ToolContext, ToolRegistry, ToolResult
from .util import dumps, est_tokens

ELIDED = "[earlier tool result dropped to save context; call the tool again if you need it]"


@dataclass
class LoopSpec:
    name: str
    role: Role
    task: str                                   # the first user message
    tools: tuple[str, ...] | None = None        # None: every tool in the registry
    tier: str = "cheap"
    final_schema: dict | None = None            # shape of the final answer (validated; retried once, then escalated)
    stop: StopConfig = field(default_factory=StopConfig)
    render: Callable[[LoopState], str] = render_status_header
    max_tool_calls_per_step: int = 8
    max_conversation_tokens: int | None = 60_000
    keep_recent_messages: int = 6
    base: str | None = None                     # the base prompt (default: BASE_PROMPT); the column loop passes prompts/column_base.md
    stop_when: Callable[[LoopState], str | None] | None = None   # the loop's own stop condition: a reason, or None. Budget wins over it


@dataclass
class LoopResult:
    status: str                                 # final | idle | no_change | budget:<dim> | error | the loop's own stop reason (stop_when)
    result: Any                                 # the validated final JSON (None when there is none)
    final_text: str | None
    state: LoopState
    messages: list[dict]                        # the conversation
    error: str | None = None
    escalated: bool = False

    @property
    def steps(self) -> int:
        return self.state.step


def _schema_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:40] or "answer"


def elide_old_tool_results(conv: list[dict], max_tokens: int | None, keep_recent: int = 6) -> list[dict]:
    """Oldest tool results first are replaced by a stub until the conversation fits. The conversation itself is not changed."""
    if not max_tokens or est_tokens(dumps(conv)) <= max_tokens:
        return conv
    out = list(conv)
    for i, m in enumerate(out[:max(0, len(out) - keep_recent)]):
        if m.get("role") == "tool" and m["content"] != ELIDED:
            out[i] = {**m, "content": ELIDED}
            if est_tokens(dumps(out)) <= max_tokens:
                break
    return out


class Harness:
    def __init__(self, llm: LLMBase, repo: RepoContext, run: Run, *, registry: ToolRegistry | None = None,
                 initial_context: str | None = None, kinds: dict[str, SubagentKind] | None = None, budget: Budget | None = None):
        self.llm, self.repo, self.run = llm, repo, run
        if llm.log.path is None:
            llm.log.path, llm.log.run_id = run.llm_log, run.id
        self.registry = registry or register_subagent_tools(register_shared_tools(ToolRegistry()))
        self._initial_context = initial_context
        self.kinds = dict(DEFAULT_KINDS if kinds is None else kinds)
        self.budget = budget or Budget(label="run")

    @property
    def initial_context(self) -> str:
        if self._initial_context is None:                     # built once: every loop and subagent of the run sees the same bytes
            self._initial_context = build_initial_context(self.repo)
        return self._initial_context

    def set_initial_context(self, text: str) -> None:
        """Replace the initial context (a loop whose context depends on work done before the loop: the row loop's first pass)."""
        self._initial_context = text

    def register_kind(self, kind: SubagentKind) -> None:
        self.kinds[kind.name] = kind

    # -- the loop --------------------------------------------------------------------------------------------------------
    async def run_loop(self, spec: LoopSpec, state: LoopState | None = None, agent: str = "main") -> LoopResult:
        state = state or LoopState(spec.name, budget=self.budget.child(label=spec.name))
        registry = self.registry.subset(spec.tools) if spec.tools is not None else self.registry
        tool_specs = registry.specs() or None
        parts = PromptParts(spec.role, self.initial_context, **({"base": spec.base} if spec.base else {}))
        ctx = ToolContext(self.repo, state, self.run, agent, self)
        conv: list[dict] = [{"role": "user", "content": spec.task}]
        status, result, text, error, escalated = "error", None, None, None, False

        while True:
            why = check_stop(state, spec.stop)
            if spec.stop_when and not (why or "").startswith("budget"):
                why = spec.stop_when(state) or why
            if why:
                status = why
                break
            messages = assemble(parts, spec.render(state), elide_old_tool_results(conv, spec.max_conversation_tokens, spec.keep_recent_messages))
            left = state.budget.remaining("tokens")
            if left is not None and est_tokens(dumps(messages)) > left:          # the prompt alone would blow the budget
                status = "budget:tokens"
                break
            try:
                resp = await self.llm.chat(messages, tier=spec.tier, tools=tool_specs, schema=spec.final_schema,
                                           schema_name=_schema_name(spec.name), budget=state.budget, agent=agent)
            except LLMError as e:
                status, error = "error", f"{type(e).__name__}: {e}"
                break
            state.budget.charge(steps=1)
            state.step += 1
            if resp.tool_calls:
                conv.append(resp.assistant_message())
                cap = spec.max_tool_calls_per_step
                results = await asyncio.gather(*[self._call_tool(registry, c, ctx) for c in resp.tool_calls[:cap]])
                for i, c in enumerate(resp.tool_calls):
                    body = results[i].text if i < cap else f"error: at most {cap} tool calls per step; repeat this one next step"
                    conv.append({"role": "tool", "tool_call_id": c.id, "content": body})
                state.end_step()
                continue
            conv.append(resp.assistant_message())
            text = resp.content
            if spec.final_schema:
                try:
                    jr = await settle_json(self.llm, messages, resp, spec.final_schema, spec.tier, budget=state.budget, agent=agent,
                                           schema_name=_schema_name(spec.name))
                except InvalidJSON as e:
                    status, error = "error", str(e)
                    break
                except LLMError as e:
                    status, error = "error", f"{type(e).__name__}: {e}"
                    break
                result, text, escalated = jr.data, jr.response.content, jr.escalated
            status = "final"
            break
        return LoopResult(status, result, text, state, conv, error, escalated)

    @staticmethod
    async def _call_tool(registry: ToolRegistry, call, ctx: ToolContext) -> ToolResult:
        if call.error:
            return ToolResult(f"error: {call.error}", error=True)
        return await registry.call(call.name, call.arguments, ctx)

    # -- subagents -------------------------------------------------------------------------------------------------------
    async def run_subagent(self, kind: str, task: str, budget: Budget | dict | None = None, tier: str | None = None, *,
                           parent: Budget | None = None) -> dict:
        """Run a child loop of ``kind`` and return a structured result.

        ``budget``: a dict (``tokens`` / ``cost`` / ``steps``) carved from ``parent`` (default: the run's budget), a ``Budget`` used
        as is, or None for the kind's default. Whatever the child spends is charged up the chain, and it can never have more than
        the parent has left. The child gets only the kind's tools (no tools that start subagents)."""
        if kind not in self.kinds:
            raise ValueError(f"unknown subagent kind {kind!r} (have {sorted(self.kinds)})")
        k = self.kinds[kind]
        sub_id = self.run.next_sub_id(kind)
        child = budget if isinstance(budget, Budget) else (parent or self.budget).child(label=sub_id, **(budget or k.budget))
        spec = LoopSpec(sub_id, k.role, task, tools=k.tools, tier=tier or k.tier, final_schema=k.result_schema, stop=k.stop, base=k.base)
        state = LoopState(sub_id, budget=child)
        try:
            res = await self.run_loop(spec, state, agent=sub_id)
            status = "ok" if res.status == "final" else res.status
            out = {"result": res.result, "error": res.error}
        except Exception as e:                                   # one failed subagent must not take its siblings down
            status, out = "error", {"result": None, "error": f"{type(e).__name__}: {e}"}
        return {"agent": sub_id, "kind": kind, "status": status, **out, "steps": state.step,
                "questions": [{"id": q.id, "text": q.text, "est_blocks": q.est_blocks} for q in state.open_questions()],
                "hypotheses": dict(state.hypotheses), "notes": list(state.notes), "usage": child.snapshot()}

    async def run_subagents(self, jobs: list[dict]) -> list[dict]:
        """Run several subagents at once. Each job: ``{"kind", "task", "budget"?, "tier"?}``. Results come back in job order."""
        return list(await asyncio.gather(*[self.run_subagent(j["kind"], j["task"], j.get("budget"), j.get("tier")) for j in jobs]))
