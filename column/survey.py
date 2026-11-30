"""Phase A (survey) of the column-finding loop, on the Phase 12 harness.

    survey = Survey(llm, repo_context, run, SurveyConfig(), budget=Budget(...))
    result = asyncio.run(survey.run())              # SurveyResult: status, complete, conditions, model, issues, ...

The main agent runs on the STRONG tier with: expand_folder, file_outline, get_block, neighbors, grep, read_doc, list_entry_points,
set_hypothesis, add_question, resolve_question, note, write_component_model, and (only in a repo with more than
``explore_area_min_blocks`` blocks) explore_area. Several explore_area calls in one turn run in parallel as CHEAP-tier,
read-only subagents with their own slice of the budget; they answer ``{answer, suggested_rules, confidence, evidence_block_ids}``
and the main agent decides what to keep.

System prompt: prompts/column_base.md + prompts/column_role.md + the initial context; the status header (regenerated before every
call) follows it:

    budget 61% (step 8/30) | Phase A | coverage 7/12 folders (missing: billing, jobs) | open Q: 4 (~520 blocks) | top: Q2 | ...

Phase A ends (status ``complete``) when all three hold: every top-level folder has a hypothesis, no open question covers more than
``max_question_fraction`` of the blocks, and a model has been written (``write_component_model`` applies the rules and runs the
checker at once, so the ranked issues are ready for Phase B). It also ends on budget, when the model answers with its final JSON,
and on the harness's other stop conditions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from checker import CheckerConfig
from harness import Budget, Coverage, Harness, LoopSpec, LoopState, Role, StopConfig
from harness.loop import LoopResult
from harness.shared_tools import register_shared_tools
from harness.state import Issue, render_status_header
from harness.subagents import DEFAULT_KINDS, SubagentKind, register_subagent_tools
from harness.tools import Tool, ToolRegistry, obj

from .prompts import column_base, column_role
from .session import ModelSession

S = {"type": "string"}
MAIN_TOOLS = ("expand_folder", "file_outline", "get_block", "neighbors", "grep", "read_doc", "list_entry_points", "set_hypothesis",
              "add_question", "resolve_question", "note", "write_component_model")
EXPLORE_TOOLS = ("expand_folder", "file_outline", "get_block", "neighbors", "grep", "read_doc")      # read-only


@dataclass
class SurveyConfig:
    explore_area_min_blocks: int = 3000          # explore_area is offered only when the repo has more blocks than this
    max_question_fraction: float = 0.05          # stop: no open question may cover more than this share of the blocks
    budget: dict = field(default_factory=lambda: {"tokens": 800_000, "steps": 60})        # Phase A's slice of the run's budget
    explore_budget: dict = field(default_factory=lambda: {"tokens": 60_000, "steps": 12})   # one explore_area subagent
    no_change_steps: int = 6                     # steps in a row that change nothing before the loop gives up (reading changes nothing)
    questions_in_header: int = 5                 # open questions listed (by est. blocks) in the status header
    checker: CheckerConfig = field(default_factory=CheckerConfig)


# ---- the subagent ---------------------------------------------------------------------------------------------------------------
EXPLORE_RESULT = obj({
    "answer": S,
    "suggested_rules": {"type": "array", "items": obj({"component": S, "type": {"type": "string", "enum": ["dir", "file", "sym", "block"]},
                                                         "pattern": S}, ["component", "type", "pattern"])},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "evidence_block_ids": {"type": "array", "items": S}},
    ["answer", "suggested_rules", "confidence", "evidence_block_ids"])


def explore_area_kind(cfg: SurveyConfig, base: str | None = None) -> SubagentKind:
    """The column loop's ``explore_area``: CHEAP tier, read-only tools, no way to write hypotheses, questions or the model."""
    role = Role(
        "explore_area (Phase A: answer one question about one area)",
        good_result="An answer to the question you were given, in a few sentences; the component rules you would suggest for it "
                    "(type dir, file, sym or block, with the component each belongs to); how confident you are, 0 to 1; and the block "
                    "ids that back the answer.",
        exploration="Start with expand_folder and file_outline; use neighbors to see what the area depends on and what depends on it; "
                    "read code with get_block only where the answer depends on it. Stay inside the area the question names. You cannot "
                    "record hypotheses, questions or the model: the main agent decides what to keep.",
        decision="Look only at what could change your answer. When you could not find out, say so and give a low confidence instead of "
                 "guessing.",
        stop="You can answer the question, or about 80% of your budget is used (the status line shows it). Then reply with the final "
             "JSON and no tool call.")
    return SubagentKind("explore_area", role, EXPLORE_TOOLS, EXPLORE_RESULT, tier="cheap", budget=dict(cfg.explore_budget),
                        stop=StopConfig(stop_when_idle=False, no_change_steps=None), base=base)


# ---- the model tool -----------------------------------------------------------------------------------------------------------------
_MODEL_SCHEMA = obj({
    "components": {"type": "array", "items": obj({
        "id": {**S, "description": "letters, digits, _ - ."}, "name": S, "description": S,
        "kind": {"type": "string", "enum": ["normal", "shared"]}}, ["id", "name"])},
    "expected_mappings": {"type": "array", "description": "allowed dependency directions", "items": obj({"from": S, "to": S}, ["from", "to"])},
    "rules": {"type": "array", "items": obj({
        "component": S, "type": {"type": "string", "enum": ["dir", "file", "sym", "block"]},
        "pattern": {**S, "description": "dir/file: glob from the repo root (*, **, ?, [..], {a,b}); sym: qualified name; block: block id"}},
        ["component", "type", "pattern"])}},
    ["components", "rules"])


def write_component_model_tool(session: ModelSession) -> Tool:
    def handler(ctx, model: dict, reason: str) -> str:
        return session.write(model, reason, ctx.state, ctx.agent)
    return Tool("write_component_model",
                "Write the whole component model (components, expected mappings, rules) and say why in one line. The rules are applied "
                "and the checker runs at once; the result shows how many blocks are mapped and the top issues. Each call replaces the "
                "previous model.",
                obj({"model": _MODEL_SCHEMA, "reason": {**S, "description": "one line: why the model is like this / why it changes"}},
                    ["model", "reason"]), handler, "high", 2500)


# ---- status header and stop conditions ----------------------------------------------------------------------------------------------
def conditions(state: LoopState, session: ModelSession, total_blocks: int, cfg: SurveyConfig) -> dict[str, bool]:
    limit = cfg.max_question_fraction * total_blocks
    return {"hypotheses": not state.coverage.missing(),
            "questions": all(q.est_blocks <= limit for q in state.open_questions()),
            "model": session.complete}


def survey_header(state: LoopState, session: ModelSession, cfg: SurveyConfig) -> str:
    """The standard header, then the open questions sorted by estimated blocks, then the model's version."""
    parts = [render_status_header(state)]
    oq = state.open_questions()
    if oq:
        shown = "; ".join(f'{q.id} ~{q.est_blocks} "{q.text[:50]}{"..." if len(q.text) > 50 else ""}"' for q in oq[:cfg.questions_in_header])
        parts.append("questions by est. blocks: " + shown + (f"; +{len(oq) - cfg.questions_in_header} more" if len(oq) > cfg.questions_in_header else ""))
    parts.append(f"model: v{session.model.version}" if session.model else "model: not written")
    return " | ".join(parts)


FINAL_SCHEMA = obj({"summary": {**S, "description": "what the survey found and what the model says, a few sentences"},
                    "open_risks": {"type": "array", "items": S}}, ["summary", "open_risks"])

TASK = ("Run Phase A (survey) of the column loop on this repository, following the order of work in your instructions. The status "
        "line before each step shows what is still missing. When Phase A's stop conditions hold the harness ends the loop; if you "
        "decide to stop earlier, answer with the final JSON.")


@dataclass
class SurveyResult:
    status: str                       # complete | final | idle | no_change | budget:<dim> | error
    complete: bool                    # all three stop conditions hold
    conditions: dict
    state: LoopState
    loop: LoopResult
    model: Any                        # the last ComponentModel written (None if none)
    applied: Any                      # components.Applied for it
    check: Any                        # checker.CheckResult for it
    issues: list[Issue]               # what the checker found: Phase B starts from these
    final: Any = None                 # the model's final JSON, if it gave one

    def to_json(self) -> dict:
        s = self.state
        return {"status": self.status, "complete": self.complete, "conditions": self.conditions, "steps": s.step,
                "hypotheses": s.hypotheses, "missing_folders": s.coverage.missing(),
                "questions": [{"id": q.id, "text": q.text, "est_blocks": q.est_blocks, "status": q.status, "answer": q.answer}
                              for q in s.questions.values()],
                "notes": s.notes, "model_version": self.model.version if self.model else None,
                "issues": [{"id": i.id, "severity": round(i.severity, 6), "summary": i.summary} for i in self.issues],
                "final": self.final, "usage": s.budget.snapshot()}


class Survey:
    """Builds the harness for Phase A (registry with ``write_component_model``, the column ``explore_area``) and runs the loop."""

    def __init__(self, llm, repo, run, cfg: SurveyConfig | None = None, budget: Budget | None = None, initial_context: str | None = None,
                 prompts_dir=None):
        self.cfg = cfg or SurveyConfig()
        self.repo, self.run_record = repo, run
        self.base = column_base(prompts_dir)
        self.role = Role.raw("column loop, Phase A (survey)", column_role(prompts_dir))
        self.session = ModelSession(repo, run, self.cfg.checker)
        reg = register_subagent_tools(register_shared_tools(ToolRegistry()))
        reg.register(write_component_model_tool(self.session))
        kinds = {**DEFAULT_KINDS, "explore_area": explore_area_kind(self.cfg, self.base)}
        self.harness = Harness(llm, repo, run, registry=reg, initial_context=initial_context, kinds=kinds, budget=budget)
        self.total_blocks = sum(len(r.blocks) for r in repo.index.records.values())
        self.top_folders = repo.children("")[0]

    @property
    def tools(self) -> tuple[str, ...]:
        large = self.total_blocks > self.cfg.explore_area_min_blocks
        return MAIN_TOOLS + (("explore_area",) if large else ())

    def new_state(self) -> LoopState:
        budget = self.harness.budget.child(label="phase_a", **self.cfg.budget)
        return LoopState("phase_a", "A", budget=budget, coverage=Coverage("folders", list(self.top_folders), mode="hypothesis"))

    def spec(self) -> LoopSpec:
        cfg, session = self.cfg, self.session

        def stop_when(state: LoopState) -> str | None:
            return "complete" if all(conditions(state, session, self.total_blocks, cfg).values()) else None
        return LoopSpec("phase_a", self.role, TASK, tools=self.tools, tier="strong", final_schema=FINAL_SCHEMA,
                        stop=StopConfig(stop_when_idle=False, no_change_steps=cfg.no_change_steps),
                        render=lambda state: survey_header(state, session, cfg), base=self.base, stop_when=stop_when)

    async def run(self) -> SurveyResult:
        state = self.new_state()
        loop = await self.harness.run_loop(self.spec(), state)
        cond = conditions(state, self.session, self.total_blocks, self.cfg)
        s = self.session
        res = SurveyResult(loop.status, all(cond.values()), cond, state, loop, s.model, s.applied, s.result,
                           list(state.issues.values()), loop.result)
        (self.run_record.dir / "survey.json").write_text(json.dumps(res.to_json(), indent=1, sort_keys=True, default=str))
        return res
