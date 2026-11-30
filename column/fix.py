"""Phase B (fix issues) of the column-finding loop, on the Phase 12 harness. Runs after Phase A, on the same harness and model session.

    survey = Survey(llm, repo_context, run, SurveyConfig(), budget=Budget(...))
    await survey.run()                                    # Phase A: writes the first model; the checker's issues are ready
    result = await Fix(survey, FixConfig()).run()         # Phase B: FixResult; outputs under <run>/final/

The main agent (STRONG tier) keeps Phase A's exploration tools and gets expand_issue, accept_issue and edit_component_model (and, in a
repo with more than ``investigate_min_blocks`` blocks, investigate_issue; write_component_model is gone: edits go through patches, which
are guarded). Every edit and every accept re-applies the rules and reruns the checker (see column/session.py), then the next status
header shows the new state:

    budget 40% (step 12/80) | Phase B | 7 open issues | 5 above threshold 1 | top severity 18 | abstraction: shared 22% of blocks | ...
    Open issues by severity (full evidence for the top 5; expand_issue(id) for the others):
    <the top issues with their evidence, then one line per remaining issue>

``investigate_issue(issue_id)`` starts a CHEAP-tier, read-only subagent (the six exploration tools + expand_issue) that answers
{diagnosis, proposed_patch, confidence}; the main agent applies the patch with edit_component_model or drops it. Investigations
of issues whose evidence blocks do not overlap run in parallel; one whose evidence overlaps an investigation in flight waits for it.

Phase B ends (status ``complete``) when no open issue has a severity above ``severity_threshold``; also on budget, when the model
gives its final JSON, and on the harness's other stop conditions. Outputs: the final model, block -> component map, accepted issues
with their reasons, the remaining issues, the action log (``final/``) and the run's notes.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from harness import Coverage, LoopSpec, LoopState, Role, StopConfig
from harness.loop import LoopResult
from harness.state import Issue
from harness.subagents import OverlapGate, SubagentKind
from harness.tools import Tool, ToolContext, obj

from .session import ModelSession
from .survey import EXPLORE_TOOLS, FINAL_SCHEMA, S, Survey

FIX_TOOLS = ("expand_folder", "file_outline", "get_block", "neighbors", "grep", "read_doc", "list_entry_points", "set_hypothesis",
             "add_question", "resolve_question", "note", "expand_issue", "accept_issue", "edit_component_model")
INVESTIGATE_TOOLS = EXPLORE_TOOLS + ("expand_issue",)                  # read-only


@dataclass
class FixConfig:
    severity_threshold: float = 1.0              # stop: no open issue above this severity (a single unmapped block is 1.0; a dead rule 2.0)
    max_increase_pct: float = 10.0               # a patch raising the total severity by more than this is reverted (unless accepted with a reason)
    shared_warn_pct: float = 25.0                # the header warns when shared components hold more than this share of the blocks
    header_issues: int = 30                      # issue lines in the status header (the rest is only counted)
    header_top_k: int = 5                        # of them with full evidence
    header_evidence_blocks: int = 12             # evidence blocks listed per issue in the header (expand_issue lists all)
    investigate_min_blocks: int = 3000           # investigate_issue is offered only when the repo has more blocks than this
    budget: dict = field(default_factory=lambda: {"tokens": 800_000, "steps": 80})              # Phase B's slice of the run's budget
    investigate_budget: dict = field(default_factory=lambda: {"tokens": 60_000, "steps": 12})   # one investigate_issue subagent
    no_change_steps: int = 6


# ---- patches (tool schema and subagent result) ------------------------------------------------------------------------------------------
_COMP = {"id": {**S, "description": "letters, digits, _ - ."}, "name": S, "description": S, "kind": {"type": "string", "enum": ["normal", "shared"]}}
_PAIR = obj({"from": S, "to": S}, ["from", "to"])
PATCH_SCHEMA = obj({
    "add_components": {"type": "array", "items": obj(_COMP, ["id", "name"])},
    "edit_components": {"type": "array", "items": obj(_COMP, ["id"])},
    "remove_components": {"type": "array", "items": S, "description": "component ids; their rules and mappings go with them"},
    "add_rules": {"type": "array", "items": obj({"component": S, "type": {"type": "string", "enum": ["dir", "file", "sym", "block"]},
                                                  "pattern": S}, ["component", "type", "pattern"])},
    "edit_rules": {"type": "array", "items": obj({"id": S, "component": S, "type": {"type": "string", "enum": ["dir", "file", "sym", "block"]},
                                                   "pattern": S}, ["id"])},
    "remove_rules": {"type": "array", "items": S, "description": "rule ids (r1, r2, ...)"},
    "add_mappings": {"type": "array", "items": _PAIR},
    "remove_mappings": {"type": "array", "items": _PAIR}})

INVESTIGATE_RESULT = obj({"diagnosis": S, "proposed_patch": PATCH_SCHEMA, "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
                         ["diagnosis", "proposed_patch", "confidence"])


def investigate_issue_kind(cfg: FixConfig, base: str | None = None) -> SubagentKind:
    """The column loop's ``investigate_issue``: CHEAP tier, read-only tools plus expand_issue, no way to change the model."""
    role = Role(
        "investigate_issue (Phase B: diagnose one issue)",
        good_result="A diagnosis of the issue in two or three sentences: is it a mistake in the component model (and which rule, component "
                    "or mapping), or real structure? A patch to the model that would fix it (empty when it is real structure or you could "
                    "not tell); how confident you are, 0 to 1.",
        exploration="Call expand_issue first for the full evidence, then check the evidence blocks with get_block, neighbors and "
                    "file_outline. Look only at what could change your diagnosis. You cannot change the model: the main agent applies "
                    "or drops your patch.",
        decision="Decide from the code, not from the issue's wording. A patch uses the same pieces as edit_component_model (add / edit / "
                 "remove rules, components, expected mappings). Prefer one broad dir or file rule over many narrow ones. When you "
                 "cannot tell, give an empty patch and a low confidence.",
        stop="You can state a diagnosis, or about 80% of your budget is used (the status line shows it). Then reply with the final JSON "
             "and no tool call.")
    return SubagentKind("investigate_issue", role, INVESTIGATE_TOOLS, INVESTIGATE_RESULT, tier="cheap", budget=dict(cfg.investigate_budget),
                        stop=StopConfig(stop_when_idle=False, no_change_steps=None), base=base)


# ---- header and stop condition -----------------------------------------------------------------------------------------------------------
def fix_header(state: LoopState, session: ModelSession, cfg: FixConfig) -> str:
    b = state.budget
    head = [f"budget {round(b.fraction() * 100)}%" + (f" (step {b.used['steps']}/{b.limit['steps']})" if b.limit["steps"] else f" (step {b.used['steps']})"),
            "Phase B"]
    oi = state.open_issues()
    above = [i for i in oi if i.severity > cfg.severity_threshold]
    head.append(f"{len(oi)} open issues")
    head.append(f"{len(above)} above threshold {cfg.severity_threshold:g}")
    if oi:
        head.append(f"top severity {oi[0].severity:g}")
    if state.abstraction:
        pct = session.result.abstraction["percent"] if session.result else 0.0
        head.append(f"abstraction: {state.abstraction}" + (f" (above {cfg.shared_warn_pct:g}%: structure is being hidden)" if pct > cfg.shared_warn_pct else ""))
    acc = sum(1 for i in state.issues.values() if i.status == "accepted")
    if acc:
        head.append(f"accepted: {acc}")
    oq = state.open_questions()
    if oq:
        head.append(f"open Q: {len(oq)} (~{sum(q.est_blocks for q in oq)} blocks)")
    head.append(f"model: v{session.model.version}" if session.model else "model: not written")
    lines = [" | ".join(head)]
    if oi:
        lines.append(f"Open issues by severity (full evidence for the top {cfg.header_top_k}; expand_issue(id) for the others):")
        ranking = session.result.ranking if session.result else None
        for n, i in enumerate(oi[:cfg.header_issues]):
            full = ranking.get(i.id) if (ranking and n < cfg.header_top_k) else None
            lines.append(ranking.evidence_text(full, cfg.header_evidence_blocks) if full is not None else f"{n + 1}. {i.summary}")
        if len(oi) > cfg.header_issues:
            lines.append(f"... +{len(oi) - cfg.header_issues} more open issues (lower severity)")
    return "\n".join(lines)


def no_issue_above(state: LoopState, threshold: float) -> bool:
    return not state.open_issues(above=threshold)


TASK = ("Run Phase B (fix issues) of the column loop on this repository's component model, following the Phase B instructions. The status "
        "section before each step lists the open issues by severity. When no open issue is above the threshold the harness ends the loop; "
        "if you decide to stop earlier, answer with the final JSON.")


@dataclass
class FixResult:
    status: str                       # complete | final | idle | no_change | budget:<dim> | error
    complete: bool                    # no open issue above the threshold
    state: LoopState
    loop: LoopResult
    model: Any                        # the final ComponentModel
    applied: Any
    check: Any
    accepted: list[dict]              # accepted issues: id, summary, reason, blocks
    remaining: list[Issue]            # open issues
    actions: list[dict]
    out_dir: Any = None
    final: Any = None

    def to_json(self) -> dict:
        return {"status": self.status, "complete": self.complete, "steps": self.state.step,
                "model_version": self.model.version if self.model else None, "abstraction": self.check.abstraction if self.check else None,
                "accepted": self.accepted, "remaining": [{"id": i.id, "severity": round(i.severity, 6), "summary": i.summary} for i in self.remaining],
                "actions": self.actions, "final": self.final, "usage": self.state.budget.snapshot()}


class Fix:
    """Registers the Phase B tools on the survey's harness and runs the loop."""

    def __init__(self, survey: Survey, cfg: FixConfig | None = None):
        self.survey, self.cfg = survey, cfg or FixConfig()
        self.harness, self.session = survey.harness, survey.session
        self._gate = OverlapGate()
        self._install()

    # -- tools ---------------------------------------------------------------------------------------------------------------------------
    def _install(self) -> None:
        reg, session, cfg = self.harness.registry, self.session, self.cfg

        def expand_issue(ctx: ToolContext, issue_id: str) -> str:
            if session.result is None:
                return "error: there is no model and no issue yet."
            return session.result.ranking.expand(issue_id)

        def accept_issue(ctx: ToolContext, issue_id: str, reason: str) -> str:
            return session.accept(issue_id, reason, ctx.state, ctx.agent)

        def edit_component_model(ctx: ToolContext, patch: dict, reason: str, accept: list | None = None) -> str:
            return session.edit(patch, reason, ctx.state, ctx.agent, accept, cfg.max_increase_pct)

        reg.replace(Tool("expand_issue", "Full evidence for one issue: its problems and every evidence block.", obj({"issue_id": S}, ["issue_id"]),
                         expand_issue, "medium", 2500))
        reg.register(Tool("accept_issue", "Accept an open issue as real structure, not a mistake, with a reason. It is hidden while its evidence "
                          "stays similar and comes back if the evidence changes a lot.",
                          obj({"issue_id": S, "reason": {**S, "description": "why this is real structure"}}, ["issue_id", "reason"]),
                          accept_issue, "low", 400, inline=True))
        reg.register(Tool("edit_component_model",
                          "Change the component model with a patch (add / edit / remove rules, components, expected mappings) and say why in one line. "
                          "The rules are applied and the checker reruns at once; the result shows the total severity before and after. A patch that "
                          f"raises the total severity by more than {cfg.max_increase_pct:g}% is reverted, unless `accept` lists the new issues "
                          "(ids from the revert message) with a reason each.",
                          obj({"patch": PATCH_SCHEMA, "reason": {**S, "description": "one line: why the model changes"},
                               "accept": {"type": "array", "description": "issues to accept along with this patch",
                                          "items": obj({"issue_id": S, "reason": S}, ["issue_id", "reason"])}}, ["patch", "reason"]),
                          edit_component_model, "high", 2000))
        reg.replace(Tool("investigate_issue", "Start a subagent that investigates one issue and returns {diagnosis, proposed_patch, confidence}. Several "
                         "calls in one turn run in parallel when the issues share no evidence blocks.",
                         obj({"issue_id": S, "max_steps": {"type": "integer", "minimum": 1}, "max_tokens": {"type": "integer", "minimum": 1000}}, ["issue_id"]),
                         self._investigate, "high", 2000))
        self.harness.register_kind(investigate_issue_kind(cfg, self.survey.base))

    async def _investigate(self, ctx: ToolContext, issue_id: str, max_steps: int | None = None, max_tokens: int | None = None):
        issue = self.session.result.ranking.get(issue_id) if self.session.result else None
        if issue is None:
            return f"error: no issue {issue_id!r}. Open: " + (", ".join(i.id for i in self.session.result.ranking.issues[:10]) if self.session.result else "none")
        async with self._gate.hold(issue_id, issue.blocks):
            kind = self.harness.kinds["investigate_issue"]
            want = {**kind.budget, **{k: v for k, v in (("steps", max_steps), ("tokens", max_tokens)) if v}}
            task = (f"Investigate issue {issue_id}: {issue.summary}\nExpand it, check its evidence in the code, and say whether the component "
                    "model is wrong here and what patch would fix it.")
            before = self.session.severity()
            res = await self.harness.run_subagent("investigate_issue", task, want, parent=ctx.state.budget)
            ctx.state.log_action("investigate", agent=res["agent"], issue=issue_id, status=res["status"], severity_before=round(before, 4),
                                 severity_after=round(self.session.severity(), 4), reason=f"investigated {issue_id}", kept=True,
                                 confidence=(res["result"] or {}).get("confidence"))
            return {k: res[k] for k in ("agent", "status", "result", "steps", "usage") if k in res}

    # -- the loop ----------------------------------------------------------------------------------------------------------------------
    @property
    def tools(self) -> tuple[str, ...]:
        large = self.survey.total_blocks > self.cfg.investigate_min_blocks
        return FIX_TOOLS + (("investigate_issue",) if large else ())

    def new_state(self, prev: LoopState | None = None) -> LoopState:
        """Phase B's state: its own budget slice; hypotheses, questions and notes carried over from Phase A (``prev``); the checker's issues."""
        st = LoopState("phase_b", "B", budget=self.harness.budget.child(label="phase_b", **self.cfg.budget), coverage=Coverage("folders", []))
        if prev is not None:
            st.hypotheses, st.questions, st.notes = dict(prev.hypotheses), dict(prev.questions), list(prev.notes)
            st._qn = prev._qn
            st.ever_raised = prev.ever_raised
            st.actions = list(prev.actions)
        if self.session.model is None:
            self.session.load_latest(st)
        else:
            self.session.sync_state(st)
        return st

    def spec(self) -> LoopSpec:
        cfg, session = self.cfg, self.session
        return LoopSpec("phase_b", self.survey.role, TASK, tools=self.tools, tier="strong", final_schema=FINAL_SCHEMA,
                        stop=StopConfig(stop_when_idle=False, no_change_steps=cfg.no_change_steps),
                        render=lambda state: fix_header(state, session, cfg), base=self.survey.base,
                        stop_when=lambda state: "complete" if no_issue_above(state, cfg.severity_threshold) else None)

    async def run(self, prev: LoopState | None = None) -> FixResult:
        state = self.new_state(prev)
        loop = await self.harness.run_loop(self.spec(), state)
        s = self.session
        res = FixResult(loop.status, no_issue_above(state, self.cfg.severity_threshold), state, loop, s.model, s.applied, s.result,
                        self.accepted_issues(), state.open_issues(), list(state.actions), final=loop.result)
        res.out_dir = self.write_outputs(res)
        return res

    # -- outputs ----------------------------------------------------------------------------------------------------------------------
    def accepted_issues(self) -> list[dict]:
        out = []
        for rid, rec in sorted(self.session.accepted.records.items()):
            now = self.session.result.ranking.get(rid) if self.session.result else None
            out.append({"id": rid, "reason": rec.get("note", ""), "summary": rec.get("summary", ""), "blocks": rec.get("blocks", 0),
                        "types": rec.get("types", []), "subjects": rec.get("subjects", []),
                        "hidden_now": bool(now is not None and now in self.session.result.ranking.accepted)})
        return out

    def write_outputs(self, res: FixResult):
        d = self.survey.run_record.dir / "final"
        d.mkdir(parents=True, exist_ok=True)
        s = self.session
        (d / "model.json").write_text(json.dumps(s.model.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        (d / "block_map.json").write_text(json.dumps(s.block_map(), indent=0, sort_keys=True) + "\n", encoding="utf8")
        (d / "accepted_issues.json").write_text(json.dumps(res.accepted, indent=1) + "\n", encoding="utf8")
        (d / "remaining_issues.json").write_text(json.dumps(
            {"threshold": self.cfg.severity_threshold, "total_severity": round(s.severity(), 6),
             "issues": [i.to_json() for i in s.result.ranking.issues]}, indent=1, default=str) + "\n", encoding="utf8")
        (d / "actions.json").write_text(json.dumps(res.actions, indent=1, default=str) + "\n", encoding="utf8")
        (d / "summary.json").write_text(json.dumps({**res.to_json(), "counts": s.applied.counts(), "applied_rules": [r.to_json() for r in s.applied.rules.values()]},
                                                   indent=1, default=str) + "\n", encoding="utf8")
        return d
