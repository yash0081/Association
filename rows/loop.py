"""The row-finding loop (docs/column finding and row finding loops.md, "Row Finding Protocol") on the Phase 12 harness.

    loop = RowLoop(llm, repo_context, run, RowConfig(), budget=Budget(...), changed=changed_blocks)
    result = asyncio.run(loop.run())              # RowResult; outputs under <run>/final_rows/

It shares everything with the column loop's harness: prompt assembly (system = base + role + initial context, the status header as its
own message before every call), budget, notes, subagents, the stop conditions, the generic issue ranking. What differs: the tools
(rows/tools.py), the checks (rows/checks.py) and the header.

  1. First pass (CHEAP tier): the trigger groups, sorted by score, go to the cheap model in batches of ~20; confident proposals are applied,
     the others are hints (rows/firstpass.py).
  2. Main loop (STRONG tier): assigns what is left, creates / merges rows, marks shared blocks, works through the issues. System prompt: row
     base + row role + the repo's initial context + the compressed trigger view + the shared-candidate list; header, e.g.

         budget 40% (step 12/80) | rows 14 | unassigned 23 triggers (~1.2k blocks) | 6 issues, top sev 11 | shared candidates 9 undecided (3 above score 4)

     then the rows, the trigger groups still in no row (by score), the undecided shared candidates (by score) and the open issues.
  3. Stop (status ``complete``): every trigger is in a row, no open issue is above ``severity_threshold`` and no undecided shared candidate
     scores above ``shared_score_threshold``; also on budget, when the model answers with its final JSON, and on the harness's other conditions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from column.survey import FINAL_SCHEMA
from harness import Budget, Coverage, Harness, LoopSpec, LoopState, Role, StopConfig, build_initial_context
from harness.loop import LoopResult
from harness.shared_tools import register_shared_tools
from harness.subagents import DEFAULT_KINDS, OverlapGate, register_subagent_tools
from harness.tools import ToolRegistry

from .config import RowConfig
from .firstpass import FirstPassResult, first_pass
from .prompts import row_base, row_role
from .session import RowSession
from .tools import (MAIN_TOOLS, SUBAGENT_TOOLS, explore_area_kind, initial_view, investigate_issue_kind, register_investigate,
                    register_row_tools, row_header)

TASK = ("Run the row finding loop on this repository, following the order of work in your instructions. The status line before each step shows "
        "the rows, the trigger groups still in no row, the shared-function candidates and the open issues. When the stop conditions in your "
        "instructions hold the harness ends the loop; if you decide to stop earlier, answer with the final JSON.")


@dataclass
class RowResult:
    status: str                       # complete | final | idle | no_change | budget:<dim> | error
    complete: bool                    # every trigger assigned, no issue above the threshold, no high-score shared candidate undecided
    state: LoopState
    loop: LoopResult | None
    first_pass: FirstPassResult | None
    session: RowSession
    out_dir: Any = None
    final: Any = None

    def to_json(self) -> dict:
        s = self.session
        return {"status": self.status, "complete": self.complete, "steps": self.state.step, "status_line": s.status_line(),
                "rows": len(s.model.traced), "unassigned": s.unassigned(), "model_version": s.version,
                "first_pass": self.first_pass.to_json() if self.first_pass else None, "final": self.final,
                "usage": self.state.budget.snapshot()}


class RowLoop:
    def __init__(self, llm, repo, run, cfg: RowConfig | None = None, budget: Budget | None = None, changed=(), initial_context: str | None = None,
                 triggers=None, succ=None):
        self.cfg = cfg or RowConfig()
        self.repo, self.run_record = repo, run
        self.base = row_base()
        self.role = Role.raw("row loop", row_role())
        self.session = RowSession(repo, run, self.cfg, changed, triggers, succ=succ)
        self.gate = OverlapGate()
        reg = register_row_tools(register_subagent_tools(register_shared_tools(ToolRegistry())), self.session, self.cfg)
        register_investigate(reg, self.session, self.gate, self.cfg)
        kinds = {**DEFAULT_KINDS, "explore_area": explore_area_kind(self.cfg, self.base), "investigate_issue": investigate_issue_kind(self.cfg, self.base)}
        self.harness = Harness(llm, repo, run, registry=reg, initial_context="", kinds=kinds, budget=budget)
        self._repo_context = initial_context
        self.total_blocks = sum(len(r.blocks) for r in repo.index.records.values())

    @property
    def tools(self) -> tuple[str, ...]:
        large = self.total_blocks > self.cfg.subagent_min_blocks
        return tuple(t for t in MAIN_TOOLS if large or t not in SUBAGENT_TOOLS) + (SUBAGENT_TOOLS if large else ())

    def new_state(self, prev: LoopState | None = None) -> LoopState:
        """The loop's own state: its budget slice; the first pass's actions carried over; the checker's issues."""
        st = LoopState("rows", "rows", budget=self.harness.budget.child(label="rows", **self.cfg.budget), coverage=Coverage("groups", []))
        if prev is not None:
            st.actions = list(prev.actions)
        self.session.sync_state(st)
        return st

    def initial_context(self) -> str:
        repo_ctx = self._repo_context if self._repo_context is not None else build_initial_context(self.repo)
        return (repo_ctx.strip() + "\n\n" if repo_ctx.strip() else "") + initial_view(self.session)

    def spec(self) -> LoopSpec:
        cfg, session = self.cfg, self.session
        return LoopSpec("rows", self.role, TASK, tools=self.tools, tier="strong", final_schema=FINAL_SCHEMA,
                        stop=StopConfig(stop_when_idle=False, no_change_steps=cfg.no_change_steps),
                        render=lambda state: row_header(state, session, cfg), base=self.base,
                        stop_when=lambda state: "complete" if session.complete() else None)

    async def run(self) -> RowResult:
        fp = await first_pass(self.harness, self.session, self.cfg) if self.session.open_groups else None
        state = self.new_state(fp.state if fp else None)
        self.harness.set_initial_context(self.initial_context())
        loop = await self.harness.run_loop(self.spec(), state)
        res = RowResult(loop.status, self.session.complete(), state, loop, fp, self.session, final=loop.result)
        res.out_dir = self.write_outputs(res)
        return res

    # -- outputs ----------------------------------------------------------------------------------------------------------------------
    def accepted_issues(self) -> list[dict]:
        out = []
        ranking = self.session.check.ranking
        for rid, rec in sorted(self.session.accepted.records.items()):
            now = ranking.get(rid)
            out.append({"id": rid, "reason": rec.get("note", ""), "summary": rec.get("summary", ""), "blocks": rec.get("blocks", 0),
                        "types": rec.get("types", []), "subjects": rec.get("subjects", []), "hidden_now": bool(now is not None and now in ranking.accepted)})
        return out

    def write_outputs(self, res: RowResult):
        d = self.run_record.dir / "final_rows"
        d.mkdir(parents=True, exist_ok=True)
        s = self.session

        def dump(name: str, obj) -> None:
            (d / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=name != "rows.json", default=str) + "\n", encoding="utf8")

        rows = []
        for r in s.model.rows:
            row = {**r.to_json(), "trace_blocks": len(s.index.row(r))}
            if r.type in ("capability", "system"):
                row["trigger_info"] = [{"block": t, "kind": s.triggers[t].kind, "confidence": s.triggers[t].confidence,
                                        "trace_blocks": len(s.index.of(t))} for t in r.triggers if t in s.triggers]
            rows.append(row)
        dump("rows.json", {"version": s.version, "rows": rows, "unassigned": s.unassigned()})
        dump("shared_blocks.json", [{"block": b, **m, "row": next((r.id for r in s.model.rows if b in r.blocks), None)} for b, m in sorted(s.marks.items())])
        dump("reviewed_not_shared.json", [{"block": b, "reason": why} for b, why in sorted(s.reviewed.items())])
        dump("traces.json", {"rows": {r.id: sorted(s.index.row(r)) for r in s.model.traced},
                             "triggers": {t: sorted(s.index.of(t)) for r in s.model.traced for t in r.triggers}})
        dump("accepted_issues.json", self.accepted_issues())
        dump("remaining_issues.json", {"threshold": self.cfg.severity_threshold, "total_severity": round(s.severity(), 6),
                                       "issues": [i.to_json() for i in s.check.ranking.issues],
                                       "shared_candidates_undecided": [c.to_json() for c in s.candidates]})
        dump("actions.json", res.state.actions)
        dump("first_pass.json", s.first_pass)
        dump("summary.json", {**res.to_json(), "groups": [g.to_json() for g in s.groups]})
        return d
