"""The doc correction loop (phase 26) on the Phase 12 harness.

    fix = DocFix(llm, repo_context, run, model, DocFixConfig(), budget=Budget(...))
    result = asyncio.run(fix.run())                      # DocFixResult; outputs under <run>/final_doc/

  1. The checks run on the whole model (coverage, not in HLD, order, row coherence, slice fallbacks, links); the critic (STRONG tier, never the model that wrote
     the cell) reviews the cells in rank order (changed share x severity of the cell's issues) until its budget is used.
  2. Main loop (STRONG tier): the orchestrator picks fixes for the top issues, smallest first (move a block < change a slice < rewrite a cell < reorder columns <
     change the HLD, ``prompts/correction.md``); after each fix only the affected checks run again; a fix that raises the total severity is reverted.
  3. Stop (status ``complete`` / ``marginal_gain``): no issue above the severity threshold; the last ``stop_window`` actions gained less than ``min_gain``;
     also on budget, when the model answers with its final JSON, and on the harness's other conditions. What is left stays in ``open_issues.json`` / ``.md``.

Status header: ``budget 35% | 9 open issues | top sev 14 | coverage 100% | order violations 3 | critic reviewed 22/31 cells`` and the open issues.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from column.survey import FINAL_SCHEMA
from harness import Budget, Coverage, Harness, LoopSpec, LoopState, Role, StopConfig
from harness.loop import LoopResult
from harness.shared_tools import register_shared_tools
from harness.tools import ToolRegistry
from requirements.run import assemble
from requirements.writer import CellOut, rank_cells, stub_statements

from .config import DocFixConfig
from .model import DocModel
from .prompts import correction_prompt
from .session import DocSession, prune
from .tools import MAIN_TOOLS, doc_header, no_issue_above, register_doc_tools

TASK = ("Correct the generated design doc of this change, following your instructions. The status section before each step lists the open issues by severity. "
        "When no open issue is above the threshold, or further fixes stop paying off, the harness ends the loop; if you decide to stop earlier, answer with the final JSON.")


def marginal_gain(actions: list[dict], window: int) -> float | None:
    """Total severity the last ``window`` actions removed (a reverted action removed nothing); None while there are fewer than ``window`` actions."""
    if len(actions) < window:
        return None
    return sum(a["severity_before"] - (a["severity_after"] if a.get("kept", True) else a["severity_before"]) for a in actions[-window:])


@dataclass
class DocFixResult:
    status: str                       # complete | marginal_gain | final | idle | no_change | budget:<dim> | error
    complete: bool                    # no open issue above the severity threshold
    state: LoopState
    loop: LoopResult | None
    session: DocSession
    out_dir: Any = None
    final: Any = None

    def to_json(self) -> dict:
        s = self.session
        return {"status": self.status, "complete": self.complete, "steps": self.state.step, "status_numbers": s.status_numbers(), "total_severity": round(s.severity(), 6),
                "open_issues": len(s.ranking.issues) if s.ranking else 0, "accepted": len(s.ranking.accepted) if s.ranking else 0, "actions": len(self.state.actions),
                "check_runs": dict(s.check_runs), "critic": {"reviewed": s.critic_stats.reviewed, "skipped": s.critic_stats.skipped, "calls": s.critic_stats.calls},
                "final": self.final, "usage": self.state.budget.snapshot()}


class DocFix:
    def __init__(self, llm, repo, run, model: DocModel, cfg: DocFixConfig | None = None, budget: Budget | None = None, initial_context: str | None = None,
                 prompts_dir=None, accepted=None):
        self.cfg = cfg or DocFixConfig()
        self.run_record = run
        self.role = Role.raw("doc correction loop", correction_prompt(prompts_dir))
        reg = register_shared_tools(ToolRegistry())
        self.harness = Harness(llm, repo, run, registry=reg, initial_context=initial_context, kinds={}, budget=budget)
        critic_budget = self.harness.budget.child(label="critic", **self.cfg.critic_budget)
        self.session = DocSession(self.harness.llm, model, run, self.cfg, accepted, prompts_dir, critic_budget)
        register_doc_tools(reg, self.session)

    def new_state(self) -> LoopState:
        st = LoopState("doc_fix", "doc", budget=self.harness.budget.child(label="doc_fix", **self.cfg.budget), coverage=Coverage("cells", []))
        self.session.budget = st.budget
        self.session.sync_state(st)
        return st

    def spec(self) -> LoopSpec:
        cfg, session = self.cfg, self.session

        def stop_when(state: LoopState) -> str | None:
            if no_issue_above(state, cfg.severity_threshold):
                return "complete"
            gain = marginal_gain(state.actions, cfg.stop_window)
            return "marginal_gain" if gain is not None and gain < cfg.min_gain else None
        return LoopSpec("doc_fix", self.role, TASK, tools=MAIN_TOOLS, tier="strong", final_schema=FINAL_SCHEMA,
                        stop=StopConfig(stop_when_idle=False, no_change_steps=cfg.no_change_steps),
                        render=lambda state: doc_header(state, session, cfg), stop_when=stop_when)

    async def run(self) -> DocFixResult:
        s = self.session
        state = self.new_state()
        s.start(state)
        if self.cfg.critic:
            await s.review(state)
        loop = await self.harness.run_loop(self.spec(), state)
        res = DocFixResult(loop.status, no_issue_above(state, self.cfg.severity_threshold), state, loop, s, final=loop.result)
        res.out_dir = self.write_outputs(res)
        return res

    # -- outputs ----------------------------------------------------------------------------------------------------------------------
    def accepted_issues(self) -> list[dict]:
        s = self.session
        out = []
        for rid, rec in sorted(s.accepted.records.items()):
            now = s.ranking.get(rid) if s.ranking else None
            out.append({"id": rid, "reason": rec.get("note", ""), "summary": rec.get("summary", ""), "blocks": rec.get("blocks", 0), "types": rec.get("types", []),
                        "subjects": rec.get("subjects", []), "hidden_now": bool(now is not None and s.ranking and now in s.ranking.accepted)})
        return out

    def open_issues(self) -> list[dict]:
        """The issues left, for the doc: by cell and row, so a renderer can show each one where it belongs."""
        s = self.session
        by_row = {c.id: c.row for c in s.derived.doc.cells}
        return [{**i.to_json(), "cells": [c for c in i.subjects if c in by_row], "rows": sorted({by_row[c] for c in i.subjects if c in by_row}),
                 "above_threshold": i.severity > self.cfg.severity_threshold} for i in s.ranking.issues]

    def write_outputs(self, res: DocFixResult) -> Path:
        d = self.run_record.dir / "final_doc"
        d.mkdir(parents=True, exist_ok=True)
        s, cfg = self.session, self.cfg
        m = s.model
        clean = m.copy()                                               # a stale cite (an item that is not in its cell any more) is an open issue, but it cannot be exported
        prune(clean, clean.derive(cfg))
        dv = clean.derive(cfg)

        def dump(name: str, obj) -> None:
            (d / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf8")

        outs: dict[str, CellOut] = {}
        for c in dv.cells:
            doc = dv.docs[c.id]
            outs[c.id] = clean.stmts.get(c.id) or (CellOut(c.id, stub_statements(doc), "stub", stub_reason="a cell added by the correction loop")
                                                   if [i for i in doc.items if i.kind != "reference"] else CellOut(c.id, [], "empty"))
        ranked = [x.cell.id for x in rank_cells(dv.docs)]
        assemble(dv.inp, cfg.requirements, dv.docs, m.top, outs, ranked, d)                       # requirements.json, links.json, interfaces.json, coverage.json
        dump("hld.json", m.hld)
        dump("cells.json", {"cells": [{"id": c.id, "row": c.row, "column": c.column, "row_name": c.row_name, "column_name": c.column_name,
                                       "blocks": [{"block": b, "home": h} for b, h in c.blocks]} for c in dv.cells],
                           "problems": [{"kind": "not_in_hld", "block": b, "missing": n["missing"], "placed": n.get("placed", False)} for b, n in sorted(m.nat.items())
                                        if n.get("missing")]})
        dump("sections.json", {"blocks": [m.section_recs[b] for b in sorted(m.section_recs)]})
        dump("slices.json", {"blocks": list(dv.inp.slices.values())})
        dump("annotations.json", {"blocks": list(dv.inp.annotations.values())})
        dump("critic.json", {"cells": m.critic, "skipped": s.critic_stats.skipped})
        dump("accepted_issues.json", self.accepted_issues())
        dump("open_issues.json", {"threshold": cfg.severity_threshold, "total_severity": round(s.severity(), 6), "status": doc_header(res.state, s, cfg).splitlines()[0],
                                  "issues": self.open_issues()})
        (d / "open_issues.md").write_text(self.open_issues_md(res) + "\n", encoding="utf8")
        dump("actions.json", list(res.state.actions))
        dump("summary.json", res.to_json())
        return d

    def open_issues_md(self, res: DocFixResult) -> str:
        s = self.session
        lines = ["# Open issues", "", doc_header(res.state, s, self.cfg).splitlines()[0], ""]
        if not s.ranking or not s.ranking.issues:
            return "\n".join(lines + ["None."])
        for i in s.ranking.issues:
            lines.append(f"- **{i.id}** (severity {i.severity:.1f}) {i.summary}" + (f" — cells: {', '.join(i.subjects[:6])}" if i.subjects else ""))
        return "\n".join(lines)
