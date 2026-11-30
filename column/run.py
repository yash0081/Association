"""Phase A then Phase B on one repository: the end-to-end run behind ``python -m column``."""
from __future__ import annotations

from dataclasses import dataclass

from harness import Budget
from harness.llm import LLMBase

from .fix import Fix, FixConfig, FixResult
from .survey import Survey, SurveyConfig, SurveyResult


@dataclass
class ColumnResult:
    survey: SurveyResult
    fix: FixResult | None
    survey_obj: Survey
    llm: LLMBase

    def report(self) -> str:
        return report(self)


async def run_column(llm: LLMBase, repo, run, survey_cfg: SurveyConfig | None = None, fix_cfg: FixConfig | None = None,
                     budget: Budget | None = None, fix: bool = True) -> ColumnResult:
    s = Survey(llm, repo, run, survey_cfg, budget=budget)
    a = await s.run()
    b = None
    if fix and s.session.model is not None:
        b = await Fix(s, fix_cfg).run(prev=a.state)
    return ColumnResult(a, b, s, llm)


def report(r: ColumnResult) -> str:
    s, a, b = r.survey_obj, r.survey, r.fix
    sess = s.session
    tot = r.llm.log.totals()
    by_agent: dict[str, dict] = {}
    for rec in r.llm.log.records:
        k = "main (phase A+B)" if rec["agent"] == "main" else rec["agent"].split("#")[0]
        d = by_agent.setdefault(k, {"calls": 0, "tokens": 0, "cost": 0.0})
        d["calls"] += 1
        d["tokens"] += rec.get("tokens_in", 0) + rec.get("tokens_out", 0)
        d["cost"] += rec.get("cost", 0.0)
    out = [f"run {s.run_record.id}  repo blocks {s.total_blocks}  top-level folders {len(s.top_folders)}",
           f"Phase A: {a.status} after {a.state.step} main steps; conditions {a.conditions}",
           "Phase B: " + (f"{b.status} after {b.state.step} main steps; {len(b.actions)} actions, {len(b.accepted)} accepted" if b else "not run"),
           f"calls {tot['calls']}  tokens in {tot['tokens_in']} out {tot['tokens_out']}  cost ${tot['cost']:.4f}"]
    out += [f"  {k}: {v['calls']} calls, {v['tokens']} tokens, ${v['cost']:.4f}" for k, v in sorted(by_agent.items())]
    m = sess.model
    if m is not None and sess.applied is not None:
        counts = sess.applied.counts()
        out.append(f"final model v{m.version}: {len(m.components)} components, {len(m.rules)} rules, {len(m.mappings)} expected mappings; "
                   f"{counts['blocks'] - counts['unmapped'] - counts['conflict']}/{counts['blocks']} blocks mapped; {sess.result.abstraction['text']}")
        for c in m.components:
            out.append(f"  {c.id} ({c.kind}, {counts['components'].get(c.id, 0)} blocks): {c.name} - {c.description}")
        out.append("  expected: " + ", ".join(f"{x}->{y}" for x, y in m.mappings))
    if sess.result is not None:
        out.append(f"remaining: {sess.result.status_line()} (total severity {sess.severity():.1f})")
        out += [f"  {i.line()}" for i in sess.result.ranking.issues[:15]]
    if b:
        out += [f"accepted {x['id']}: {x['reason']}  [{x['summary']}]" for x in b.accepted]
        out.append(f"outputs: {b.out_dir}")
    return "\n".join(out)
