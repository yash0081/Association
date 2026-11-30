"""python -m rows <repo> [--base REF] [--head REF] [--index-out DIR] [--runs DIR] [--max-cost USD]

Indexes <repo> (the trigger-card agent is the mock one: no model calls there), then runs the row-finding loop (first pass on the cheap
tier, main loop on the strong tier) with the real client (AI_GATEWAY_API_KEY in the environment or .env; models per config/models.yaml)
under a hard cost cap, and prints the report."""
from __future__ import annotations

import argparse
import asyncio
import sys

from cards import MockAgent
from harness import Budget, ModelConfig, GatewayClient, RepoContext, Run
from harness.llm import LLMError
from pipeline import PipelineConfig, run_index

from .config import RowConfig
from .loop import RowLoop, RowResult


def report(res: RowResult, llm, loop: RowLoop) -> str:
    s, tot = res.session, llm.log.totals()
    by_agent: dict[str, dict] = {}
    for rec in llm.log.records:
        k = rec["agent"].split("#")[0]
        d = by_agent.setdefault(k, {"calls": 0, "tokens": 0, "cost": 0.0})
        d["calls"] += 1
        d["tokens"] += rec.get("tokens_in", 0) + rec.get("tokens_out", 0)
        d["cost"] += rec.get("cost", 0.0)
    fp = res.first_pass
    out = [f"run {loop.run_record.id}  repo blocks {loop.total_blocks}  triggers {len(s.triggers)}  trigger groups {len(s.groups)}",
           "first pass: " + (f"{fp.batches} batches, {len(fp.applied)} groups applied, {len(fp.deferred)} deferred to the main agent, {len(fp.missing)} missing, "
                              f"{len(fp.errors)} errors" if fp else "not needed"),
           f"main loop: {res.status} after {res.state.step} steps; complete={res.complete}",
           f"calls {tot['calls']}  tokens in {tot['tokens_in']} out {tot['tokens_out']}  cost ${tot['cost']:.4f}"]
    out += [f"  {k}: {v['calls']} calls, {v['tokens']} tokens, ${v['cost']:.4f}" for k, v in sorted(by_agent.items())]
    if fp and fp.errors:
        out += [f"  first-pass error: {e}" for e in fp.errors]
    out.append(f"final: {s.status_line()} (total severity {s.severity():.1f}); model v{s.version}")
    for r in s.model.rows:
        if r.type in ("capability", "system"):
            out.append(f"  {r.id} ({r.type}, {len(r.triggers)} triggers, trace {len(s.index.row(r))} blocks): {r.name} - {r.description}")
        else:
            out.append(f"  {r.id} ({r.type}): {len(r.blocks)} blocks")
    for b, m in sorted(s.marks.items()):
        out.append(f"  shared {b} -> {m['kind']}: {m['reason']}")
    for b, why in sorted(s.reviewed.items()):
        out.append(f"  reviewed, not shared {b}: {why}")
    if s.unassigned():
        out.append(f"  unassigned: {', '.join(s.unassigned())}")
    out += [f"  open: {i.line()}" for i in s.check.ranking.issues[:15]]
    out += [f"  accepted {x['id']}: {x['reason']}  [{x['summary']}]" for x in loop.accepted_issues()]
    out.append(f"outputs: {res.out_dir}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rows")
    ap.add_argument("repo")
    ap.add_argument("--base", default="HEAD", help="old side for the indexing run (default HEAD)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--index-out", default="./index-out")
    ap.add_argument("--runs", default="./runs")
    ap.add_argument("--max-cost", type=float, default=3.0, help="hard cap on the whole run in USD (default 3)")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="override the main loop's step budget (default: RowConfig.budget)")
    a = ap.parse_args(argv)
    cap: dict = {}
    run_index(a.repo, a.index_out, PipelineConfig(base=a.base, head=a.head), agent=MockAgent(), capture=cap)
    repo = RepoContext.from_capture(cap, a.repo)
    try:
        llm = GatewayClient(ModelConfig.load())
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cfg = RowConfig()
    if a.steps is not None:
        cfg.budget = {**cfg.budget, "steps": a.steps}
    loop = RowLoop(llm, repo, Run(a.runs), cfg, budget=Budget(cost=a.max_cost, tokens=a.max_tokens))
    res = asyncio.run(loop.run())
    print(report(res, llm, loop))
    return 0


if __name__ == "__main__":
    sys.exit(main())
