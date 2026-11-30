"""python -m column <repo> [--base REF] [--head REF] [--index-out DIR] [--runs DIR] [--max-cost USD] [--no-fix]

Indexes <repo> (Phase 1-13, the trigger-card agent is the mock one: no model calls there), then runs Phase A and Phase B with the real
client (AI_GATEWAY_API_KEY in the environment or .env; models per config/models.yaml) under a hard cost cap, and prints the report."""
from __future__ import annotations

import argparse
import asyncio
import sys

from cards import MockAgent
from harness import Budget, ModelConfig, GatewayClient, RepoContext, Run
from harness.llm import LLMError
from pipeline import PipelineConfig, run_index

from .fix import FixConfig
from .run import report, run_column
from .survey import SurveyConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="column")
    ap.add_argument("repo")
    ap.add_argument("--base", default="HEAD", help="old side for the indexing run (no diff is used by the column loop; default HEAD)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--index-out", default="./index-out")
    ap.add_argument("--runs", default="./runs")
    ap.add_argument("--max-cost", type=float, default=3.0, help="hard cap on the whole run in USD (default 3)")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--phase-a-steps", type=int, default=None, help="override the step budget of Phase A (default: SurveyConfig.budget)")
    ap.add_argument("--phase-b-steps", type=int, default=None, help="override the step budget of Phase B (default: FixConfig.budget)")
    ap.add_argument("--no-fix", action="store_true", help="stop after Phase A")
    a = ap.parse_args(argv)
    cap: dict = {}
    run_index(a.repo, a.index_out, PipelineConfig(base=a.base, head=a.head), agent=MockAgent(), capture=cap)
    repo = RepoContext.from_capture(cap, a.repo)
    try:
        llm = GatewayClient(ModelConfig.load())
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    run = Run(a.runs)
    scfg, fcfg = SurveyConfig(), FixConfig()                                       # the harness budgets as configured; flags only override steps
    if a.phase_a_steps is not None:
        scfg.budget = {**scfg.budget, "steps": a.phase_a_steps}
    if a.phase_b_steps is not None:
        fcfg.budget = {**fcfg.budget, "steps": a.phase_b_steps}
    res = asyncio.run(run_column(llm, repo, run, scfg, fcfg, Budget(cost=a.max_cost, tokens=a.max_tokens), fix=not a.no_fix))
    print(report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
