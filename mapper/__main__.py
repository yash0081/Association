"""python -m mapper <repo> --base <ref> --head <ref> [--index-out DIR] [--runs DIR] [--config FILE] [--max-cost USD] [--max-tokens N]

(or ``./map <repo> ...``). Index (incremental: files, edges and manifests unchanged since the last run in --index-out are reused), then
the column loop and the row loop in parallel under the budgets of config/map.yaml and one combined cap, then the summary and
``runs/<id>/grid.json``. The trigger-card agent of the index stage is the mock one: no model calls there."""
from __future__ import annotations

import argparse
import asyncio
import sys

from cards import MockAgent
from harness import ModelConfig, GatewayClient, RepoContext
from harness.llm import LLMError
from pipeline import PipelineConfig, run_index

from .config import MapConfig
from .run import run_map


def index_repo(repo: str, out: str, base: str, head: str) -> tuple[RepoContext, set[str], dict]:
    cap: dict = {}
    summary = run_index(repo, out, PipelineConfig(base=base, head=head), agent=MockAgent(), capture=cap)
    ch = cap["changes"]
    changed = {b for b in ({cb.new_id or (cb.id if cb.status != "deleted" else None) for cb in ch.blocks}) if b}
    st = summary["stages"]
    info = {"blocks": summary["counts"]["blocks"], "edges": summary["counts"]["edges"], "triggers": sum(summary["counts"]["triggers_by_level"].values()),
            "files_from_cache": st["parse"]["from_cache"], "files_reparsed": len(st["parse"]["reparsed"]),
            "edges_reused": st["edges"]["reused"], "manifests_reused": st["manifests"]["reused"], "changed_blocks": len(changed),
            "previous_run": summary["incremental"]["previous_run"], "seconds": summary["total_seconds"], "dir": out}
    return RepoContext.from_capture(cap, repo), changed, {**info, "base": summary["base"], "head": summary["head"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="map")
    ap.add_argument("repo")
    ap.add_argument("--base", default="HEAD", help="old side of the diff (default HEAD)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--index-out", default="./index-out", help="index output + cache directory, reused between runs")
    ap.add_argument("--runs", default="./runs")
    ap.add_argument("--config", default=None, help="budgets file (default config/map.yaml)")
    ap.add_argument("--max-cost", type=float, default=None, help="override the combined cap in USD")
    ap.add_argument("--max-tokens", type=int, default=None, help="override the combined token cap")
    a = ap.parse_args(argv)
    cfg = MapConfig.load(a.config)
    if a.max_cost is not None:
        cfg.max_cost = a.max_cost
    if a.max_tokens is not None:
        cfg.max_tokens = a.max_tokens
    try:
        llm = GatewayClient(ModelConfig.load())
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    repo, changed, info = index_repo(a.repo, a.index_out, a.base, a.head)
    res = asyncio.run(run_map(llm, repo, a.runs, cfg, changed=changed, index=info,
                              repo_info={"repo": a.repo, "base": info["base"], "head": info["head"]}))
    print(res.report())
    return 1 if res.errors else 0


if __name__ == "__main__":
    sys.exit(main())
