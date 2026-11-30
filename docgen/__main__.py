"""python -m docgen <repo> --base <ref> --head <ref> [--index-out DIR] [--runs DIR] [--cache DIR | --no-cache] [--out DIR] [--config FILE] [--map-config FILE]
                   [--max-cost USD] [--map-from RUN_DIR] [--rerun-check]

(or ``./doc <repo> ...``). Index (incremental) -> map -> HLD -> cells -> labels -> slices -> requirements -> correction -> render, then the summary: counts, cost,
time and cache hits per stage. The doc is ``runs/<id>/doc/doc.md`` and ``doc.json`` (copied to ``--out`` when given). With ``--rerun-check`` the whole thing runs a second
time on the stage cache and the two documents are compared byte for byte."""
from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

from harness import GatewayClient, ModelConfig
from harness.llm import LLMError
from mapper.__main__ import index_repo

from .config import DocConfig
from .pipeline import LLM_STAGES, run_doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doc")
    ap.add_argument("repo")
    ap.add_argument("--base", default="HEAD", help="old side of the diff (default HEAD)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--index-out", default="./index-out", help="index output + cache directory, reused between runs")
    ap.add_argument("--runs", default="./runs")
    ap.add_argument("--cache", default=None, help="stage cache directory (default <runs>/_cache)")
    ap.add_argument("--no-cache", action="store_true", help="run every stage, store nothing")
    ap.add_argument("--out", default=None, help="copy doc.md, doc.json and checks.json here")
    ap.add_argument("--config", default=None, help="budgets file (default config/doc.yaml)")
    ap.add_argument("--map-config", default=None, help="the map stage's budgets (default config/map.yaml)")
    ap.add_argument("--max-cost", type=float, default=None, help="override the cap for the whole run in USD")
    ap.add_argument("--map-from", default=None, help="a finished map run directory (runs/<id>) to use instead of running the map stage")
    ap.add_argument("--rerun-check", action="store_true", help="run again on the stage cache and compare the two documents")
    a = ap.parse_args(argv)
    cfg = DocConfig.load(a.config, a.map_config)
    if a.max_cost is not None:
        cfg.max_cost = a.max_cost
    try:
        llm = GatewayClient(ModelConfig.load())
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cache = None if a.no_cache else Path(a.cache or Path(a.runs) / "_cache")
    runs = {}

    def once() -> int:
        repo, changed, info = index_repo(a.repo, a.index_out, a.base, a.head)
        res = asyncio.run(run_doc(llm, repo, a.index_out, a.runs, cfg, info=info, changed=changed, repo_info={"repo": a.repo, "base": info["base"], "head": info["head"]},
                                  cache_dir=cache, map_from=a.map_from, progress=lambda m: print(m, file=sys.stderr, flush=True), index_seconds=info.get("seconds")))
        runs[len(runs)] = res
        print(res.report())
        return 0 if res.ok and all(c.get("ok", True) for c in res.checks.values()) else 1

    code = once()
    first = runs[0]
    if a.out and first.outputs:
        d = Path(a.out)
        d.mkdir(parents=True, exist_ok=True)
        for k in ("markdown", "json", "html", "checks"):
            if k in first.outputs:
                shutil.copy2(first.outputs[k], d / Path(first.outputs[k]).name)
    if a.rerun_check and cache is not None and first.ok:
        print("\n--- rerun on the cache ---")
        code = max(code, once())
        second = runs[1]
        same = {k: Path(first.outputs[k]).read_bytes() == Path(second.outputs[k]).read_bytes() for k in ("markdown", "json")}
        print(f"rerun check: doc.md identical {same['markdown']}, doc.json identical {same['json']}; rerun cost {second.cost():.4f}, "
              f"cache hits {sum(1 for s in second.stages if s.status == 'cached' and s.name in LLM_STAGES)}")
        if not all(same.values()):
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
