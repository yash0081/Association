"""python -m pipeline index <repo> --base <ref> --head <ref> [--out DIR] [--cache DIR] [--agent mock|gateway]"""
from __future__ import annotations

import argparse
import json
import sys

from cards import AgentConfig, AgentError

from changes import gitio

from . import PipelineConfig, run_index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ix = sub.add_parser("index", help="run every stage on <repo> and write JSON outputs")
    ix.add_argument("repo")
    ix.add_argument("--base", required=True, help="old side (commit/branch/tag)")
    ix.add_argument("--head", default="HEAD", help="new side (default HEAD)")
    ix.add_argument("--out", default="./index-out", help="output directory (default ./index-out)")
    ix.add_argument("--cache", help="cache directory (default <out>/.cache)")
    ix.add_argument("--agent", choices=("mock", "gateway"), default="mock",
                    help="trigger-card agent; mock labels by rule of thumb (default), gateway needs AI_GATEWAY_API_KEY")
    ix.add_argument("--model", help="gateway model (or ASSOC_LLM_MODEL); never defaulted")
    ix.add_argument("--no-graphify-cache", action="store_true", help="run Graphify's per-file pass for every file")
    ix.add_argument("--json", action="store_true", help="print summary.json instead of the short text")
    a = ap.parse_args(argv)
    cfg = PipelineConfig(base=a.base, head=a.head, agent=AgentConfig(backend=a.agent, model=a.model),
                         graphify_cache=not a.no_graphify_cache)
    try:
        summary = run_index(a.repo, a.out, cfg, a.cache)
    except (AgentError, gitio.GitError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(summary, indent=1, sort_keys=True))
        return 0
    c, st = summary["counts"], summary["stages"]
    print(f"indexed {summary['files']['indexed']} files ({summary['files']['changed_in_pr']} changed in the PR, "
          f"{summary['files']['changed_blocks']} changed blocks) in {summary['total_seconds']}s -> {a.out}")
    print(f"  blocks {c['blocks']}  edges {c['edges']}  hubs {c['hubs']}  manifest targets {c['manifest_targets']}  "
          f"triggers {sum(c['triggers_by_level'].values())}  candidates {c['candidates']} in {c['groups']} groups  "
          f"confirmed {c['confirmed_by_agent']}  reach blocks {c['reach_blocks']}")
    print("  " + "  ".join(f"{n} {v['seconds']}s" for n, v in st.items()))
    inc = summary["incremental"]
    print(f"  reparsed {len(inc['files_reparsed'])}  edges {'reused' if inc['edges_reused'] else 'rebuilt'}  "
          f"agent calls {inc['agent_calls']}  label cache hits {inc['label_cache_hits']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
