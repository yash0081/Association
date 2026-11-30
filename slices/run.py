"""Phase 24: decide which multi-cell blocks to slice and build the progressive reveal.

    res = run_slices(inputs_from_run(run_dir, index_dir, repo), SlicesConfig(), out_dir=run_dir)
    # res.blocks  ->  <out_dir>/slices.json (sliced blocks), annotations.json (the others), slices_report.txt

Decision, rank then budget:
  value  = the lines revealed outside the home cell (a changed line counts twice)
  cost   = 1 for a pure-code cut, + ``llm_call_cost`` per model call phase 23 needed for the block
  A block whose value is below ``min_value`` lines or below ``min_share`` of its lines is annotated. The others are ranked by value / cost and
  sliced in that order until ``budget`` (total cost) is gone; the rest is annotated as over budget. A block whose slices cannot be built or fail a
  check (see build.py) is annotated with the reason and costs nothing. Pure code: no model call.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sections.syntax import Syntax

from .annotate import annotate
from .build import cell_views, plan_block, valuation
from .config import SlicesConfig
from .model import Reveal, SlicesInput

SLICES_VERSION = 1


@dataclass
class BlockOut:
    block: str
    file: str
    start: int
    end: int
    home: str
    cells: list[str]
    value: float
    lines_outside_home: int
    cost: float
    rank: int | None
    decision: str                               # sliced | annotated
    reason_code: str | None = None              # kept_whole | small_value | small_share | over_budget | unsliceable
    reason: str | None = None
    reveals: list[Reveal] = field(default_factory=list)
    views: dict[str, list[dict]] = field(default_factory=dict)
    annotation: dict | None = None

    def head(self) -> dict:
        return {"block": self.block, "file": self.file, "start": self.start, "end": self.end, "home": self.home, "cells": self.cells,
                "value": self.value, "lines_outside_home": self.lines_outside_home, "cost": self.cost, "rank": self.rank}

    def to_json(self) -> dict:
        if self.decision == "sliced":
            return {**self.head(), "reveals": [{"id": r.id, "start": r.start, "end": r.end, "lines": r.lines, "cell": r.cell, "needed_in": list(r.needed_in),
                                                "merged_small": r.merged_small, "sections": r.sections, "context": r.context} for r in self.reveals],
                    "cells_view": self.views}
        return {**self.head(), "reason_code": self.reason_code, "reason": self.reason, **(self.annotation or {})}


@dataclass
class SlicesResult:
    blocks: dict[str, BlockOut]
    stats: dict
    out_dir: Path | None = None

    def sliced(self) -> list[BlockOut]:
        return [self.blocks[b] for b in sorted(self.blocks) if self.blocks[b].decision == "sliced"]

    def annotated(self) -> list[BlockOut]:
        return [self.blocks[b] for b in sorted(self.blocks) if self.blocks[b].decision == "annotated"]


def run_slices(inp: SlicesInput, cfg: SlicesConfig | None = None, out_dir=None, force: dict[str, str] | None = None) -> SlicesResult:
    """``force``: block -> "slice" (try to slice it whatever its value, outside the budget) or "annotate" (annotate it): the correction loop's ``reslice``."""
    cfg = cfg or SlicesConfig()
    force = force or {}
    syn = Syntax(inp.text)
    out: dict[str, BlockOut] = {}
    candidates: list[tuple[float, float, str]] = []
    for bid in sorted(inp.blocks):
        b = inp.blocks[bid]
        value, raw = valuation(b, inp)
        cost = 1 + cfg.llm_call_cost * b.llm_calls
        out[bid] = BlockOut(bid, b.file, b.start, b.end, b.home, list(b.cells), value, raw, cost, None, "annotated")
        if force.get(bid) == "annotate":
            reason = ("forced", "annotated on request")
        elif force.get(bid) == "slice":
            candidates.append((float("inf"), value, bid))
            continue
        elif b.kept_whole:
            reason = ("kept_whole", f"phase 23 kept the block whole ({b.kept_whole})")
        elif value < cfg.min_value:
            reason = ("small_value", f"value {value:g} is below {cfg.min_value:g} lines")
        elif value < cfg.min_share * b.lines:
            reason = ("small_share", f"value {value:g} is below {cfg.min_share:.0%} of the block's {b.lines} lines")
        else:
            candidates.append((value / cost, value, bid))
            continue
        out[bid].reason_code, out[bid].reason = reason
    candidates.sort(key=lambda t: (-t[0], -t[1], t[2]))
    spent, over = 0.0, False
    for rank, (_, _, bid) in enumerate(candidates, 1):
        o, b = out[bid], inp.blocks[bid]
        o.rank = rank
        if force.get(bid) != "slice" and (over or (cfg.budget is not None and spent + o.cost > cfg.budget)):
            over = True
            o.reason_code, o.reason = "over_budget", f"cost {o.cost:g} does not fit in the budget ({spent:g} of {cfg.budget:g} spent)"
            continue
        reveals, why = plan_block(b, inp, cfg, syn)
        if reveals is None:
            o.reason_code, o.reason = "unsliceable", why
            continue
        spent += o.cost
        o.decision, o.reveals, o.views = "sliced", reveals, cell_views(b, reveals, inp)
    for bid, o in out.items():
        if o.decision == "annotated":
            o.annotation = annotate(inp.blocks[bid], o.reason or "", inp)
    reasons: dict[str, int] = {}
    for o in out.values():
        if o.reason_code:
            reasons[o.reason_code] = reasons.get(o.reason_code, 0) + 1
    stats = {"blocks": len(out), "sliced": sum(1 for o in out.values() if o.decision == "sliced"),
             "annotated": sum(1 for o in out.values() if o.decision == "annotated"), "annotated_by": dict(sorted(reasons.items())),
             "reveals": sum(len(o.reveals) for o in out.values()), "context_blocks": sum(len(c["names"]) for o in out.values() for r in o.reveals for c in r.context),
             "cost_spent": spent, "budget": cfg.budget, "candidates": len(candidates),
             "lines_revealed_outside_home": sum(o.lines_outside_home for o in out.values() if o.decision == "sliced")}
    res = SlicesResult(out, stats)
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        res.out_dir = d
        (d / "slices.json").write_text(json.dumps({"version": SLICES_VERSION, "stats": stats, "blocks": [o.to_json() for o in res.sliced()]}, indent=1,
                                                  ensure_ascii=False) + "\n", encoding="utf8")
        (d / "annotations.json").write_text(json.dumps({"version": SLICES_VERSION, "blocks": [o.to_json() for o in res.annotated()]}, indent=1,
                                                       ensure_ascii=False) + "\n", encoding="utf8")
        (d / "slices_report.txt").write_text(report_text(res) + "\n", encoding="utf8")
    return res


def report_text(res: SlicesResult) -> str:
    s = res.stats
    out = [f"slices: {s['blocks']} multi-cell blocks: {s['sliced']} sliced ({s['reveals']} reveals, cost {s['cost_spent']:g}"
           + (f" of {s['budget']:g}" if s["budget"] is not None else "") + f"), {s['annotated']} annotated "
           + ", ".join(f"{k} {v}" for k, v in s["annotated_by"].items())]
    for o in res.sliced():
        out.append(f"  {o.block}: sliced, value {o.value:g}, rank {o.rank}")
        for r in o.reveals:
            out.append(f"    {r.start}-{r.end} revealed in {r.cell}" + (f" (+{len(r.context)} context)" if r.context else "") + (" [small, merged]" if r.merged_small else ""))
    for o in res.annotated():
        out.append(f"  {o.block}: annotated ({o.reason_code}: {o.reason})")
        for n in (o.annotation or {}).get("notes", []):
            out.append(f"    {n['text']}")
    return "\n".join(out)
