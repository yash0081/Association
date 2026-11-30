"""Phase 23: label the code sections of the blocks that belong to more than one cell.

    res = asyncio.run(run_sections(llm, inputs_from_run(run_dir, index_dir, repo), SectionsConfig(), out_dir=run_dir, budget=budget))
    # res.blocks  ->  <out_dir>/sections.json, sections_report.txt

Per block: level 0 (keep whole?) -> level 1 (sections by chunks, pure code) -> level 2 (cheap tier on the UNKNOWN sections of the blocks ranked
highest by value, until the budget is gone) -> the default for what is still unknown, the column split and the merge.

Output per block: sections ``{start, end, rows, column, cells, evidence, method}`` with method ``level1 | llm | default``. A block kept whole is
one section with ``skipped`` and the reason in the block record.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import SectionsConfig
from .label import BlockFacts, block_facts, cells_of, finalize, label_block, skip_reason
from .llm import label_unknowns, value_of
from .model import Sec, SectionsInput
from .syntax import Syntax

SECTIONS_VERSION = 1


@dataclass
class BlockResult:
    block: str
    file: str
    start: int
    end: int
    column: str
    rows: list[str]
    home: str
    skipped: str | None
    examined: int
    sections: list[dict]
    unknown: int = 0                            # UNKNOWN sections after level 1
    llm: dict | None = None
    value: int = 0

    def to_json(self) -> dict:
        d = {"block": self.block, "file": self.file, "start": self.start, "end": self.end, "column": self.column, "rows": self.rows,
             "home": self.home, "skipped": self.skipped, "chunks_examined": self.examined, "unknown_after_level1": self.unknown,
             "sections": self.sections}
        if self.llm is not None:
            d["llm"] = self.llm
            d["value"] = self.value
        return d


@dataclass
class SectionsResult:
    blocks: dict[str, BlockResult]
    stats: dict
    out_dir: Path | None = None

    def to_json(self) -> dict:
        return {"version": SECTIONS_VERSION, "stats": self.stats, "blocks": [self.blocks[b].to_json() for b in sorted(self.blocks)]}


def _section_json(f: BlockFacts, s: Sec, inp: SectionsInput) -> dict:
    rows = [r for r in f.ctx.rows if r in (s.rows or ())]
    return {"start": s.start, "end": s.end, "rows": rows, "all_rows": len(rows) == len(f.ctx.rows), "column": s.column or f.ctx.column,
            "cells": cells_of(f, s, inp.doc_cells), "method": s.method, "evidence": s.evidence, **({"condition": s.cond} if s.cond else {})}


async def run_sections(llm, inp: SectionsInput, cfg: SectionsConfig | None = None, out_dir=None, budget=None, prompt_dir=None) -> SectionsResult:
    cfg = cfg or SectionsConfig()
    syn = Syntax(inp.text)
    facts: dict[str, BlockFacts] = {}
    secs: dict[str, list[Sec]] = {}
    results: dict[str, BlockResult] = {}
    stats = {"blocks": len(inp.blocks), "skipped": 0, "labeled": 0, "chunks_examined": 0, "unknown_after_level1": 0, "sections": 0,
             "llm": {"blocks_asked": 0, "calls": 0, "tool_calls": 0, "resolved": 0, "rejected": 0, "failed": 0, "not_reached_by_budget": 0}}

    for bid in sorted(inp.blocks):
        ctx = inp.blocks[bid]
        f = facts[bid] = block_facts(ctx, inp, syn)
        why = skip_reason(f, cfg)
        res = results[bid] = BlockResult(bid, ctx.file, ctx.start, ctx.end, ctx.column, list(ctx.rows), ctx.home, why, 0, [])
        if why:
            stats["skipped"] += 1
            secs[bid] = [Sec(ctx.start, ctx.end, f.all_rows, "default", why, scope=f.all_rows)]
            continue
        s, n = label_block(f, inp, syn, cfg)
        secs[bid], res.examined = s, n
        res.unknown = sum(1 for x in s if x.rows is None)
        stats["labeled"] += 1
        stats["chunks_examined"] += n
        stats["unknown_after_level1"] += res.unknown

    if cfg.use_llm and llm is not None:
        todo = [(value_of(facts[b], secs[b]), b) for b in secs if results[b].skipped is None and results[b].unknown]
        todo.sort(key=lambda t: (-t[0], t[1]))
        for i, (val, bid) in enumerate(todo):
            if budget is not None and budget.exhausted():
                stats["llm"]["not_reached_by_budget"] = len(todo) - i
                break
            out = await label_unknowns(llm, facts[bid], secs[bid], inp, cfg, budget, prompt_dir)
            st = stats["llm"]
            st["blocks_asked"] += 1
            st["calls"] += out.calls
            st["tool_calls"] += out.tool_calls
            st["resolved"] += len(out.updates)
            st["rejected"] += len(out.rejected)
            st["failed"] += 1 if out.note else 0
            secs[bid] = [out.updates.get((s.start, s.end), s) if s.rows is None else s for s in secs[bid]]
            results[bid].value = val
            results[bid].llm = {"calls": out.calls, "tool_calls": out.tool_calls, "resolved": len(out.updates), "rejected": out.rejected,
                                **({"note": out.note} if out.note else {})}

    for bid, res in results.items():
        f = facts[bid]
        done = secs[bid] if res.skipped else finalize(f, secs[bid], inp)
        res.sections = [_section_json(f, s, inp) for s in done]
        if res.skipped:
            res.sections[0]["cells"] = list(f.ctx.cells)
        stats["sections"] += len(res.sections)
    out = SectionsResult(results, stats)
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        out.out_dir = d
        (d / "sections.json").write_text(json.dumps(out.to_json(), indent=1, ensure_ascii=False) + "\n", encoding="utf8")
        (d / "sections_report.txt").write_text(report_text(out) + "\n", encoding="utf8")
    return out


def report_text(res: SectionsResult) -> str:
    s, m = res.stats, res.stats["llm"]
    out = [f"sections: {s['blocks']} multi-cell blocks: {s['skipped']} kept whole, {s['labeled']} labeled ({s['chunks_examined']} chunks examined, "
           f"{s['sections']} sections in all, {s['unknown_after_level1']} unknown after level 1)",
           f"  llm: {m['blocks_asked']} blocks asked, {m['calls']} calls, {m['tool_calls']} tool calls, {m['resolved']} sections decided, "
           f"{m['rejected']} answers rejected, {m['failed']} failed, {m['not_reached_by_budget']} blocks left by the budget"]
    for b in sorted(res.blocks):
        r = res.blocks[b]
        out.append(f"  {b}: " + (f"kept whole ({r.skipped})" if r.skipped else f"{len(r.sections)} sections, {r.examined} chunks"))
        if not r.skipped:
            for x in r.sections:
                out.append(f"    {x['start']}-{x['end']}  {x['method']:<7} rows {','.join(x['rows']) if not x['all_rows'] else 'all'}  column {x['column']}  {x['evidence'][:90]}")
    return "\n".join(out)
