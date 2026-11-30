"""Both loops side by side on one repository.

    result = asyncio.run(run_map(llm, repo_context, "runs", MapConfig.load(), changed=changed_blocks))

    runs/<id>/columns/    the column loop's own run directory (llm.jsonl, notes.md, components/, final/ ...)
    runs/<id>/rows/       the row loop's own run directory (llm.jsonl, notes.md, rows/, final_rows/ ...)
    runs/<id>/grid.json   rows x columns, block counts per cell (mapper/grid.py)
    runs/<id>/map.json    the machine-readable summary; summary.txt is the same in words

Isolation: the index is only read (``RepoContext``'s lazily built tables are filled before either loop starts, so the two loops never
race to build them), each loop gets its own ``Run`` directory and its own view of the client (``ScopedLLM``: one shared concurrency cap,
a separate call log), and the only things the two share are the client and the budget root.

Budgets: a root ``Budget`` carries the combined cap (``MapConfig.max_cost`` / ``max_tokens``); each loop runs under a child of it with
its own limits. A child's spending is charged to the root, and ``Budget.exhausted`` looks at every ancestor, so when the two loops
together reach the cap both stop at their next check (a model call that is already running still finishes).
"""
from __future__ import annotations

import asyncio
import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from column.fix import FixConfig
from column.run import ColumnResult, run_column
from column.survey import SurveyConfig
from harness import Budget, CallLog, Run, ScopedLLM
from rows import RowConfig, RowLoop
from rows.loop import RowResult

from .config import MapConfig
from .grid import build_grid, component_records, row_records


@dataclass
class MapResult:
    id: str
    dir: Path
    cfg: MapConfig
    root: Budget
    budgets: dict[str, Budget]
    logs: dict[str, CallLog]
    columns: ColumnResult | None = None
    rows: RowResult | None = None
    errors: dict[str, dict] = field(default_factory=dict)       # loop -> {"error", "traceback"}
    seconds: dict[str, float] = field(default_factory=dict)
    grid: dict | None = None
    summary: dict = field(default_factory=dict)
    index: dict | None = None
    row_loop: Any = None

    def report(self) -> str:
        return report(self)


def warm(repo) -> None:
    """Fill every lazily built table of the RepoContext, so the loops only ever read it."""
    for table in (repo.blocks, repo.folders, repo.entries, repo._all_paths()):
        len(table)


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


async def _timed(name: str, coro, out: MapResult):
    t0 = time.perf_counter()
    try:
        return await coro
    except Exception as e:                                          # one loop failing must not take the other down
        out.errors[name] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        return None
    finally:
        out.seconds[name] = round(time.perf_counter() - t0, 3)


async def run_map(llm, repo, root: str | Path, cfg: MapConfig | None = None, *, changed=(), survey_cfg: SurveyConfig | None = None,
                  fix_cfg: FixConfig | None = None, row_cfg: RowConfig | None = None, row_triggers=None, run_id: str | None = None,
                  index: dict | None = None, repo_info: dict | None = None) -> MapResult:
    cfg = cfg or MapConfig()
    rid = run_id or new_id()
    base = Path(root) / rid
    base.mkdir(parents=True, exist_ok=True)
    warm(repo)
    budget = Budget(cost=cfg.max_cost, tokens=cfg.max_tokens, label="map")
    budgets = {"columns": budget.child(label="columns", **cfg.columns), "rows": budget.child(label="rows", **cfg.rows)}
    runs = {"columns": Run(root, f"{rid}/columns"), "rows": Run(root, f"{rid}/rows")}
    logs = {k: CallLog(r.llm_log, r.id) for k, r in runs.items()}
    views = {k: ScopedLLM(llm, logs[k]) for k in runs}
    res = MapResult(rid, base, cfg, budget, budgets, logs, index=index)
    t0 = time.perf_counter()

    async def rows_loop():
        res.row_loop = RowLoop(views["rows"], repo, runs["rows"], row_cfg, budget=budgets["rows"], changed=changed, triggers=row_triggers)
        return await res.row_loop.run()

    cols, rows = await asyncio.gather(
        _timed("columns", run_column(views["columns"], repo, runs["columns"], survey_cfg, fix_cfg, budgets["columns"]), res),
        _timed("rows", rows_loop(), res))
    res.seconds["both"] = round(time.perf_counter() - t0, 3)
    res.columns, res.rows = cols, rows
    finish(res, repo, changed, repo_info)
    return res


# ---- grid, summary ---------------------------------------------------------------------------------------------------------------
def _column_session(res: MapResult):
    return res.columns.survey_obj.session if res.columns else None


def finish(res: MapResult, repo, changed, repo_info: dict | None) -> None:
    cs = _column_session(res)
    rs = res.rows.session if res.rows else None
    meta = {"run": res.id, **(repo_info or {}), "columns_status": _status(res, "columns"), "rows_status": _status(res, "rows"),
            "complete": {"columns": _complete(res, "columns"), "rows": _complete(res, "rows")}}
    if cs is not None and cs.model is not None and rs is not None:
        res.grid = build_grid(row_records(rs), component_records(cs.model), cs.block_map(), changed, meta)
    else:                                                          # keep whatever exists: the HLD phase can see which half is missing
        res.grid = build_grid(row_records(rs) if rs is not None else [], component_records(cs.model) if cs is not None else [],
                              cs.block_map() if cs is not None else {}, changed, meta)
    res.summary = summarize(res, cs, rs)
    (res.dir / "grid.json").write_text(json.dumps(res.grid, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    (res.dir / "map.json").write_text(json.dumps(res.summary, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf8")
    (res.dir / "summary.txt").write_text(report(res) + "\n", encoding="utf8")


def _status(res: MapResult, loop: str) -> str:
    if loop in res.errors:
        return "error"
    if loop == "columns":
        r = res.columns
        return "not run" if r is None else (r.fix.status if r.fix else r.survey.status)
    r = res.rows
    return "not run" if r is None else r.status


def _complete(res: MapResult, loop: str) -> bool:
    if loop == "columns":
        r = res.columns
        return bool(r and r.fix and r.fix.complete)
    return bool(res.rows and res.rows.complete)


def _stopped_by(res: MapResult, loop: str) -> str | None:
    """Which limit ended a loop that stopped on budget: the combined cap, or the loop's own limit (config/map.yaml), whichever is tighter.
    (A loop also stops early when its next prompt alone would not fit in what is left; that counts against the same limit.)"""
    status = _status(res, loop)
    if not status.startswith("budget:"):
        return None
    dim = status.split(":", 1)[1]
    own = getattr(res.cfg, loop).get(dim)
    shared = res.root.remaining(dim)
    if own is None or shared is None:
        return "combined cap" if shared is not None else "own budget"
    return "own budget" if own - res.budgets[loop].used[dim] < shared else "combined cap"


def _tier_table(records: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in records:
        t = out.setdefault(r["tier"], {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0})
        t["calls"] += 1
        t["tokens_in"] += r.get("tokens_in", 0)
        t["tokens_out"] += r.get("tokens_out", 0)
        t["cost"] = round(t["cost"] + r.get("cost", 0.0), 6)
    return dict(sorted(out.items()))


def _issues(session, top: int = 5) -> dict:
    if session is None:
        return {"open": None}
    result = session.result if hasattr(session, "result") else session.check
    if result is None:
        return {"open": None}
    ranking = result.ranking
    issues = list(ranking.issues)
    return {"open": len(issues), "total_severity": round(sum(i.severity for i in issues), 6),
            "top": [i.line() for i in issues[:top]], "accepted": len(ranking.accepted)}


def summarize(res: MapResult, cs, rs) -> dict:
    loops = {}
    for k in ("columns", "rows"):
        recs = res.logs[k].records
        tot = res.logs[k].totals()
        b = res.budgets[k]
        loops[k] = {"status": _status(res, k), "complete": _complete(res, k), "stopped_by": _stopped_by(res, k), "seconds": res.seconds.get(k),
                    "calls": tot["calls"], "tokens_in": tot["tokens_in"], "tokens_out": tot["tokens_out"], "cost": tot["cost"],
                    "budget": b.snapshot(), "by_tier": _tier_table(recs), "errors": sum(1 for r in recs if not r.get("ok", True))}
        if k in res.errors:
            loops[k]["error"] = res.errors[k]["error"]
        else:                                                      # the harness turns a failed model call into status "error": say why
            r = res.columns.fix or res.columns.survey if k == "columns" and res.columns else res.rows
            reason = getattr(getattr(r, "loop", None), "error", None) if loops[k]["status"] == "error" else None
            if reason:
                loops[k]["error"] = reason
        failed = sorted({r["error"][:200] for r in recs if not r.get("ok", True)})
        if failed:
            loops[k]["call_errors"] = failed
    both = res.logs["columns"].records + res.logs["rows"].records
    spent = round(sum(r.get("cost", 0.0) for r in both), 6)
    cap = {"max_cost": res.cfg.max_cost, "max_tokens": res.cfg.max_tokens, "spent_cost": spent,
           "spent_tokens": res.root.used["tokens"], "budget_cost": round(res.root.used["cost"], 6),
           "reached": res.root.exhausted() or next((st.split(":", 1)[1] for k in loops if loops[k]["stopped_by"] == "combined cap"
                                                   for st in [loops[k]["status"]]), None), "ledger_matches_log": abs(res.root.used["cost"] - spent) < 1e-6}
    comps = []
    if cs is not None and cs.model is not None:
        counts = cs.applied.counts() if cs.applied is not None else {"components": {}}
        comps = [{"id": c.id, "name": c.name, "kind": c.kind, "blocks": counts["components"].get(c.id, 0), "description": c.description}
                 for c in cs.model.components]
    rows = []
    if rs is not None:
        for r in rs.model.rows:
            rows.append({"id": r.id, "name": r.name, "type": r.type, "triggers": len(r.triggers),
                         "blocks": len(rs.index.row(r)) if r.type in ("capability", "system") else len(r.blocks), "description": r.description})
    return {"run": res.id, "dir": str(res.dir), "index": res.index, "cap": cap, "loops": loops, "by_tier": _tier_table(both),
            "components": comps,
            "column_blocks": ({k: v for k, v in cs.applied.counts().items() if k != "components"} if cs is not None and cs.applied is not None else None),
            "rows": rows, "remaining_issues": {"columns": _issues(cs), "rows": _issues(rs)},
            "grid": {"path": str(res.dir / "grid.json"), **(res.grid["totals"] if res.grid else {})},
            "errors": {k: v["error"] for k, v in res.errors.items()}, "seconds": res.seconds}


def _money(x) -> str:
    return f"${x:.4f}"


def report(res: MapResult) -> str:
    s = res.summary or summarize(res, _column_session(res), res.rows.session if res.rows else None)
    cap = s["cap"]
    out = [f"map run {s['run']}  ({s['dir']})"]
    if s.get("index"):
        i = s["index"]
        out.append(f"index: {i.get('blocks')} blocks, {i.get('edges')} edges, {i.get('triggers')} triggers; "
                   f"{i.get('files_from_cache')} files from cache, {i.get('files_reparsed')} reparsed; edges {'reused' if i.get('edges_reused') else 'rebuilt'}; "
                   f"{i.get('changed_blocks')} changed blocks; {i.get('seconds')}s")
    out.append(f"cost ${cap['spent_cost']:.4f} of the combined cap " + ("(no cap)" if cap["max_cost"] is None else f"${cap['max_cost']:.2f}")
               + (f"; CAP REACHED ({cap['reached']})" if cap["reached"] else "") + ("" if cap["ledger_matches_log"] else
                  f"; NOTE: the budget ledger (${cap['budget_cost']:.4f}) differs from the call log"))
    for k in ("columns", "rows"):
        l = s["loops"][k]
        stop = f" (stopped by {l['stopped_by']})" if l["stopped_by"] else ""
        out.append(f"{k}: {l['status']}{stop}, complete={l['complete']}; {l['calls']} calls, {l['tokens_in']} in / {l['tokens_out']} out tokens, "
                   f"{_money(l['cost'])}; {l['seconds']}s; {l['errors']} failed calls" + (f"; ERROR {l['error'][:120]}" if "error" in l else ""))
        out += [f"    {t}: {v['calls']} calls, {v['tokens_in']} in / {v['tokens_out']} out, {_money(v['cost'])}" for t, v in l["by_tier"].items()]
    out.append("cost per tier (both loops): " + ", ".join(f"{t} {v['calls']} calls {_money(v['cost'])}" for t, v in s["by_tier"].items()))
    out.append(f"components ({len(s['components'])}):")
    out += [f"  {c['id']} ({c['kind']}, {c['blocks']} blocks): {c['name']} - {c['description']}" for c in s["components"]]
    if s.get("column_blocks"):
        cb = s["column_blocks"]
        out.append(f"  blocks: {cb['blocks']} (unmapped {cb['unmapped']}, conflict {cb['conflict']})")
    out.append(f"rows ({len(s['rows'])}):")
    out += [f"  {r['id']} ({r['type']}, {r['triggers']} triggers, {r['blocks']} blocks): {r['name']} - {r['description']}" for r in s["rows"]]
    for k in ("columns", "rows"):
        ri = s["remaining_issues"][k]
        if ri["open"] is None:
            out.append(f"remaining issues, {k}: n/a")
            continue
        out.append(f"remaining issues, {k}: {ri['open']} open (total severity {ri['total_severity']}), {ri['accepted']} accepted")
        out += [f"    {line}" for line in ri["top"]]
    g = s["grid"]
    if res.grid:
        out.append(f"grid: {len(res.grid['rows'])} rows x {len(res.grid['columns'])} columns, {g.get('cells_nonzero', 0)} non-zero cells; "
                   f"{g.get('in_a_row', 0)}/{g.get('blocks', 0)} blocks in some row, {g.get('in_several_rows', 0)} in several; -> {g['path']}")
    for k in ("columns", "rows"):
        e = s["loops"][k].get("error") or s["errors"].get(k)
        if e:
            out.append(f"ERROR in {k}: {e}")
        out += [f"  failed call in {k}: {c}" for c in s["loops"][k].get("call_errors", [])]
    return "\n".join(out)
