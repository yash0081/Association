"""The whole pipeline in one call: index (done by the caller, or cached) -> map -> HLD -> cells -> labels -> slices -> requirements -> correction -> render.

    res = asyncio.run(run_doc(llm, repo, index_dir, runs_root, DocConfig(), info=info, changed=changed, repo_info=...))
    print(res.report())

Every stage runs on its own ``ScopedLLM`` (own call log under ``runs/<id>/llm/<stage>.jsonl``), so cost, tokens and calls are the stage's own, and under its own
budget (``config/doc.yaml``), carved out of one cap for the run. A stage reads its inputs from the files of the stages before it, and writes its outputs to
``runs/<id>/`` (the correction loop to ``runs/<id>/correction/final_doc/``).

Cache. When a stage has finished OK its new files are copied to ``<cache>/<stage>/<key>/``; the key is a hash of the code version, the compared commits and the index,
the stage's settings, the models and prompts, and the key of the stage before. A rerun with the same inputs finds every key, copies the files back, calls no model
and spends nothing (``cached`` in the summary); change one input and that stage and all after it run again. The render stage always runs: it is pure code.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from cells import inputs_from_run as cells_inputs
from cells import run_cells
from docfix import DocFix, load_model
from harness import Budget, CallLog, Run, ScopedLLM
from hld import inputs_from_run as hld_inputs
from hld import run_hld
from mapper.run import _tier_table, run_map
from requirements import inputs_from_run as requirements_inputs
from requirements import run_requirements
from sections import inputs_from_run as sections_inputs
from sections import run_sections
from slices import inputs_from_run as slices_inputs
from slices import run_slices

from .checks import check_anchors, check_changed_lines, check_deterministic
from .config import DocConfig
from .html import render_html
from .load import render_input
from .render import render

DOC_VERSION = 1
STAGES = ("index", "map", "hld", "cells", "labels", "slices", "requirements", "correction", "render")
LLM_STAGES = ("map", "hld", "cells", "labels", "requirements", "correction")
PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


# ---- records -----------------------------------------------------------------------------------------------------------------------
@dataclass
class StageRecord:
    name: str
    status: str = "ok"                       # ok | cached | error | skipped
    seconds: float = 0.0
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    by_tier: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)         # what was reused: {"hit": bool, "key": ..., "saved_cost": ..., "saved_seconds": ...} or the index's numbers
    note: str | None = None
    error: str | None = None

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class StageOut:
    ok: bool = True
    records: list[dict] | None = None        # call records when the stage logged them itself (map: two loops)
    note: str | None = None


@dataclass
class DocResult:
    id: str
    dir: Path
    stages: list[StageRecord]
    seconds: float
    outputs: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    cap: dict = field(default_factory=dict)
    error: str | None = None
    open_issues: int | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and all(s.status != "error" for s in self.stages)

    def stage(self, name: str) -> StageRecord | None:
        return next((s for s in self.stages if s.name == name), None)

    def cost(self) -> float:
        return round(sum(s.cost for s in self.stages), 6)

    def by_tier(self) -> dict:
        out: dict[str, dict] = {}
        for s in self.stages:
            for t, v in s.by_tier.items():
                o = out.setdefault(t, {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0})
                for k in ("calls", "tokens_in", "tokens_out"):
                    o[k] += v[k]
                o["cost"] = round(o["cost"] + v["cost"], 6)
        return dict(sorted(out.items()))

    def to_json(self) -> dict:
        return {"run": self.id, "dir": str(self.dir), "ok": self.ok, "seconds": round(self.seconds, 3), "cost": self.cost(), "by_tier": self.by_tier(), "cap": self.cap,
                "stages": [s.to_json() for s in self.stages], "checks": self.checks, "outputs": self.outputs, "open_issues": self.open_issues, "error": self.error}

    def report(self) -> str:
        return report(self)


# ---- the pipeline's state -------------------------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    llm: object
    repo: object
    index_dir: Path
    runs: Path
    run_id: str
    run_dir: Path
    cfg: DocConfig
    budget: Budget
    info: dict
    changed: set
    repo_info: dict
    cache_dir: Path | None
    prev_key: str = ""
    static: object = None
    map_kw: dict = field(default_factory=dict)           # survey_cfg, fix_cfg, row_cfg, row_triggers for run_map (tests give the row loop its triggers)
    map_from: Path | None = None                         # an earlier map run directory to use instead of running the map stage

    def req_inputs(self):
        """The phase 25 inputs of this run (code, text, edges, tests, history): built once, after the slices stage has written its files."""
        if self.static is None:
            self.static = requirements_inputs(self.run_dir, self.index_dir, self.repo)
        return self.static


def _sha(*parts: bytes | str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else p.encode("utf8"))
        h.update(b"\0")
    return h.hexdigest()


def prompts_fingerprint() -> str:
    return _sha(*[f"{p.name}\n{p.read_text(encoding='utf8')}" for p in sorted(PROMPTS.glob("*.md"))]) if PROMPTS.is_dir() else ""


def index_fingerprint(index_dir: Path) -> str:
    parts: list[bytes] = []
    for name in ("changed.json", "blocks.json", "edges.json", "facts.json", "triggers.json"):
        p = index_dir / name
        parts.append(p.read_bytes() if p.exists() else b"")
    return _sha(*parts)


def _cfg_key(cfg: DocConfig, stage: str) -> str:
    part = {"map": cfg.map, "hld": cfg.hld, "cells": cfg.cells, "labels": cfg.sections, "slices": cfg.docfix.slices, "requirements": cfg.docfix.requirements,
            "correction": cfg.docfix}.get(stage)
    lim = cfg.stages.get(stage)
    return json.dumps({"cfg": dataclasses.asdict(part) if part is not None else None, "limits": lim}, sort_keys=True, default=str)


# ---- counts per stage, read from the files the stage wrote -----------------------------------------------------------------------------
def _read(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return default


def counts_of(stage: str, ctx: Ctx) -> dict:
    d = ctx.run_dir
    if stage == "index":
        i = ctx.info
        return {"blocks": i.get("blocks"), "edges": i.get("edges"), "triggers": i.get("triggers"), "changed_blocks": i.get("changed_blocks")}
    if stage == "map":
        g = _read(d / "grid.json", {})
        t = g.get("totals", {})
        return {"rows": len(g.get("rows", [])), "columns": len(g.get("columns", [])), "blocks": t.get("blocks"), "unmapped": t.get("unmapped"), "cells_nonzero": t.get("cells_nonzero")}
    if stage == "hld":
        h = _read(d / "hld.json", {})
        rep = _read(d / "hld_report.json", {})
        n = sum(len(r.get("columns", [])) for r in h.get("rows", []))
        return {"rows": len(h.get("rows", [])), "columns": len(h.get("columns", [])), "cells": n, "status": (rep or {}).get("status")}
    if stage == "cells":
        c = _read(d / "cells.json", {})
        return {"cells": len(c.get("cells", [])), "blocks_placed": len(c.get("home", {})), "supporting": len(c.get("supporting", [])), "problems": len(c.get("problems", []))}
    if stage == "labels":
        s = _read(d / "sections.json", {})
        st = s.get("stats", {})
        return {"multi_cell_blocks": len(s.get("blocks", [])), "sections": st.get("sections"), "llm_calls": (st.get("llm") or {}).get("calls")}
    if stage == "slices":
        s, a = _read(d / "slices.json", {}), _read(d / "annotations.json", {})
        return {"sliced_blocks": len(s.get("blocks", [])), "annotated_blocks": len(a.get("blocks", []))}
    if stage == "requirements":
        r = _read(d / "requirements.json", {})
        cells = r.get("cells", [])
        return {"requirements": sum(len(c["requirements"]) for c in cells), "cells": len(cells), "stub_cells": sum(1 for c in cells if c.get("source") == "stub"),
                "interfaces": len((_read(d / "interfaces.json", {}) or {}).get("pairs", []))}
    if stage == "correction":
        s = _read(d / "correction" / "final_doc" / "summary.json", {})
        return {"status": s.get("status"), "actions": s.get("actions"), "open_issues": s.get("open_issues"), "accepted": s.get("accepted"),
                "critic_reviewed": (s.get("critic") or {}).get("reviewed")}
    return {}


# ---- the stage runner -------------------------------------------------------------------------------------------------------------
StageFn = Callable[[Ctx, object, Budget], Awaitable[StageOut]]
_SKIP_DIRS = ("llm", "doc")


def _files(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != "llm.jsonl" and p.relative_to(root).parts[0] not in _SKIP_DIRS}


def _stage_budget(ctx: Ctx, name: str) -> Budget:
    return ctx.budget.child(label=name, **(ctx.cfg.stages.get(name) or {}))


async def run_stage(ctx: Ctx, name: str, fn: StageFn, progress=None) -> StageRecord:
    rec = StageRecord(name)
    key = _sha(str(DOC_VERSION), name, ctx.prev_key, ctx.info.get("base", ""), ctx.info.get("head", ""), index_fingerprint(ctx.index_dir), _cfg_key(ctx.cfg, name),
               json.dumps({t: ctx.llm.cfg.tier(t).model for t in ("cheap", "strong")}), prompts_fingerprint())[:24]
    hit = ctx.cache_dir / name / key if ctx.cache_dir else None
    t0 = time.perf_counter()
    if progress:
        progress(f"{name}: ...")
    if hit is not None and (hit / "meta.json").exists():
        meta = _read(hit / "meta.json", {})
        for rel in meta.get("files", []):
            dst = ctx.run_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hit / "files" / rel, dst)
        rec.status = "cached"
        rec.cache = {"hit": True, "key": key, "saved_cost": meta.get("cost", 0.0), "saved_seconds": meta.get("seconds", 0.0), "saved_calls": meta.get("calls", 0)}
        rec.seconds = round(time.perf_counter() - t0, 3)
        rec.counts = counts_of(name, ctx)
        ctx.prev_key = key
        return rec
    before = _files(ctx.run_dir)
    (ctx.run_dir / "llm").mkdir(exist_ok=True)
    log = CallLog(ctx.run_dir / "llm" / f"{name}.jsonl", ctx.run_id)
    view = ScopedLLM(ctx.llm, log)
    budget = _stage_budget(ctx, name)
    try:
        out = await fn(ctx, view, budget)
    except Exception as e:                                           # a stage failing ends the run: the later stages need its files
        rec.status, rec.error = "error", f"{type(e).__name__}: {e}"
        rec.note = traceback.format_exc()[-1500:]
        out = StageOut(False, None)
    records = log.records + (out.records or [])
    tot = {"calls": len(records), "tokens_in": sum(r.get("tokens_in", 0) for r in records), "tokens_out": sum(r.get("tokens_out", 0) for r in records),
           "cost": round(sum(r.get("cost", 0.0) for r in records), 6)}
    rec.calls, rec.tokens_in, rec.tokens_out, rec.cost = tot["calls"], tot["tokens_in"], tot["tokens_out"], tot["cost"]
    rec.by_tier = _tier_table(records)
    rec.seconds = round(time.perf_counter() - t0, 3)
    rec.counts = counts_of(name, ctx)
    rec.note = rec.note or out.note
    failed = sum(1 for r in records if not r.get("ok", True))
    if failed:
        rec.counts["failed_calls"] = failed
    if rec.status != "error" and not out.ok:
        rec.status = "error"
        rec.error = out.note or "the stage did not finish"
    rec.cache = {"hit": False, "key": key}
    if rec.status == "ok" and hit is not None:
        new = sorted(_files(ctx.run_dir) - before)
        for rel in new:
            dst = hit / "files" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ctx.run_dir / rel, dst)
        (hit / "meta.json").write_text(json.dumps({"files": new, "cost": rec.cost, "seconds": rec.seconds, "calls": rec.calls, "stage": name}, indent=1), encoding="utf8")
    ctx.prev_key = key
    return rec


# ---- the stages -----------------------------------------------------------------------------------------------------------------------
async def s_map(ctx: Ctx, llm, budget: Budget) -> StageOut:
    cfg = ctx.cfg.map
    left = ctx.budget.remaining("cost")
    if left is not None and (cfg.max_cost is None or cfg.max_cost > left):
        cfg = dataclasses.replace(cfg, max_cost=left)
    res = await run_map(ctx.llm, ctx.repo, ctx.runs, cfg, changed=ctx.changed, run_id=ctx.run_id, index=ctx.info, repo_info=ctx.repo_info, **ctx.map_kw)
    recs = res.logs["columns"].records + res.logs["rows"].records
    budget.charge(cost=sum(r.get("cost", 0.0) for r in recs))
    ok = not res.errors and res.grid is not None and bool(res.grid.get("rows")) and bool(res.grid.get("columns"))
    note = "; ".join(f"{k}: {v['error']}" for k, v in res.errors.items()) or (None if ok else "no rows or no columns found")
    return StageOut(ok, recs, note)


async def s_hld(ctx: Ctx, llm, budget: Budget) -> StageOut:
    res = await run_hld(llm, hld_inputs(ctx.run_dir, ctx.repo, ctx.cfg.hld), ctx.cfg.hld, ctx.run_dir, budget)
    return StageOut(res.hld is not None, None, f"HLD {res.status}" + (f" ({res.kept})" if res.kept else "") + (f": {res.error}" if res.error else ""))


async def s_cells(ctx: Ctx, llm, budget: Budget) -> StageOut:
    await run_cells(llm, cells_inputs(ctx.run_dir, ctx.index_dir, ctx.repo), ctx.cfg.cells, ctx.run_dir, budget)
    return StageOut()


async def s_labels(ctx: Ctx, llm, budget: Budget) -> StageOut:
    await run_sections(llm, sections_inputs(ctx.run_dir, ctx.index_dir, ctx.repo, ctx.cfg.sections), ctx.cfg.sections, ctx.run_dir, budget)
    return StageOut()


async def s_slices(ctx: Ctx, llm, budget: Budget) -> StageOut:
    run_slices(slices_inputs(ctx.run_dir, ctx.index_dir, ctx.repo), ctx.cfg.docfix.slices, ctx.run_dir)
    return StageOut()


async def s_requirements(ctx: Ctx, llm, budget: Budget) -> StageOut:
    await run_requirements(llm, ctx.req_inputs(), ctx.cfg.docfix.requirements, ctx.run_dir, budget)
    return StageOut()


async def s_correction(ctx: Ctx, llm, budget: Budget) -> StageOut:
    model = load_model(ctx.run_dir, ctx.req_inputs())
    ic = ctx.index_dir / "initial" / "context.txt"
    fix = DocFix(llm, ctx.repo, Run(ctx.runs, f"{ctx.run_id}/correction"), model, ctx.cfg.docfix, budget=budget,
                 initial_context=ic.read_text(encoding="utf8") if ic.exists() else None)
    res = await fix.run()
    return StageOut(res.status != "error", None, f"correction {res.status}")


STAGE_FNS: dict[str, StageFn] = {"map": s_map, "hld": s_hld, "cells": s_cells, "labels": s_labels, "slices": s_slices, "requirements": s_requirements,
                                 "correction": s_correction}


# ---- render and checks ------------------------------------------------------------------------------------------------------------------
def render_stage(ctx: Ctx) -> tuple[StageRecord, dict]:
    t0 = time.perf_counter()
    rec = StageRecord("render")
    out_dir = ctx.run_dir / "doc"
    out_dir.mkdir(exist_ok=True)
    final = ctx.run_dir / "correction" / "final_doc"
    outputs: dict = {}
    try:
        ri = render_input(ctx.run_dir, final, ctx.index_dir, ctx.repo, ctx.req_inputs(), ctx.cfg.docfix.requirements, ctx.repo_info, ctx.cfg.summary_commits)
        a = render(ri)
        b = render(ri)
        js = json.dumps(a.sidecar, indent=1, ensure_ascii=False, sort_keys=False)
        checks = {"anchors": check_anchors(a.markdown, a.sidecar), "changed_lines": check_changed_lines(a.owned, ri.diff),
                  "deterministic": check_deterministic((a.markdown, js), (b.markdown, json.dumps(b.sidecar, indent=1, ensure_ascii=False, sort_keys=False)))}
        (out_dir / "doc.md").write_text(a.markdown, encoding="utf8")
        (out_dir / "doc.json").write_text(js + "\n", encoding="utf8")
        (out_dir / "doc.html").write_text(render_html(a.sidecar), encoding="utf8")
        (out_dir / "checks.json").write_text(json.dumps(checks, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
        outputs = {"markdown": str(out_dir / "doc.md"), "json": str(out_dir / "doc.json"), "html": str(out_dir / "doc.html"), "checks": str(out_dir / "checks.json")}
        rec.counts = {**{k: a.sidecar["summary"][k] for k in ("rows", "cells", "requirements")}, "anchors": checks["anchors"]["anchors"], "lines": len(a.markdown.splitlines()),
                      "changed_lines": checks["changed_lines"]["changed_lines"]}
        rec.status = "ok"
    except Exception as e:
        rec.status, rec.error = "error", f"{type(e).__name__}: {e}"
        rec.note = traceback.format_exc()[-1500:]
        checks = {}
    rec.seconds = round(time.perf_counter() - t0, 3)
    return rec, {"outputs": outputs, "checks": checks}


# ---- run_doc --------------------------------------------------------------------------------------------------------------------------
async def run_doc(llm, repo, index_dir: str | Path, runs: str | Path, cfg: DocConfig | None = None, *, info: dict | None = None, changed=(), repo_info: dict | None = None,
                  run_id: str | None = None, cache_dir: str | Path | None = None, progress=None, index_seconds: float | None = None, map_kw: dict | None = None, map_from: str | Path | None = None) -> DocResult:
    """``info`` / ``changed``: what ``mapper.index_repo`` returned for the repo (``info`` also carries base and head)."""
    cfg = cfg or DocConfig()
    rid = run_id or new_id()
    run_dir = Path(runs) / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    info = dict(info or {})
    ctx = Ctx(llm, repo, Path(index_dir), Path(runs), rid, run_dir, cfg, Budget(cost=cfg.max_cost, tokens=cfg.max_tokens, label="doc"), info, set(changed),
              repo_info or {}, Path(cache_dir) if cache_dir else None, map_kw=dict(map_kw or {}), map_from=Path(map_from) if map_from else None)
    t0 = time.perf_counter()
    stages: list[StageRecord] = []
    idx = StageRecord("index", "cached" if info.get("previous_run") and not info.get("files_reparsed") and info.get("edges_reused") else "ok",
                      seconds=float(index_seconds if index_seconds is not None else info.get("seconds") or 0.0), counts=counts_of("index", ctx),
                      cache={"files_from_cache": info.get("files_from_cache"), "files_reparsed": info.get("files_reparsed"), "edges_reused": info.get("edges_reused"),
                             "manifests_reused": info.get("manifests_reused")})
    ctx.prev_key = _sha("index", index_fingerprint(ctx.index_dir))
    stages.append(idx)
    res = DocResult(rid, run_dir, stages, 0.0)
    for name in STAGES[1:-1]:
        if name == "slices":                                        # code only: nothing to cache, nothing to pay
            rec = await _plain(ctx, name)
        elif name == "map" and ctx.map_from is not None:
            rec = await reuse_map(ctx, ctx.map_from)
        else:
            rec = await run_stage(ctx, name, STAGE_FNS[name], progress)
        stages.append(rec)
        if progress:
            progress(f"{name}: {rec.status} {rec.seconds:.1f}s ${rec.cost:.4f}")
        if rec.status == "error":
            res.error = f"stage {name} failed: {rec.error}"
            break
    if res.error is None:
        rec, extra = render_stage(ctx)
        stages.append(rec)
        res.outputs, res.checks = extra["outputs"], extra["checks"]
        if rec.status == "error":
            res.error = f"stage render failed: {rec.error}"
    res.seconds = time.perf_counter() - t0 + (idx.seconds or 0.0)
    cr = res.stage("correction")
    res.open_issues = (cr.counts or {}).get("open_issues") if cr else None
    res.cap = {"max_cost": cfg.max_cost, "spent": res.cost(), "ledger": round(ctx.budget.used["cost"], 6), "reached": ctx.budget.exhausted()}
    (run_dir / "doc").mkdir(exist_ok=True)
    (run_dir / "doc" / "summary.json").write_text(json.dumps(res.to_json(), indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf8")
    return res


def _map_files(src: Path) -> list[str]:
    return sorted(str(p.relative_to(src)) for p in src.rglob("*") if p.is_file() and p.name != "llm.jsonl" and p.relative_to(src).parts[0] not in _SKIP_DIRS)


async def reuse_map(ctx: Ctx, src: Path, progress=None) -> StageRecord:
    """The map stage from the files of an earlier map run (``--map-from``): copied, not run; nothing is spent. The key of the stages after it follows the grid's bytes."""
    rec = StageRecord("map", "reused")
    t0 = time.perf_counter()
    if not (src / "grid.json").exists():
        rec.status, rec.error = "error", f"{src} is not a map run (no grid.json)"
        return rec
    for rel in _map_files(src):
        dst = ctx.run_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst)
    old = _read(src / "map.json", {}) or {}
    rec.cache = {"reused_from": str(src), "earlier_cost": (old.get("cap") or {}).get("spent_cost"), "earlier_seconds": (old.get("seconds") or {}).get("both")}
    rec.counts = counts_of("map", ctx)
    rec.note = f"reused from {src}"
    ctx.prev_key = _sha("map-from", (src / "grid.json").read_bytes())
    rec.seconds = round(time.perf_counter() - t0, 3)
    return rec


async def _plain(ctx: Ctx, name: str) -> StageRecord:
    """A stage without a model call (slices): run it, time it, count its files. Cheap and deterministic, so it has no cache of its own."""
    rec = StageRecord(name)
    t0 = time.perf_counter()
    try:
        await STAGE_FNS[name](ctx, None, ctx.budget)
    except Exception as e:
        rec.status, rec.error = "error", f"{type(e).__name__}: {e}"
        rec.note = traceback.format_exc()[-1500:]
    rec.seconds = round(time.perf_counter() - t0, 3)
    rec.counts = counts_of(name, ctx)
    return rec


# ---- the report -------------------------------------------------------------------------------------------------------------------------
def _money(x) -> str:
    return f"${x:.4f}"


def report(res: DocResult) -> str:
    out = [f"doc run {res.id}  ({res.dir})"]
    cap = res.cap
    out.append(f"total: {res.seconds:.1f}s, cost {_money(res.cost())} of the cap " + ("(no cap)" if cap.get("max_cost") is None else f"${cap['max_cost']:.2f}")
               + (f"; CAP REACHED ({cap['reached']})" if cap.get("reached") else ""))
    out.append("stages:")
    for s in res.stages:
        cnt = ", ".join(f"{k} {v}" for k, v in s.counts.items() if v is not None)
        line = f"  {s.name:<13} {s.status:<7} {s.seconds:>7.1f}s  {_money(s.cost)}  {s.calls:>4} calls"
        if s.name == "index":
            c = s.cache
            if c.get("files_from_cache") is not None:
                line += f"  (files from cache {c.get('files_from_cache')}, reparsed {c.get('files_reparsed')}, edges {'reused' if c.get('edges_reused') else 'rebuilt'})"
        elif s.status == "reused":
            line += f"  (map reused from {s.cache.get('reused_from')}; that run cost {_money(s.cache.get('earlier_cost') or 0.0)}, {s.cache.get('earlier_seconds') or 0.0:.0f}s)"
        elif s.status == "cached":
            line += f"  (cache hit; saved {_money(s.cache.get('saved_cost', 0.0))}, {s.cache.get('saved_seconds', 0.0):.1f}s)"
        out.append(line)
        if cnt:
            out.append(f"                {cnt}")
        if s.error:
            out.append(f"                ERROR {s.error[:300]}")
        elif s.note and s.name in ("hld", "correction"):
            out.append(f"                {s.note}")
    hits = sum(1 for s in res.stages if s.status == "cached" and s.name in LLM_STAGES)
    out.append(f"cache hits: {hits} of {sum(1 for s in res.stages if s.name in LLM_STAGES)} model stages")
    out.append("cost per tier: " + (", ".join(f"{t} {v['calls']} calls {v['tokens_in']}/{v['tokens_out']} tok {_money(v['cost'])}" for t, v in res.by_tier().items()) or "none"))
    for s in res.stages:
        for t, v in s.by_tier.items():
            out.append(f"    {s.name}/{t}: {v['calls']} calls, {v['tokens_in']} in / {v['tokens_out']} out, {_money(v['cost'])}")
    if res.checks:
        a, c, d = res.checks["anchors"], res.checks["changed_lines"], res.checks["deterministic"]
        out.append(f"check anchors: {'OK' if a['ok'] else 'FAIL'} ({a['anchors']} anchors, {a['links']} links, {a['pairs']} link pairs)"
                   + ("" if a["ok"] else f"; {a['counts']}"))
        out.append(f"check changed lines: {'OK' if c['ok'] else 'FAIL'} ({c['owned_once']} of {c['changed_lines']} owned exactly once; by {c['owned_by']}; "
                   f"missing {c['missing']}, more than once {c['owned_more_than_once']})")
        out.append(f"check determinism (two renderings): {'OK' if d['ok'] else 'FAIL'}")
    if res.open_issues is not None:
        out.append(f"open issues: {res.open_issues}")
    for k, v in res.outputs.items():
        out.append(f"{k}: {v}")
    if res.error:
        out.append(f"FAILED: {res.error}")
    return "\n".join(out)
