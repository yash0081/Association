"""The HLD call, its checks, and at most one revision.

    result = asyncio.run(run_hld(llm, inputs, HldConfig(), out_dir, budget))

One STRONG-tier call (system message: prompts/hld.md; user message: the rendered inputs, hld/render.py) with the JSON schema below. The
answer is checked in code (hld/check.py). If a check fails, or the share of dependency edges that point the wrong way is above
``HldConfig.violation_threshold``, the errors and the violations (heaviest first, up to ``revision_tokens``) go back to the model for ONE
revision. The version with fewer problems is kept (fewer errors, then fewer violated edges, then less violated weight; a tie keeps the
first). Outputs in ``out_dir``: hld.json, hld_report.json, hld_report.txt, hld_input.txt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from harness import LLMError, chat_json
from harness.llm import InvalidJSON
from harness.tools import obj
from harness.util import est_tokens

from .check import Report, check
from .config import HldConfig
from .inputs import HldInputs
from .prompts import hld_prompt
from .render import Rendered, render_inputs

S = {"type": "string"}
INT = {"type": "integer"}
HLD_SCHEMA = obj({
    "rows": {"type": "array", "items": obj({
        "id": S, "position": INT, "reason": S, "overview": S,
        "columns": {"type": "array", "items": obj({"id": S, "position": INT, "reason": S}, ["id", "position", "reason"])}},
        ["id", "position", "reason", "overview", "columns"])},
    "columns": {"type": "array", "items": obj({"id": S, "responsibility": S}, ["id", "responsibility"])}},
    ["rows", "columns"])


@dataclass
class HldResult:
    status: str                         # ok | violations (no errors, too many wrong-way edges) | invalid (check errors remain) | error (no answer)
    kept: str | None                    # initial | revised
    hld: dict | None                    # the kept answer, as the model gave it
    report: Report | None               # the kept answer's checks
    versions: list[dict] = field(default_factory=list)
    rendered: Rendered | None = None
    error: str | None = None
    out_dir: Path | None = None


def feedback(report: Report, cfg: HldConfig) -> str:
    """The message for the revision: errors first, then the violations by weight, up to ``cfg.revision_tokens``."""
    head = "Your answer has problems. Fix them and answer again with the complete JSON (same schema)."
    budget = cfg.revision_tokens
    lines: list[str] = []
    if report.errors:
        errs, left = [], 0
        for i, e in enumerate(report.errors):
            if sum(est_tokens(x) + 1 for x in errs) + est_tokens(e["message"]) + 1 > budget // 2:
                left = len(report.errors) - i
                break
            errs.append("- " + e["message"])
        lines += ["", f"Structure errors ({len(report.errors)}):"] + errs + ([f"(+{left} more errors not shown)"] if left else [])
        budget -= sum(est_tokens(x) + 1 for x in errs)
    if report.violations:
        ranked = report.ranked()
        vs, used = [], 0
        for v in ranked:
            t = est_tokens(v.line()) + 3
            if used + t > budget:
                break
            vs.append("- " + v.line())
            used += t
        rest = ranked[len(vs):]
        lines += ["", f"Order violations: {report.edges_violated} of {report.edges_total} dependency edges go from an earlier position to a "
                      f"later one (something used before it is introduced). Heaviest first:"] + vs
        if rest:
            lines.append(f"(+{len(rest)} lighter violations, {sum(v.edges for v in rest)} edges, not shown)")
        lines += ["", "Move what is used earlier, or keep the position and say in the reason why it goes against the dependency counts."]
    return head + "\n" + "\n".join(lines)


def _entry(label: str, report: Report) -> dict:
    return {"label": label, "errors": len(report.errors), "edges_violated": report.edges_violated, "edges_total": report.edges_total,
            "share": round(report.share, 6), "weight_violated": round(report.weight_violated, 6)}


def status_of(report: Report, cfg: HldConfig) -> str:
    return "invalid" if report.errors else "violations" if report.share > cfg.violation_threshold else "ok"


async def run_hld(llm, inputs: HldInputs, cfg: HldConfig | None = None, out_dir: str | Path | None = None, budget=None,
                  prompt_dir=None) -> HldResult:
    cfg = cfg or HldConfig()
    rendered = render_inputs(inputs, cfg)
    messages = [{"role": "system", "content": hld_prompt(prompt_dir)}, {"role": "user", "content": rendered.text}]
    res = HldResult("error", None, None, None, rendered=rendered)
    try:
        jr = await chat_json(llm, messages, HLD_SCHEMA, "strong", schema_name="hld", budget=budget, agent="hld", max_tokens=cfg.max_tokens)
    except (InvalidJSON, LLMError) as e:
        res.error = f"{type(e).__name__}: {e}"
        return _finish(res, inputs, cfg, out_dir, budget)
    report = check(jr.data, inputs)
    res.hld, res.report, res.kept = jr.data, report, "initial"
    res.versions.append(_entry("initial", report))
    if cfg.revision and report.needs_revision(cfg.violation_threshold):
        if budget is not None and budget.exhausted():
            res.versions.append({"label": "revised", "skipped": f"budget exhausted ({budget.exhausted()})"})
        else:
            msgs = messages + [{"role": "assistant", "content": json.dumps(jr.data, ensure_ascii=False)},
                               {"role": "user", "content": feedback(report, cfg)}]
            try:
                jr2 = await chat_json(llm, msgs, HLD_SCHEMA, "strong", schema_name="hld", budget=budget, agent="hld_revision", max_tokens=cfg.max_tokens)
            except (InvalidJSON, LLMError) as e:
                res.versions.append({"label": "revised", "error": f"{type(e).__name__}: {e}"})
            else:
                rep2 = check(jr2.data, inputs)
                better = rep2.score < report.score
                res.versions.append({**_entry("revised", rep2), "kept": better})
                if better:
                    res.hld, res.report, res.kept = jr2.data, rep2, "revised"
    res.status = status_of(res.report, cfg)
    return _finish(res, inputs, cfg, out_dir, budget)


# ---- outputs ------------------------------------------------------------------------------------------------------------------------
def ordered(hld: dict, inputs: HldInputs) -> dict:
    """hld.json's body: rows and columns in position order, with names, sizes and the cell counts next to the model's text."""
    def pos(x):
        return x.get("position") if isinstance(x.get("position"), int) else 10**9
    rows = []
    for r in sorted(hld["rows"], key=pos):
        ri = inputs.row(r["id"])
        cells = inputs.cells.get(r["id"], {})
        cols = []
        for c in sorted(r["columns"], key=pos):
            ci = inputs.column(c["id"])
            n, ch = cells.get(c["id"], (0, 0))
            cols.append({"id": c["id"], "name": ci.name if ci else None, "position": c["position"], "reason": c["reason"], "blocks": n, "changed_blocks": ch})
        rows.append({"id": r["id"], "name": ri.name if ri else None, "type": ri.type if ri else None, "position": r["position"], "reason": r["reason"],
                     "overview": r["overview"], "trace_blocks": ri.trace_blocks if ri else None, "changed_share": round(ri.changed_share, 4) if ri else None,
                     "columns": cols})
    columns = []
    for c in hld["columns"]:
        ci = inputs.column(c["id"])
        columns.append({"id": c["id"], "name": ci.name if ci else None, "kind": ci.kind if ci else None, "responsibility": c["responsibility"]})
    return {"rows": rows, "columns": columns}


def report_text(res: HldResult, cfg: HldConfig) -> str:
    out = [f"HLD {res.status}" + (f" (kept the {res.kept} version)" if res.kept else "")]
    if res.error:
        out.append(f"no answer: {res.error}")
    for v in res.versions:
        if "errors" in v:
            out.append(f"  {v['label']}: {v['errors']} errors, {v['edges_violated']}/{v['edges_total']} edges the wrong way ({100 * v['share']:.1f}%, "
                       f"weight {v['weight_violated']:g})" + (f"; kept={v['kept']}" if "kept" in v else ""))
        else:
            out.append(f"  {v['label']}: " + (v.get("skipped") or v.get("error", "")))
    if res.report:
        out.append(f"threshold: {100 * cfg.violation_threshold:.1f}% of the dependency edges")
        out += [f"error: {e['message']}" for e in res.report.errors]
        out += [f"violation: {v.line()}" for v in res.report.ranked()]
    return "\n".join(out)


def _finish(res: HldResult, inputs: HldInputs, cfg: HldConfig, out_dir, budget) -> HldResult:
    if out_dir is None:
        return res
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    res.out_dir = d
    w = lambda name, text: (d / name).write_text(text, encoding="utf8")           # noqa: E731
    w("hld_input.txt", res.rendered.text)
    body = {"status": res.status, "kept": res.kept, **(ordered(res.hld, inputs) if res.hld else {"rows": [], "columns": []})}
    if res.report:
        body["checks"] = {"errors": len(res.report.errors), "edges_violated": res.report.edges_violated, "edges_total": res.report.edges_total,
                          "share": round(res.report.share, 6)}
    w("hld.json", json.dumps(body, indent=1, ensure_ascii=False) + "\n")
    w("hld_report.json", json.dumps({"status": res.status, "kept": res.kept, "error": res.error, "threshold": cfg.violation_threshold,
                                     "versions": res.versions, "final": res.report.to_json() if res.report else None,
                                     "input": {"rows": len(inputs.rows), "columns": len(inputs.columns), "tokens": res.rendered.tokens,
                                               "omitted": res.rendered.omitted},
                                     "usage": budget.snapshot() if budget is not None else None}, indent=1, ensure_ascii=False) + "\n")
    w("hld_report.txt", report_text(res, cfg) + "\n")
    return res
