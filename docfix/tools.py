"""The correction loop's tools and its status header (docs: the fix ladder in ``docfix/session.py``)."""
from __future__ import annotations

from harness.state import LoopState
from harness.tools import Tool, ToolContext, obj

from .config import DocFixConfig
from .critic import render_cell
from .session import DocSession

S = {"type": "string"}
READ_TOOLS = ("file_outline", "get_block", "neighbors", "grep", "note")
FIX_TOOLS = ("expand_issue", "accept_issue", "show_cell", "move_block", "reslice", "rewrite_cell", "reorder_columns", "edit_hld")
MAIN_TOOLS = READ_TOOLS + FIX_TOOLS

_ACCEPT = {"type": "array", "description": "issues to accept along with this fix (ids from the revert message), a reason each",
           "items": obj({"issue_id": S, "reason": S}, ["issue_id", "reason"])}
_REASON = {**S, "description": "one line: why this fix"}
_WHY = {**S, "description": "only when a smaller fix cannot apply to this issue: one line saying why (the smaller fixes are tried first)"}

HLD_PATCH = obj({
    "add_columns": {"type": "array", "description": "add a column to a row (a cell the doc lacks); blocks whose natural cell it is are placed in it",
                    "items": obj({"row": S, "column": S, "name": {**S, "description": "needed when the column is new to the HLD"}}, ["row", "column"])},
    "merge_rows": {"type": "array", "items": obj({"from": S, "into": S}, ["from", "into"])},
    "split_row": {"type": "array", "items": obj({"row": S, "new_row": obj({"id": S, "name": S}, ["id"]),
                                                  "blocks": {"type": "array", "items": S, "description": "blocks homed in the row that go to the new row"}},
                                                 ["row", "new_row", "blocks"])},
    "reorder_rows": {"type": "array", "items": S, "description": "every row id once, in the new order"}})


def doc_header(state: LoopState, session: DocSession, cfg: DocFixConfig) -> str:
    """``budget 35% | 9 open issues | top sev 14 | coverage 100% | order violations 3 | critic reviewed 22/31 cells`` then the open issues."""
    b = state.budget
    n = session.status_numbers()
    oi = state.open_issues()
    head = [f"budget {round(b.fraction() * 100)}%"]
    head.append(f"{len(oi)} open issues")
    if oi:
        head.append(f"top sev {oi[0].severity:g}")
    head += [f"coverage {n['coverage_pct']}%", f"order violations {n['order_violations']}", f"critic reviewed {n['critic_reviewed']}/{n['critic_cells']} cells"]
    acc = sum(1 for i in state.issues.values() if i.status == "accepted")
    if acc:
        head.append(f"accepted: {acc}")
    lines = [" | ".join(head)]
    if oi:
        lines.append(f"Open issues by severity (full evidence for the top {cfg.header_top_k}; expand_issue(id) for the others):")
        ranking = session.ranking
        for k, i in enumerate(oi[:cfg.header_issues]):
            full = ranking.get(i.id) if (ranking and k < cfg.header_top_k) else None
            lines.append(ranking.evidence_text(full, cfg.header_evidence_blocks) if full is not None else f"{k + 1}. {i.summary}")
        if len(oi) > cfg.header_issues:
            lines.append(f"... +{len(oi) - cfg.header_issues} more open issues (lower severity)")
    return "\n".join(lines)


def no_issue_above(state: LoopState, threshold: float) -> bool:
    return not state.open_issues(above=threshold)


def register_doc_tools(reg, session: DocSession) -> None:
    def expand_issue(ctx: ToolContext, issue_id: str) -> str:
        if session.ranking is None:
            return "error: the checks have not run yet."
        return session.ranking.expand(issue_id)

    def accept_issue(ctx: ToolContext, issue_id: str, reason: str) -> str:
        return session.accept(issue_id, reason, ctx.state, ctx.agent)

    def show_cell(ctx: ToolContext, cell: str) -> str:
        d = session.derived
        doc, out = d.docs.get(cell), session.model.stmts.get(cell)
        if doc is None:
            return f"error: no cell {cell!r}. Cells: {', '.join(c.id for c in d.cells[:15])}"
        top = session.model.top.texts
        return render_cell(doc, out, session.prefixes()[cell], top[doc.cell.row][0], " ".join(top[doc.cell.column]), session.cfg) if out else f"{cell}: no requirements yet"

    async def move_block(ctx: ToolContext, block: str, to_cell: str, reason: str, keep_reference: bool = False, accept: list | None = None) -> str:
        return await session.move_block(block, to_cell, reason, ctx.state, ctx.agent, keep_reference, accept)

    async def reslice(ctx: ToolContext, block: str, mode: str, reason: str, accept: list | None = None, why_not_smaller: str | None = None) -> str:
        return await session.reslice(block, mode, reason, ctx.state, ctx.agent, accept, why_not_smaller)

    async def rewrite_cell(ctx: ToolContext, cell: str, issue_ids: list, reason: str, accept: list | None = None, why_not_smaller: str | None = None) -> str:
        return await session.rewrite_cell(cell, issue_ids, reason, ctx.state, ctx.agent, accept, why_not_smaller)

    async def reorder_columns(ctx: ToolContext, row: str, order: list, reason: str, accept: list | None = None, why_not_smaller: str | None = None) -> str:
        return await session.reorder_columns(row, order, reason, ctx.state, ctx.agent, accept, why_not_smaller)

    async def edit_hld(ctx: ToolContext, patch: dict, reason: str, accept: list | None = None) -> str:
        return await session.edit_hld(patch, reason, ctx.state, ctx.agent, accept)

    tail = (" Every fix reruns the affected checks at once and shows the total severity before and after; a fix that raises it is reverted unless `accept` "
            "lists the new issues with a reason each.")
    reg.replace(Tool("expand_issue", "Full evidence for one issue: its problems and every evidence block.", obj({"issue_id": S}, ["issue_id"]), expand_issue, "medium", 2500))
    reg.register(Tool("accept_issue", "Accept an open issue as correct as it is, with a reason. It is hidden while its evidence stays similar and comes back if "
                      "the evidence changes a lot.", obj({"issue_id": S, "reason": {**S, "description": "why the doc is correct as is"}}, ["issue_id", "reason"]),
                      accept_issue, "low", 400, inline=True))
    reg.register(Tool("show_cell", "A cell of the doc as the critic sees it: row requirement, column responsibility, its requirements and the code they cite.",
                      obj({"cell": {**S, "description": "cell id: <row>/<column>"}}, ["cell"]), show_cell, "medium", 3000))
    reg.register(Tool("move_block", "Rung 1: move a block to another cell (change its home cell). A cell the HLD lacks is refused." + tail,
                      obj({"block": S, "to_cell": {**S, "description": "cell id: <row>/<column>"}, "reason": _REASON,
                           "keep_reference": {"type": "boolean", "description": "leave a reference to the block in the cell it came from"}, "accept": _ACCEPT},
                          ["block", "to_cell", "reason"]), move_block, "high", 2000))
    reg.register(Tool("reslice", "Rung 2: change how a multi-cell block is shown: mode 'slice' (cut it into slices, one per cell) or 'annotate' (show it whole in its "
                      "home cell, annotated in the others)." + tail,
                      obj({"block": S, "mode": {"type": "string", "enum": ["slice", "annotate"]}, "reason": _REASON, "accept": _ACCEPT, "why_not_smaller": _WHY},
                          ["block", "mode", "reason"]), reslice, "high", 2000))
    reg.register(Tool("rewrite_cell", "Rung 3: write a cell's requirements again (the EARS writer is told what these issues say and sees the old statements); the critic "
                      "then reviews the new ones." + tail,
                      obj({"cell": {**S, "description": "cell id: <row>/<column>"}, "issue_ids": {"type": "array", "items": S}, "reason": _REASON, "accept": _ACCEPT,
                           "why_not_smaller": _WHY}, ["cell", "issue_ids", "reason"]), rewrite_cell, "high", 2000))
    reg.register(Tool("reorder_columns", "Rung 4: change the order of the columns within one row of the HLD." + tail,
                      obj({"row": S, "order": {"type": "array", "items": S, "description": "every column id of the row once, in the new order"}, "reason": _REASON,
                           "accept": _ACCEPT, "why_not_smaller": _WHY}, ["row", "order", "reason"]), reorder_columns, "high", 2000))
    reg.register(Tool("edit_hld", "Rung 5: change the HLD (add a column to a row, reorder rows, split or merge a row). Refused until the same kind of issue has kept "
                      "recurring after smaller fixes." + tail, obj({"patch": HLD_PATCH, "reason": _REASON, "accept": _ACCEPT}, ["patch", "reason"]), edit_hld, "high", 2000))
