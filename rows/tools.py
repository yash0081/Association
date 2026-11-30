"""The row loop's tools, the two subagent kinds, and the status header.

Row tools (session = ``RowSession``; every change rechecks and the next header shows the new state):

    expand(group)                 the triggers of a group (key "kind:prefix") or of a row (id): confidence, trace size, changed share, row
    get_trace(trigger)            the blocks a trigger reaches (marked blocks left out), by file, with distance
    compare(t1, t2)               the traces of two triggers: only in the first, only in the second, shared (sizes and Jaccard)
    assign(target, row, reason)   a trigger or a whole group to a row (id or name); a trigger already in another row moves
    create_row(name, type, description)
    merge_row(a, b, reason)       b into a (a keeps its name, type and description)
    mark_shared(block, kind, reason)   foundation | cross_cutting (leave the block out of every trace) | none (decided: not shared)
    expand_issue(issue_id), accept_issue(issue_id, reason)       the generic issue machinery of Phase 15
plus the shared exploration tools (get_block, file_outline, neighbors, grep, read_doc, set_hypothesis, add_question, resolve_question, note).
"""
from __future__ import annotations

import difflib

from harness import LoopState, Role, StopConfig
from harness.subagents import OverlapGate, SubagentKind
from harness.tools import Tool, ToolContext, ToolRegistry, obj

from .config import RowConfig
from .model import ROW_TYPES
from .session import RowSession

S = {"type": "string"}
SHARED_EXPLORE = ("get_block", "file_outline", "neighbors", "grep", "read_doc")
ROW_READ = ("expand", "get_trace", "compare")
EXPLORE_TOOLS = ROW_READ + SHARED_EXPLORE                           # a subagent: read-only
INVESTIGATE_TOOLS = EXPLORE_TOOLS + ("expand_issue",)
MAIN_TOOLS = ROW_READ + ("get_block", "assign", "create_row", "merge_row", "mark_shared", "file_outline", "neighbors", "grep", "read_doc",
                         "set_hypothesis", "add_question", "resolve_question", "note", "expand_issue", "accept_issue")
SUBAGENT_TOOLS = ("explore_area", "investigate_issue")


# ---- text helpers -----------------------------------------------------------------------------------------------------------------------
def by_file(blocks, dist: dict | None = None) -> str:
    """One line per file: ``path: name(d), name(d)``; blocks in order of distance (when given), then id."""
    order = sorted(blocks, key=lambda b: ((dist or {}).get(b, 0), b))
    files: dict[str, list[str]] = {}
    for b in order:
        f, _, name = b.partition("::")
        files.setdefault(f, []).append((name or "(file)") + (f"@{dist[b]}" if dist and b in dist else ""))
    return "\n".join(f"  {f}: {', '.join(names)}" for f, names in files.items())


def group_line(g, hints: dict) -> str:
    rest = g.line().split(" | ", 1)[1]
    h = hints.get(g.key)
    return f"{g.key} | {rest}" + (f" | first pass guessed {h['row']!r} ({h['type']}, confidence {h['confidence']:.2f})" if h else "")


# ---- the tools ---------------------------------------------------------------------------------------------------------------------------
def register_row_tools(reg: ToolRegistry, session: RowSession, cfg: RowConfig) -> ToolRegistry:
    def where(t: str) -> str:
        rows = session.model.rows_of(t)
        return ",".join(rows) if rows else "unassigned"

    def trigger_line(t: str) -> str:
        info = session.triggers[t]
        tr = session.index.of(t)
        ch = sum(1 for b in tr if b in session.changed)
        return f"  {t} | {info.kind} | confidence {info.confidence:.2f} | trace {len(tr)} blocks | changed {ch / len(tr):.0%} | row: {where(t)}"

    def expand(ctx: ToolContext, group: str) -> str:
        group = group.strip()
        g = session.group_of(group)
        if g is not None:
            lines = [group_line(g, session.hints)] + [trigger_line(t) for t in g.triggers]
            lines.append("(assign(target=<group or trigger>, row=...) puts them in a row; get_trace / compare look inside)")
            return "\n".join(lines)
        r = session.row_ref(group)
        if r is not None:
            if r.triggers:
                tr = session.index.row(r)
                return "\n".join([f"row {r.id} ({r.type}): {r.name} - {r.description or 'no description'}",
                                  f"{len(r.triggers)} triggers, trace {len(tr)} blocks, changed {sum(1 for b in tr if b in session.changed)}"]
                                 + [trigger_line(t) for t in r.triggers])
            head = f"row {r.id} ({r.type}): {r.name} - {r.description or 'no description'}"
            if r.blocks:
                return "\n".join([head, f"{len(r.blocks)} marked blocks:"] + [f"  {b}  ({session.marks.get(b, {}).get('reason', '')})" for b in r.blocks])
            return head + ("\nno triggers yet" if r.type in ("capability", "system") else "\nno blocks marked yet")
        keys = [g.key for g in session.groups] + [r.id for r in session.model.rows]
        near = difflib.get_close_matches(group, keys, 4, 0.4)
        return f"error: no group or row {group!r}." + (f" Similar: {', '.join(near)}." if near else f" Groups: {', '.join(g.key for g in session.groups[:10])}.")

    def known(t: str) -> bool:
        return t in session.triggers or t in session.repo.blocks

    def get_trace(ctx: ToolContext, trigger: str) -> str:
        trigger = trigger.strip()
        if not known(trigger):
            near = session.repo.similar_blocks(trigger) if hasattr(session.repo, "similar_blocks") else []
            return f"error: unknown trigger {trigger!r}." + (f" Did you mean: {', '.join(near)}" if near else "")
        tr = session.index.of(trigger)
        ch = sum(1 for b in tr if b in session.changed)
        head = (f"trace of {trigger}" + ("" if trigger in session.triggers else " (not a known trigger)") + f": {len(tr)} blocks, {ch} changed, "
                f"depth {max(tr.values())}; row: {where(trigger)}; {len(session.index.marked)} blocks are marked and left out")
        return head + "\n" + by_file(tr, tr)

    def compare(ctx: ToolContext, t1: str, t2: str) -> str:
        for t in (t1, t2):
            if not known(t):
                return f"error: unknown trigger {t!r}."
        a, b = session.index.of(t1), session.index.of(t2)
        both, only1, only2 = set(a) & set(b), set(a) - set(b), set(b) - set(a)
        jac = len(both) / len(set(a) | set(b))
        out = [f"{t1}: {len(a)} blocks; {t2}: {len(b)} blocks; shared {len(both)} (Jaccard {jac:.2f})"]
        for label, s, d in ((f"only in {t1}", only1, a), (f"only in {t2}", only2, b), ("in both", both, a)):
            out.append(f"{label} ({len(s)}):" + ("\n" + by_file(s, d) if s else " -"))
        return "\n".join(out)

    def assign(ctx: ToolContext, target: str, row: str, reason: str) -> str:
        return session.assign(target, row, reason, ctx.state, ctx.agent)

    def create_row(ctx: ToolContext, name: str, type: str, description: str) -> str:
        return session.create_row(name, type, description, ctx.state, ctx.agent)

    def merge_row(ctx: ToolContext, a: str, b: str, reason: str) -> str:
        return session.merge_row(a, b, reason, ctx.state, ctx.agent)

    def mark_shared(ctx: ToolContext, block: str, kind: str, reason: str) -> str:
        return session.mark_shared(block, kind, reason, ctx.state, ctx.agent)

    def expand_issue(ctx: ToolContext, issue_id: str) -> str:
        return session.check.ranking.expand(issue_id)

    def accept_issue(ctx: ToolContext, issue_id: str, reason: str) -> str:
        return session.accept(issue_id, reason, ctx.state, ctx.agent)

    reason = {**S, "description": "one line"}
    reg.register(Tool("expand", "List the triggers of a trigger group (key kind:prefix, as in the status) or of a row (id): confidence, trace size, "
                      "changed share and the row each is in.", obj({"group": S}, ["group"]), expand, "low", 2500))
    reg.register(Tool("get_trace", "The blocks a trigger reaches (BFS over known edges, not through hubs, marked blocks left out), by file, with distance.",
                      obj({"trigger": S}, ["trigger"]), get_trace, "medium", 3000))
    reg.register(Tool("compare", "Compare the traces of two triggers: the blocks only in the first, only in the second, and in both (sizes, Jaccard).",
                      obj({"t1": S, "t2": S}, ["t1", "t2"]), compare, "medium", 3000))
    reg.register(Tool("assign", "Put a trigger, or every trigger of a group (key kind:prefix), into a row (id or name) and say why in one line. A trigger "
                      "that is in another row moves. The checks rerun and the result shows what changed.",
                      obj({"target": {**S, "description": "a trigger block id or a group key"}, "row": S, "reason": reason}, ["target", "row", "reason"]),
                      assign, "medium", 1500, inline=True))
    reg.register(Tool("create_row", "Create an empty row: a name a reader would use, a type and a one-line description. Returns its id.",
                      obj({"name": S, "type": {"type": "string", "enum": list(ROW_TYPES)}, "description": S}, ["name", "type", "description"]),
                      create_row, "low", 1200, inline=True))
    reg.register(Tool("merge_row", "Merge row b into row a (a keeps its name, type and description) and say why. The traces are recomputed.",
                      obj({"a": S, "b": S, "reason": reason}, ["a", "b", "reason"]), merge_row, "medium", 1500, inline=True))
    reg.register(Tool("mark_shared", "Mark a block foundation or cross_cutting: it leaves every trace and the checks and scores are recomputed. "
                      "kind none records that you looked and the block is not shared (it stops counting as undecided). Say why in one line.",
                      obj({"block": S, "kind": {"type": "string", "enum": ["foundation", "cross_cutting", "none"]}, "reason": reason},
                          ["block", "kind", "reason"]), mark_shared, "medium", 1800, inline=True))
    reg.replace(Tool("expand_issue", "Full evidence for one issue: its problems and every evidence block.", obj({"issue_id": S}, ["issue_id"]),
                     expand_issue, "medium", 2500))
    reg.register(Tool("accept_issue", "Accept an open issue as real structure, not a mistake, with a reason. It is hidden while its evidence stays "
                      "similar and comes back if the evidence changes a lot.",
                      obj({"issue_id": S, "reason": {**S, "description": "why this is real structure"}}, ["issue_id", "reason"]),
                      accept_issue, "low", 400, inline=True))
    return reg


# ---- subagents ---------------------------------------------------------------------------------------------------------------------------
_OPS = {"assign": "[target, row]", "create_row": "[name, type, description]", "merge_row": "[a, b]", "mark_shared": "[block, kind]"}
EXPLORE_RESULT = obj({
    "answer": S,
    "suggested_assignments": {"type": "array", "items": obj({"target": S, "row": S, "type": {"type": "string", "enum": ["capability", "system"]}},
                                                              ["target", "row", "type"])},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "evidence_block_ids": {"type": "array", "items": S}},
    ["answer", "suggested_assignments", "confidence", "evidence_block_ids"])
INVESTIGATE_RESULT = obj({
    "diagnosis": S,
    "proposed_actions": {"type": "array", "description": "what the main agent would call: op assign [target, row] | create_row [name, type, "
                                                          "description] | merge_row [a, b] | mark_shared [block, kind]",
                         "items": obj({"op": {"type": "string", "enum": list(_OPS)}, "args": {"type": "array", "items": S}, "reason": S},
                                      ["op", "args", "reason"])},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
    ["diagnosis", "proposed_actions", "confidence"])


def explore_area_kind(cfg: RowConfig, base: str | None = None) -> SubagentKind:
    role = Role(
        "explore_area (row loop: answer one question about one area)",
        good_result="An answer to the question you were given, in a few sentences; which triggers or trigger groups you would put in which "
                    "row (name it as a reader would, type capability or system); how confident you are, 0 to 1; and the block ids that back "
                    "the answer.",
        exploration="Start with expand on the groups the question names; use get_trace and compare to see what the triggers run and share; "
                    "read code with get_block only where the answer depends on it. You cannot assign, create or merge rows: the main agent "
                    "decides what to keep.",
        decision="Look only at what could change your answer. When you could not find out, say so and give a low confidence instead of guessing.",
        stop="You can answer the question, or about 80% of your budget is used (the status line shows it). Then reply with the final JSON and "
             "no tool call.")
    return SubagentKind("explore_area", role, EXPLORE_TOOLS, EXPLORE_RESULT, tier="cheap", budget=dict(cfg.explore_budget),
                        stop=StopConfig(stop_when_idle=False, no_change_steps=None), base=base)


def investigate_issue_kind(cfg: RowConfig, base: str | None = None) -> SubagentKind:
    role = Role(
        "investigate_issue (row loop: diagnose one issue)",
        good_result="A diagnosis of the issue in two or three sentences: is it a mistake in the rows (which trigger, row or marked block), or "
                    "real structure? The actions that would fix it, as op + args + reason (empty when it is real structure or you could not "
                    "tell); how confident you are, 0 to 1.",
        exploration="Call expand_issue first for the full evidence, then look at the traces involved with get_trace and compare, and at the "
                    "code with get_block. You cannot change the rows: the main agent applies or drops your actions.",
        decision="Decide from the code, not from the issue's wording. Allowed ops: assign [target, row], create_row [name, type, description], "
                 "merge_row [a, b], mark_shared [block, kind]. When you cannot tell, propose nothing and give a low confidence.",
        stop="You can state a diagnosis, or about 80% of your budget is used (the status line shows it). Then reply with the final JSON and no "
             "tool call.")
    return SubagentKind("investigate_issue", role, INVESTIGATE_TOOLS, INVESTIGATE_RESULT, tier="cheap", budget=dict(cfg.investigate_budget),
                        stop=StopConfig(stop_when_idle=False, no_change_steps=None), base=base)


def register_investigate(reg: ToolRegistry, session: RowSession, gate: OverlapGate, cfg: RowConfig) -> None:
    """The row loop's investigate_issue: looks the issue up, waits for in-flight investigations of overlapping evidence, logs the action."""
    async def investigate(ctx: ToolContext, issue_id: str, max_steps: int | None = None, max_tokens: int | None = None):
        issue = session.check.ranking.get(issue_id)
        if issue is None:
            return f"error: no issue {issue_id!r}. Open: {', '.join(i.id for i in session.check.ranking.issues[:10]) or 'none'}"
        async with gate.hold(issue_id, issue.blocks):
            kind = ctx.harness.kinds["investigate_issue"]
            want = {**kind.budget, **{k: v for k, v in (("steps", max_steps), ("tokens", max_tokens)) if v}}
            task = (f"Investigate issue {issue_id}: {issue.summary}\nExpand it, check the traces and the code, and say whether the rows are wrong "
                    "here and what actions would fix it.")
            before = session.severity()
            res = await ctx.harness.run_subagent("investigate_issue", task, want, parent=ctx.state.budget)
            ctx.state.log_action("investigate", agent=res["agent"], issue=issue_id, status=res["status"], severity_before=round(before, 4),
                                 severity_after=round(session.severity(), 4), reason=f"investigated {issue_id}", kept=True,
                                 confidence=(res["result"] or {}).get("confidence"))
            return {k: res[k] for k in ("agent", "status", "result", "steps", "usage") if k in res}

    reg.replace(Tool("investigate_issue", "Start a subagent that investigates one issue and returns {diagnosis, proposed_actions, confidence}. Several "
                     "calls in one turn run in parallel when the issues share no evidence blocks.",
                     obj({"issue_id": S, "max_steps": {"type": "integer", "minimum": 1}, "max_tokens": {"type": "integer", "minimum": 1000}}, ["issue_id"]),
                     investigate, "high", 2000))


# ---- status header ------------------------------------------------------------------------------------------------------------------------
def row_header(state: LoopState, session: RowSession, cfg: RowConfig) -> str:
    b = state.budget
    head = [f"budget {round(b.fraction() * 100)}%" + (f" (step {b.used['steps']}/{b.limit['steps']})" if b.limit["steps"] else f" (step {b.used['steps']})")]
    head += session.status_parts()
    acc = len(session.check.ranking.accepted)
    if acc:
        head.append(f"accepted: {acc}")
    oq = state.open_questions()
    if oq:
        head.append(f"open Q: {len(oq)} (~{sum(q.est_blocks for q in oq)} blocks)")
    lines = [" | ".join(head)]
    rows = session.model.rows
    if rows:
        lines.append("Rows (id | type | triggers | trace blocks):")
        for r in rows[:cfg.header_rows]:
            lines.append(f"  {r.id} | {r.type} | {len(r.triggers) if r.type in ('capability', 'system') else str(len(r.blocks)) + ' marked blocks'}"
                         f" | {len(session.index.row(r)) if r.triggers else 0}")
        if len(rows) > cfg.header_rows:
            lines.append(f"  ... +{len(rows) - cfg.header_rows} more rows (expand(row id) shows one)")
    og = session.open_groups
    if og:
        lines.append(f"Trigger groups with triggers in no row, by score ({len(og)}; expand(group) lists the triggers):")
        lines += [f"  {n}. {group_line(g, session.hints)}" for n, g in enumerate(og[:cfg.header_groups], 1)]
        if len(og) > cfg.header_groups:
            lines.append(f"  ... +{len(og) - cfg.header_groups} more groups (lower score)")
    cands = session.candidates
    if cands:
        lines.append(f"Shared-function candidates undecided, by score ({len(cands)}; mark_shared decides one):")
        lines += [f"  {n}. {c.line()}" for n, c in enumerate(cands[:cfg.header_shared], 1)]
        if len(cands) > cfg.header_shared:
            lines.append(f"  ... +{len(cands) - cfg.header_shared} more candidates (lower score)")
    oi = state.open_issues()
    if oi:
        lines.append(f"Open issues by severity (full evidence for the top {cfg.header_top_k}; expand_issue(id) for the others):")
        ranking = session.check.ranking
        for n, i in enumerate(oi[:cfg.header_issues]):
            full = ranking.get(i.id) if n < cfg.header_top_k else None
            lines.append(ranking.evidence_text(full, cfg.header_evidence_blocks) if full is not None else f"{n + 1}. {i.summary}")
        if len(oi) > cfg.header_issues:
            lines.append(f"... +{len(oi) - cfg.header_issues} more open issues (lower severity)")
    return "\n".join(lines)


def initial_view(session: RowSession) -> str:
    """The compressed trigger view and the shared-candidate list the system prompt carries (as of the start of the loop)."""
    out = ["# Trigger groups (as of the start of this loop; STATUS lists what is still open)",
           "Each line: key | triggers | trace size | changed share | uncertainty | score. Sorted by score, highest first."]
    for n, g in enumerate(session.groups, 1):
        rows = sorted({r for t in g.triggers for r in session.model.rows_of(t)})
        out.append(f"{n}. {group_line(g, session.hints)}" + (f" | already in row {', '.join(rows)}" if rows else ""))
    if not session.groups:
        out.append("(no triggers)")
    out += ["", "# Shared-function candidates (as of the start of this loop; they need rows with traces, so STATUS lists the current ones)",
            "Each line: block | rows it is in | payoff (blocks that leave the traces if it is marked) | changed share | score."]
    out += [f"{n}. {c.line()}" for n, c in enumerate(session.candidates, 1)] or ["(none yet)"]
    return "\n".join(out)


__all__ = ["register_row_tools", "register_investigate", "explore_area_kind", "investigate_issue_kind", "row_header", "initial_view",
           "MAIN_TOOLS", "EXPLORE_TOOLS", "INVESTIGATE_TOOLS", "SUBAGENT_TOOLS"]
