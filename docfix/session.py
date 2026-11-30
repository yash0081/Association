"""The doc model of one correction run: the checks, the critic, the fixes with their guards, accepted issues, the log.

A fix is made on a copy of the model (``fixes.py``), the phase 24 slices and the phase 25 cell documents are derived again, statements that cite something
that is no longer in their cell are pruned, and only the affected checks are rerun (``Fix.checks``; the link and critic checks only for the touched cells).
Then the guards of the ladder:

  * smaller first: a fix on rung r for an issue is refused while a smaller rung that applies to that kind of issue has not been tried for it (``RUNGS``);
    ``why_not_smaller`` overrides that for rungs 2-4 and is logged;
  * the HLD (rung 5) only when the same kind of issue keeps recurring: at least ``hld_recurrence`` smaller fixes on issues of that kind, and issues of
    that kind are still open;
  * a fix that raises the total severity of the open issues is reverted (nothing is kept), unless the call accepts the new issues with a reason each.

Every action is logged in the loop state and in ``<run>/doc_actions.jsonl`` with the total severity before and after.
"""
from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import re
from collections import Counter
from typing import Callable

from harness.state import Issue
from issues import AcceptedStore, Problem, Ranking, rank
from requirements.writer import stub_statements, write_cell

from . import fixes
from .checks import CHECKS, PER_CELL, run_check
from .config import DocFixConfig
from .critic import CriticStats, cell_prefixes, rank_cells, review_cells
from .model import Derived, DocModel, FixError

MAX_REASON = 300
MAX_ISSUE_LINES = 10

# the rungs of the ladder that can fix a kind of issue (the dominant problem type of the issue); rung 5 (the HLD) is separate
# the kinds of issue a rung's fix is about, when it is given a block, cell or row (rung 1 and 5: any; rung 3 also takes issue ids)
RUNG_KINDS = {2: ("coverage_slice", "slice_fallback"), 3: ("link_check", "critic"), 4: ("order",)}
RUNGS = {"coverage_unowned": (1,), "coverage_multi": (1,), "not_in_hld": (1,), "row_coherence": (1,), "order": (1, 4), "coverage_slice": (2,),
         "slice_fallback": (2,), "link_check": (3,), "critic": (3,)}


def clean_reason(reason: str | None) -> str:
    return re.sub(r"\s+", " ", reason or "").strip()[:MAX_REASON]


def prune(model: DocModel, d: Derived) -> set[str]:
    """After a fix: drop cites to items that are no longer in their cell, statements left with no cite, critic findings whose evidence is gone. A stub is
    written again (code). Returns the cells that changed."""
    changed: set[str] = set()
    for cid, o in list(model.stmts.items()):
        doc = d.docs.get(cid)
        if doc is None:
            model.stmts.pop(cid)
            continue
        if o.source == "stub":
            fresh = stub_statements(doc)
            if fresh != o.statements:
                model.stmts[cid] = dataclasses.replace(o, statements=fresh)
                changed.add(cid)
            continue
        ids = {i.id for i in doc.items}
        keep = [{**s, "cites": [c for c in s["cites"] if c["id"] in ids]} for s in o.statements]
        keep = [s for s in keep if s["cites"]]
        if keep != o.statements:
            model.stmts[cid] = dataclasses.replace(o, statements=keep, source=o.source if keep else "pruned")
            changed.add(cid)
    for cid in list(model.critic):
        doc = d.docs.get(cid)
        if doc is None:
            model.critic.pop(cid)
            changed.add(cid)
            continue
        ids = {i.id for i in doc.items}
        rec = model.critic[cid]
        left = [f for f in rec["findings"] if f["evidence"]["id"] in ids]
        if len(left) != len(rec["findings"]):
            model.critic[cid] = {**rec, "findings": left}
            changed.add(cid)
    return changed


class DocSession:
    def __init__(self, llm, model: DocModel, run, cfg: DocFixConfig | None = None, accepted: AcceptedStore | None = None, prompt_dir=None, critic_budget=None):
        self.llm, self.model, self.run, self.prompt_dir = llm, model, run, prompt_dir
        self.cfg = cfg or DocFixConfig()
        self.accepted = accepted if accepted is not None else AcceptedStore(run.dir / "doc_accepted.json")
        self.critic_budget = critic_budget
        self.budget = None                                       # the budget the EARS writer's calls in a rewrite are charged to
        self.by_check: dict[str, list[Problem]] = {}
        self.ranking: Ranking | None = None
        self.check_runs: Counter = Counter()                     # check name -> how many times it ran (the loop reruns only the affected ones)
        self.critic_stats = CriticStats()
        self.fix_log: list[dict] = []                            # one entry per fix tried: rung, kind, types of the targeted issues
        self.tried: dict[str, set[int]] = {}                     # problem key -> the rungs tried on it
        self._lock = asyncio.Lock()

    # -- numbers ------------------------------------------------------------------------------------------------------------------
    @property
    def derived(self) -> Derived:
        return self.model.derive(self.cfg)

    def severity(self) -> float:
        return sum(i.severity for i in self.ranking.issues) if self.ranking else 0.0

    def _rank(self, by_check: dict[str, list[Problem]]) -> Ranking:
        return rank([p for name in CHECKS for p in by_check.get(name, ())], self.accepted, self.cfg.issues)

    def _run(self, name: str, model: DocModel, d: Derived, cells=None) -> list[Problem]:
        self.check_runs[name] += 1
        return run_check(name, model, d, self.cfg, cells)

    def _recheck(self, base: dict[str, list[Problem]], model: DocModel, d: Derived, names, cells: set[str] | None) -> dict[str, list[Problem]]:
        out = dict(base)
        for name in names:
            if name in PER_CELL and cells is not None:
                out[name] = [p for p in out.get(name, ()) if p.subjects[0] not in cells] + self._run(name, model, d, cells)
            else:
                out[name] = self._run(name, model, d)
        return out

    def start(self, state=None) -> Ranking:
        """The first full run of every check on the loaded model."""
        d = self.derived
        self.by_check = {name: self._run(name, self.model, d) for name in CHECKS}
        self.ranking = self._rank(self.by_check)
        if state is not None:
            self.sync_state(state)
        return self.ranking

    def _sync(self, state) -> None:
        r = self.ranking
        issues = [Issue(i.id, i.line(), i.severity, r.evidence_text(i, 40)) for i in r.issues]
        issues += [Issue(i.id, i.line(), i.severity, r.evidence_text(i, 40), status="accepted") for i in r.accepted]
        state.set_issues(issues)

    def sync_state(self, state) -> None:
        if self.ranking is not None:
            self._sync(state)

    # -- the critic -----------------------------------------------------------------------------------------------------------------
    async def review(self, state=None, cells: list[str] | None = None, force: bool = False) -> CriticStats:
        """The critic on ``cells`` (default: every cell with statements, in rank order)."""
        if not self.cfg.critic:
            return CriticStats()
        d = self.derived
        order = cells if cells is not None else rank_cells(self.model, d, self.ranking.issues if self.ranking else [])
        st = await review_cells(self.llm, self.model, d, order, self.cfg, self.critic_budget, self.prompt_dir, force)
        self.critic_stats.reviewed += [c for c in st.reviewed if c not in self.critic_stats.reviewed]
        self.critic_stats.skipped.update(st.skipped)
        self.critic_stats.dropped += st.dropped
        self.critic_stats.calls += st.calls
        self.by_check = self._recheck(self.by_check, self.model, d, ("critic",), set(order) if cells is not None else None)
        self.ranking = self._rank(self.by_check)
        if state is not None:
            self.sync_state(state)
        return st

    def critic_counts(self) -> tuple[int, int]:
        d = self.derived
        total = len(rank_cells(self.model, d, []))
        return len([c for c in self.model.critic if c in d.docs]), total

    # -- lookups ----------------------------------------------------------------------------------------------------------------------
    def issues_for(self, blocks=(), cells=(), rows=(), issue_ids=()) -> list:
        """The open issues about these blocks, cells or rows (or named by id)."""
        out = []
        by_row = {c.id: c.row for c in self.derived.doc.cells}
        for i in self.ranking.issues if self.ranking else []:
            if i.id in issue_ids or set(blocks) & set(i.blocks) or set(cells) & set(i.subjects) or set(rows) & ({by_row.get(s, s) for s in i.subjects}):
                out.append(i)
        return out

    @staticmethod
    def kind_of(issue) -> str:
        return next(iter(issue.types))

    def _tried_for(self, issue) -> set[int]:
        return set().union(*(self.tried.get(p.key, set()) for p in issue.problems)) if issue.problems else set()

    def ladder_check(self, rung: int, issues: list, why_not_smaller: str | None) -> str | None:
        """None when the fix may be made now, else why not (the text goes back to the model)."""
        if rung == 5:
            return self.hld_gate()
        if rung == 1 or why_not_smaller and why_not_smaller.strip():
            return None
        lines = []
        for i in issues:
            applicable = RUNGS.get(self.kind_of(i), (rung,))
            missing = [r for r in applicable if r < rung and r not in self._tried_for(i)]
            if missing:
                lines.append(f"  {i.id} ({self.kind_of(i)}): try {fixes.RUNG_TOOL[missing[0]]} first")
        if lines:
            return ("not applied: a smaller fix has not been tried for this issue (move a block < change a slice < rewrite a cell < reorder columns < change the HLD):\n"
                    + "\n".join(lines) + "\nTry that fix, or give why_not_smaller (one line) if it cannot apply here.")
        return None

    def recurring(self) -> dict[str, int]:
        """Kind of issue -> smaller fixes made on issues of that kind, for the kinds that still have an open issue."""
        open_kinds = {self.kind_of(i) for i in self.ranking.issues} if self.ranking else set()
        n = Counter(t for f in self.fix_log if f["rung"] < 5 for t in set(f["types"]))
        return {t: c for t, c in n.items() if t in open_kinds}

    def hld_gate(self) -> str | None:
        rec = self.recurring()
        if any(c >= self.cfg.hld_recurrence for c in rec.values()):
            return None
        have = ", ".join(f"{t} x{c}" for t, c in sorted(rec.items())) or "none"
        return (f"not applied: the HLD changes only when the same kind of issue keeps recurring after smaller fixes ({self.cfg.hld_recurrence} smaller fixes on "
                f"issues of one kind that are still open). Smaller fixes so far on kinds that are still open: {have}.")

    # -- the one pipeline of every fix --------------------------------------------------------------------------------------------------
    async def apply(self, kind: str, rung: int, make: Callable, reason: str, state, agent: str, targets: dict, accept: list[dict] | None = None,
                    why_not_smaller: str | None = None, rewrite_issue_ids=()) -> str:
        reason = clean_reason(reason)
        if not reason:
            return "error: a reason is required: one line saying why."
        async with self._lock:
            if self.ranking is None:
                return "error: the checks have not run yet."
            before, before_issues = self.severity(), {i.id: i for i in self.ranking.issues}
            named = set(targets.get("issue_ids", ()))
            target_issues = [i for i in self.issues_for(**targets) if i.id in named or rung not in RUNG_KINDS or self.kind_of(i) in RUNG_KINDS[rung]]
            refused = self.ladder_check(rung, target_issues, why_not_smaller)
            if refused:
                return refused
            try:
                fix = make(self.model)
                if inspect.isawaitable(fix):
                    fix = await fix
            except FixError as e:
                return f"error: {e}"
            new = fix.model
            d = new.derive(self.cfg)
            changed = prune(new, d)
            cells = None if fix.link_cells is None else set(fix.link_cells) | set(fix.critic_cells or ()) | changed
            by = self._recheck(self.by_check, new, d, fix.checks, cells)
            result = self._rank(by)
            self._note_attempt(kind, rung, target_issues)
            prior: dict = {}
            for a in accept or []:
                issue = next((i for i in result.issues if i.id == a["issue_id"]), None)
                why = clean_reason(a.get("reason"))
                if issue is None or not why:
                    self._restore(prior)
                    return f"error: not applied: accept of {a['issue_id']} " + ("gives no reason" if issue is not None else
                                                                               f"would not be open after this fix (open then: {', '.join(i.id for i in result.issues[:8]) or 'none'})") + "."
                prior.setdefault(issue.id, self.accepted.records.get(issue.id))
                self.accepted.accept(issue, why, self.cfg.issues)
            if prior:
                result = self._rank(by)
            after = sum(i.severity for i in result.issues)
            worse = sorted((i for i in result.issues if i.id not in before_issues or i.severity > before_issues[i.id].severity + 1e-9),
                           key=lambda i: (-(i.severity - (before_issues[i.id].severity if i.id in before_issues else 0.0)), i.id))
            common = {"rung": rung, "summary": fix.summary, "targets": {k: sorted(v) for k, v in targets.items() if v},
                      "why_not_smaller": clean_reason(why_not_smaller) or None}
            if after > before + self.cfg.max_increase:
                self._restore(prior)
                self._log(state, agent, kind, reason, before, after, kept=False, reverted=True, worse=[i.id for i in worse[:10]], **common)
                lines = "\n".join(f"  {i.line()}" for i in worse[:MAX_ISSUE_LINES])
                return (f"fix NOT applied (reverted): {fix.summary}. Total severity would go {before:.1f} -> {after:.1f}. The doc is unchanged. New or worse issues:\n{lines}\n"
                        'If these are fine, call the tool again with accept=[{"issue_id": <id>, "reason": <why it is fine>}, ...]; otherwise choose another fix.')
            self.model, self.by_check, self.ranking = new, by, result
            if state is not None:
                self._sync(state)
            resolved = [i for i in before_issues if i not in {x.id for x in result.issues}][:20]
            self._log(state, agent, kind, reason, before, after, kept=True, resolved=resolved, worse=[i.id for i in worse[:10]], accepted=[a["issue_id"] for a in accept or []],
                      **common)
            return self._report(fix.summary, before, after, before_issues, result, worse, reason)

    def _note_attempt(self, kind: str, rung: int, issues: list) -> None:
        self.fix_log.append({"kind": kind, "rung": rung, "types": sorted({self.kind_of(i) for i in issues})})
        for i in issues:
            for p in i.problems:
                self.tried.setdefault(p.key, set()).add(rung)

    def _restore(self, prior: dict) -> None:
        for iid, rec in prior.items():
            if rec is None:
                self.accepted.forget(iid)
            else:
                self.accepted.records[iid] = rec
                self.accepted.save()

    def _log(self, state, agent: str, kind: str, reason: str, before: float, after: float, **data) -> dict:
        rec = {"agent": agent, "reason": reason, "severity_before": round(before, 4), "severity_after": round(after, 4), **data}
        rec = state.log_action(kind, **rec) if state is not None else {"n": len(self.fix_log), "kind": kind, **rec}
        with open(self.run.dir / "doc_actions.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        self.run.append_note(agent, getattr(state, "step", 0), f"action {rec.get('n')}: {kind}",
                             f"{reason}\n(total severity {before:.1f} -> {after:.1f}" + (", kept" if data.get("kept", True) else ", NOT applied") + ")")
        return rec

    @staticmethod
    def _report(summary: str, before: float, after: float, before_issues: dict, result: Ranking, worse: list, reason: str) -> str:
        now = {i.id: i for i in result.issues}
        resolved = [i for iid, i in before_issues.items() if iid not in now]
        lower = [(before_issues[iid], i) for iid, i in now.items() if iid in before_issues and i.severity < before_issues[iid].severity - 1e-9]
        lines = [f"applied: {summary}. Reason: {reason}", f"total severity {before:.1f} -> {after:.1f}; open issues {len(before_issues)} -> {len(now)}"]
        lines += [f"  resolved: {i.id} (was severity {i.severity:.1f}, {i.summary})" for i in resolved[:5]]
        lines += [f"  lower: {a.id} {a.severity:.1f} -> {b.severity:.1f}" for a, b in lower[:5]]
        lines += [f"  new or worse: {i.line()}" for i in worse[:5]]
        return "\n".join(lines)

    # -- the fixes (tools call these) ---------------------------------------------------------------------------------------------------
    async def move_block(self, block: str, to_cell: str, reason: str, state=None, agent: str = "main", keep_reference: bool = False, accept=None) -> str:
        return await self.apply("move_block", 1, lambda m: fixes.move_block(m, block, to_cell, keep_reference), reason, state, agent, {"blocks": [block]}, accept)

    async def reslice(self, block: str, mode: str, reason: str, state=None, agent: str = "main", accept=None, why_not_smaller=None) -> str:
        return await self.apply("reslice", 2, lambda m: fixes.reslice(m, block, mode), reason, state, agent, {"blocks": [block]}, accept, why_not_smaller)

    async def reorder_columns(self, row: str, order: list[str], reason: str, state=None, agent: str = "main", accept=None, why_not_smaller=None) -> str:
        return await self.apply("reorder_columns", 4, lambda m: fixes.reorder_columns(m, row, order), reason, state, agent, {"rows": [row]}, accept, why_not_smaller)

    async def edit_hld(self, patch: dict, reason: str, state=None, agent: str = "main", accept=None) -> str:
        return await self.apply("edit_hld", 5, lambda m: fixes.edit_hld(m, patch), reason, state, agent, {}, accept)

    async def rewrite_cell(self, cell: str, issue_ids: list[str], reason: str, state=None, agent: str = "main", accept=None, why_not_smaller=None) -> str:
        """Rung 3: the EARS writer writes the cell's requirements again, told what the issues say; the critic reviews the new statements."""
        issues = [self.ranking.get(i) for i in issue_ids] if self.ranking else []
        if any(i is None for i in issues):
            return f"error: no issue {next(i for i, x in zip(issue_ids, issues) if x is None)!r}. Open: " + ", ".join(i.id for i in self.ranking.issues[:10])
        texts = [f"{p.summary}" + (f" ({'; '.join(p.detail['messages'][:3])})" if p.detail.get("messages") else "") for i in issues for p in i.problems][:12]

        async def make(model: DocModel) -> fixes.Fix:
            d = model.derive(self.cfg)
            doc = d.docs.get(cell)
            if doc is None or not [i for i in doc.items if i.kind != "reference"]:
                raise FixError(f"{cell!r} is not a cell with code. Cells: {', '.join(c.id for c in d.cells[:12])}")
            new = model.copy()
            owner = {i.id: cid for cid, dd in d.docs.items() for i in dd.items if i.kind != "reference"}
            prev = new.stmts.get(cell)
            tops = (new.top.texts[doc.cell.row][0], " ".join(new.top.texts[doc.cell.column]))
            out = await write_cell(self.llm, doc, tops, owner, self.cfg.requirements, self.budget, self.prompt_dir, issues=texts,
                                   previous=prev.statements if prev is not None and prev.source != "stub" else None)
            new.stmts[cell] = out
            nd = new.derive(self.cfg)
            await review_cells(self.llm, new, nd, [cell], self.cfg, self.critic_budget, self.prompt_dir, force=True) if self.cfg.critic else None
            return fixes.Fix(new, f"rewrote the requirements of {cell} ({out.source})", ("link", "critic"), {cell}, {cell})
        return await self.apply("rewrite_cell", 3, make, reason, state, agent, {"cells": [cell], "issue_ids": list(issue_ids)}, accept, why_not_smaller)

    def accept(self, issue_id: str, reason: str, state=None, agent: str = "main") -> str:
        reason = clean_reason(reason)
        if not reason:
            return "error: a reason is required: why is the doc correct as it is?"
        if self.ranking is None:
            return "error: the checks have not run yet."
        issue = self.ranking.get(issue_id)
        if issue is None or issue in self.ranking.accepted:
            if issue is not None:
                return f"error: {issue_id} is already accepted."
            return f"error: no open issue {issue_id!r}. Open: {', '.join(i.id for i in self.ranking.issues[:10]) or 'none'}"
        before = self.severity()
        self.accepted.accept(issue, reason, self.cfg.issues)
        self.ranking = self._rank(self.by_check)
        if state is not None:
            self._sync(state)
        after = self.severity()
        self._log(state, agent, "accept", reason, before, after, issue=issue_id, summary=issue.summary, kept=True, rung=0)
        return (f"accepted {issue_id} ({issue.summary}). It stays hidden while its evidence stays similar. Total severity {before:.1f} -> {after:.1f}; "
                f"{len(self.ranking.issues)} open issues.")

    # -- text ------------------------------------------------------------------------------------------------------------------------
    def status_numbers(self) -> dict:
        d = self.derived
        changed = self.model.changed_blocks()
        bad = {p.blocks[0] for p in self.by_check.get("coverage", ()) if p.blocks}
        reviewed, total = self.critic_counts()
        return {"coverage_pct": round(100 * (1 - len(bad & set(changed)) / len(changed))) if changed else 100,
                "order_violations": len(self.by_check.get("order", ())), "critic_reviewed": reviewed, "critic_cells": total, "cells": len(d.cells)}

    def prefixes(self) -> dict[str, str]:
        return cell_prefixes(self.model, self.derived)
