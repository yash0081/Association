"""The row model of one row-loop run: change it (create rows, assign triggers, merge rows, mark shared blocks), keep the traces, the
checks and the rankings current, accept issues.

Every change goes through ``_commit``: the new ``RowModel`` replaces the old one, the trace index is *derived* (a mark only drops the
cached traces that hold the newly marked block; assigning and merging change no trigger trace), the checks (rows/checks.py) and the
rankings (trigger groups, shared candidates) are recomputed, the loop state gets the ranked issues, the model is saved as the next
version under ``<run>/rows/``, and the action is logged with the total severity before and after (``state.actions`` and
``<run>/row_actions.jsonl``) and noted in notes.md. The result text tells the model what changed.
"""
from __future__ import annotations

import difflib
import json
import re
import threading
from dataclasses import replace

from harness.state import Issue
from issues import AcceptedStore, rank
from reach import successors

from .checks import RowCheck, check_rows
from .config import RowConfig
from .model import MARKING_TYPES, ROW_TYPES, TRACED_TYPES, Row, RowError, RowModel, TriggerInfo
from .rank import SharedCandidate, TriggerGroup, group_triggers, shared_candidates
from .trace import TraceIndex
from .triggers import trigger_infos

MAX_REASON = 300


def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:MAX_REASON]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "row"


def kblocks(n: int) -> str:
    return f"~{n / 1000:.1f}k" if n >= 1000 else f"~{n}"


class RowSession:
    def __init__(self, repo, run, cfg: RowConfig | None = None, changed=(), triggers: dict[str, TriggerInfo] | None = None,
                 accepted: AcceptedStore | None = None, succ=None):
        self.repo, self.run, self.cfg = repo, run, cfg or RowConfig()
        self.triggers = triggers if triggers is not None else trigger_infos(repo)
        self.changed = frozenset(changed)
        self.accepted = accepted if accepted is not None else AcceptedStore(run.dir / "row_accepted.json")
        self.model = RowModel()
        self.version = 0
        self.index = TraceIndex(succ or successors(repo.graph, repo.facts.hubs.is_hub))
        self.marks: dict[str, dict] = {}                 # marked block -> {"kind", "reason"}
        self.reviewed: dict[str, str] = {}               # shared candidates the agent decided are not shared -> reason
        self.hints: dict[str, dict] = {}                 # group key -> a first-pass proposal that was not confident enough to apply
        self.first_pass: list[dict] = []
        self.changes: list[dict] = []
        self._lock = threading.RLock()
        self.check: RowCheck | None = None
        self.groups: list[TriggerGroup] = []             # every trigger group, by score
        self.open_groups: list[TriggerGroup] = []        # the groups of the triggers that are still in no row, by score
        self.candidates: list[SharedCandidate] = []      # undecided shared candidates, by score
        self._refresh()

    # -- numbers ----------------------------------------------------------------------------------------------------------------
    def severity(self) -> float:
        return sum(i.severity for i in self.check.ranking.issues)

    def unassigned(self) -> list[str]:
        have = self.model.assigned()
        return [b for b in sorted(self.triggers) if b not in have]

    def high_candidates(self) -> list[SharedCandidate]:
        return [c for c in self.candidates if c.score > self.cfg.shared_score_threshold]

    def status_parts(self) -> list[str]:
        un = self.unassigned()
        parts = [f"rows {len(self.model.traced)}",
                 f"unassigned {len(un)} triggers" + (f" ({kblocks(len(self.index.union(un)))} blocks)" if un else "")]
        oi = self.check.ranking.issues
        parts.append(f"{len(oi)} issues" + (f", top sev {oi[0].severity:g}" if oi else ""))
        hi = len(self.high_candidates())
        parts.append(f"shared candidates {len(self.candidates)} undecided" + (f" ({hi} above score {self.cfg.shared_score_threshold:g})" if self.candidates else ""))
        return parts

    def status_line(self) -> str:
        return " | ".join(self.status_parts())

    def complete(self) -> bool:
        return not self.unassigned() and not [i for i in self.check.ranking.issues if i.severity > self.cfg.severity_threshold] \
            and not self.high_candidates()

    # -- recompute ----------------------------------------------------------------------------------------------------------------
    def _refresh(self, state=None) -> dict:
        marked = self.model.marked()
        dropped = 0
        if marked != self.index.marked:
            self.index, dropped = self.index.derive(marked)
        self.check = check_rows(self.model, self.triggers, self.index, self.cfg.check, self.accepted)
        have = self.model.assigned()
        self.groups = group_triggers(self.triggers, self.index, self.changed)
        self.open_groups = group_triggers({b: t for b, t in self.triggers.items() if b not in have}, self.index, self.changed)
        self.candidates = [c for c in shared_candidates(self.model, self.index, self.changed, self.cfg.min_spread) if c.block not in self.reviewed]
        if state is not None:
            self._sync_state(state)
        return {"dropped_traces": dropped}

    def _sync_state(self, state) -> None:
        r, lim = self.check.ranking, self.cfg.check.issues.evidence_lines
        issues = [Issue(i.id, i.line(), i.severity, r.evidence_text(i, lim)) for i in r.issues]
        issues += [Issue(i.id, i.line(), i.severity, r.evidence_text(i, lim), status="accepted") for i in r.accepted]
        state.set_issues(issues)

    def sync_state(self, state) -> None:
        with self._lock:
            self._sync_state(state)

    # -- looking things up ---------------------------------------------------------------------------------------------------------
    def row_ref(self, ref: str) -> Row | None:
        ref = (ref or "").strip()
        m = self.model
        if m.get(ref):
            return m.get(ref)
        for r in m.rows:
            if r.name.strip().casefold() == ref.casefold() or r.id == slug(ref):
                return r
        return None

    def row_help(self, ref: str) -> str:
        ids = [r.id for r in self.model.rows]
        near = difflib.get_close_matches(ref, ids + [r.name for r in self.model.rows], 4, 0.4)
        return f"no row {ref!r}." + (f" Similar: {', '.join(near)}." if near else "") + (f" Rows: {', '.join(ids)}." if ids else " There are no rows yet: create_row first.")

    def group_of(self, key: str) -> TriggerGroup | None:
        return next((g for g in self.groups if g.key == key), None)

    def resolve_target(self, target: str) -> tuple[list[str], str]:
        """A trigger block id or a group key -> (trigger ids, '') or ([], an error text)."""
        target = (target or "").strip()
        if target in self.triggers:
            return [target], ""
        g = self.group_of(target)
        if g is not None:
            return list(g.triggers), ""
        near = difflib.get_close_matches(target, list(self.triggers) + [g.key for g in self.groups], 4, 0.4)
        return [], f"error: {target!r} is neither a trigger nor a trigger group." + (f" Similar: {', '.join(near)}." if near else
                                                                                       " Groups look like kind:prefix, e.g. " + (self.groups[0].key if self.groups else "http_route:/users"))

    def unique_id(self, name: str, taken: set[str] | None = None) -> str:
        base, n, used = slug(name), 1, {r.id for r in self.model.rows} | (taken or set())
        rid = base
        while rid in used:
            n += 1
            rid = f"{base}_{n}"
        return rid

    # -- committing a change ---------------------------------------------------------------------------------------------------------
    def _commit(self, new: RowModel, state, agent: str, kind: str, reason: str, what: str, **data) -> str:
        before_issues = {i.id: i for i in self.check.ranking.issues}
        before = self.severity()
        before_groups = {g.key: g.score for g in self.groups}
        self.model = new
        self.version += 1
        stats = self._refresh(state)
        self._save()
        after = self.severity()
        self._log(state, agent, kind, reason, before, after, what=what, **data)
        now = {i.id: i for i in self.check.ranking.issues}
        resolved = [i for iid, i in before_issues.items() if iid not in now]
        worse = [i for iid, i in now.items() if iid not in before_issues or i.severity > before_issues[iid].severity + 1e-9]
        n = self.cfg.report_lines
        lines = [f"{what}. Reason: {reason}", f"{self.status_line()}", f"total severity {before:.1f} -> {after:.1f}; issues {len(before_issues)} -> {len(now)}"
                 + (f"; trigger traces recomputed: {stats['dropped_traces']}" if stats["dropped_traces"] else "")]
        lines += [f"  resolved: {i.id} (was severity {i.severity:.1f}, {i.summary})" for i in resolved[:n]]
        lines += [f"  new or worse: {i.line()}" for i in worse[:n]]
        moved = [(g.key, before_groups[g.key], g.score) for g in self.groups if g.key in before_groups and abs(g.score - before_groups[g.key]) > 1e-9]
        lines += [f"  group score {k}: {a:.1f} -> {b:.1f}" for k, a, b in moved[:n]]
        return "\n".join(lines)

    def _save(self) -> None:
        d = self.run.dir / "rows"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"rows.v{self.version:04d}.json").write_text(json.dumps(
            {"version": self.version, **self.model.to_json(), "marks": self.marks, "reviewed": self.reviewed}, indent=1, sort_keys=True) + "\n",
            encoding="utf8")

    def _log(self, state, agent: str, kind: str, reason: str, before: float, after: float, **data) -> dict:
        rec = state.log_action(kind, agent=agent, reason=reason, severity_before=round(before, 4), severity_after=round(after, 4),
                               model_version=self.version, **data)
        with open(self.run.dir / "row_actions.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        self.run.append_note(agent, state.step, f"action {rec['n']}: {kind}", f"{reason}\n(total severity {before:.1f} -> {after:.1f})")
        self.changes.append({"version": self.version, "step": state.step, "agent": agent, "kind": kind, "reason": reason})
        return rec

    # -- the row tools' operations -------------------------------------------------------------------------------------------------------
    def create_row(self, name: str, type: str, description: str, state, agent: str = "main") -> str:
        name, description = clean(name), clean(description)
        if not name:
            return "error: a row needs a name."
        if type not in ROW_TYPES:
            return f"error: type {type!r} is not one of {', '.join(ROW_TYPES)}."
        with self._lock:
            old = self.row_ref(name)
            if old is not None:
                return f"error: row {old.id!r} ({old.name}) already exists; assign triggers to it, or pick another name."
            row = Row(self.unique_id(name), name, type, (), description)
            try:
                new = RowModel(self.model.rows + (row,))
            except RowError as e:
                return f"error: {e}"
            return self._commit(new, state, agent, "create_row", description or f"new {type} row", f"created row {row.id} ({type}): {name}", row=row.id)

    def _move(self, rows: list[Row], triggers: list[str], dest: str) -> tuple[list[Row], list[str]]:
        moved = []
        out = []
        for r in rows:
            if r.id == dest:
                out.append(replace(r, triggers=r.triggers + tuple(t for t in triggers if t not in r.triggers)))
                continue
            keep = tuple(t for t in r.triggers if t not in triggers)
            moved += [f"{t} (from {r.id})" for t in r.triggers if t in triggers]
            out.append(replace(r, triggers=keep) if len(keep) != len(r.triggers) else r)
        return out, moved

    def assign(self, target: str, row: str, reason: str, state, agent: str = "main") -> str:
        reason = clean(reason)
        if not reason:
            return "error: a reason is required: one line saying why these triggers belong to that row."
        with self._lock:
            ids, err = self.resolve_target(target)
            if err:
                return err
            r = self.row_ref(row)
            if r is None:
                return "error: " + self.row_help(row)
            if r.type not in TRACED_TYPES:
                return f"error: row {r.id!r} is a {r.type} row: it marks shared blocks (mark_shared); triggers go to capability or system rows."
            already = [t for t in ids if t in r.triggers]
            ids = [t for t in ids if t not in r.triggers]
            if not ids:
                return f"nothing to do: {'that trigger is' if len(already) == 1 else 'all ' + str(len(already)) + ' triggers are'} already in row {r.id}."
            rows, moved = self._move(list(self.model.rows), ids, r.id)
            new = RowModel(tuple(rows))
            what = f"assigned {len(ids)} trigger(s) to row {r.id} ({target})" + (f"; moved: {', '.join(moved[:self.cfg.report_lines])}" if moved else "")
            return self._commit(new, state, agent, "assign", reason, what, row=r.id, target=target, triggers=ids, moved=len(moved))

    def merge_row(self, a: str, b: str, reason: str, state, agent: str = "main") -> str:
        reason = clean(reason)
        if not reason:
            return "error: a reason is required: one line saying why the rows are one."
        with self._lock:
            ra, rb = self.row_ref(a), self.row_ref(b)
            if ra is None or rb is None:
                return "error: " + self.row_help(a if ra is None else b)
            if ra.id == rb.id:
                return "error: those are the same row."
            if (ra.type in TRACED_TYPES) != (rb.type in TRACED_TYPES):
                return f"error: cannot merge a {ra.type} row with a {rb.type} row: one has triggers, the other marks blocks."
            ta, tb = self.index.row(ra), self.index.row(rb)
            merged = replace(ra, triggers=ra.triggers + tuple(t for t in rb.triggers if t not in ra.triggers),
                             blocks=ra.blocks + tuple(x for x in rb.blocks if x not in ra.blocks))
            rows = [merged if r.id == ra.id else r for r in self.model.rows if r.id != rb.id]
            for blk in rb.blocks:
                if blk in self.marks:
                    self.marks[blk]["kind"] = ra.type
            new = RowModel(tuple(rows))
            both = len(ta & tb)
            moved = f"{len(rb.triggers)} triggers" if rb.type in TRACED_TYPES else f"{len(rb.blocks)} blocks"
            what = (f"merged row {rb.id} into {ra.id} ({moved} moved; traces {len(ta)} + {len(tb)} blocks, {both} in common)"
                    + (f"; {ra.id} stays {ra.type}" if ra.type != rb.type else ""))
            return self._commit(new, state, agent, "merge_row", reason, what, a=ra.id, b=rb.id, overlap=both)

    def mark_shared(self, block: str, kind: str, reason: str, state, agent: str = "main") -> str:
        reason = clean(reason)
        if not reason:
            return "error: a reason is required: one line saying why this block is shared (or why it is not)."
        if kind not in (*MARKING_TYPES, "none"):
            return f"error: kind must be foundation, cross_cutting or none (not shared: it stays in the traces), not {kind!r}."
        block = (block or "").strip()
        with self._lock:
            if block in self.triggers:
                return f"error: {block} is a trigger (an entry point); assign it to a row. Only blocks inside traces are marked."
            known = block in self.repo.blocks or block in self.model.marked() or block in self.index.union(t for r in self.model.traced for t in r.triggers)
            if not known:
                near = self.repo.similar_blocks(block) if hasattr(self.repo, "similar_blocks") else []
                return f"error: unknown block {block!r}." + (f" Did you mean: {', '.join(near)}" if near else "")
            current = next((r for r in self.model.rows if block in r.blocks), None)
            if kind == "none":
                if current is not None:
                    return f"error: {block} is marked {current.type}; mark it with the other kind to move it."
                before = self.severity()
                self.reviewed[block] = reason
                self._refresh(state)
                self._log(state, agent, "review_shared", reason, before, self.severity(), block=block)
                return (f"{block} stays in the traces (decided: not shared). Reason: {reason}\n{self.status_line()}")
            if current is not None and current.type == kind:
                return f"{block} is already marked {kind}."
            rows = list(self.model.rows)
            dest = next((r for r in rows if r.type == kind), None)
            if dest is None:
                dest = Row(self.unique_id(kind), "Foundation" if kind == "foundation" else "Cross-cutting", kind, (), "")
                rows.append(dest)
            rows = [replace(r, blocks=tuple(x for x in r.blocks if x != block)) if block in r.blocks else r for r in rows]
            rows = [replace(r, blocks=r.blocks + (block,)) if r.id == dest.id else r for r in rows]
            affected = [r.id for r in self.model.traced if block in self.index.row(r)]
            self.marks[block] = {"kind": kind, "reason": reason}
            self.reviewed.pop(block, None)
            what = (f"marked {block} {kind} (row {dest.id}): left out of every trace" + (f"; was in the traces of rows {', '.join(affected)}" if affected else
                                                                                     "; it was in no row's trace"))
            return self._commit(RowModel(tuple(rows)), state, agent, "mark_shared", reason, what, block=block, shared_kind=kind, rows=affected)

    def accept(self, issue_id: str, reason: str, state, agent: str = "main") -> str:
        reason = clean(reason)
        if not reason:
            return "error: a reason is required: why is this real structure and not a mistake?"
        with self._lock:
            ranking = self.check.ranking
            issue = ranking.get(issue_id)
            if issue is None:
                return f"error: no open issue {issue_id!r}. Open: {', '.join(i.id for i in ranking.issues[:10]) or 'none'}"
            if issue in ranking.accepted:
                return f"error: {issue_id} is already accepted."
            before = self.severity()
            self.accepted.accept(issue, reason, self.cfg.check.issues)
            self.check.ranking = rank(self.check.problems, self.accepted, self.cfg.check.issues)
            self._sync_state(state)
            after = self.severity()
            self._log(state, agent, "accept", reason, before, after, issue=issue_id, summary=issue.summary)
        return (f"accepted {issue_id} ({issue.summary}). It stays hidden while its evidence stays similar; if the evidence changes a lot it "
                f"comes back. Total severity {before:.1f} -> {after:.1f}; {len(self.check.ranking.issues)} open issues.")

    # -- first pass --------------------------------------------------------------------------------------------------------------------
    def apply_first_pass(self, proposals: list[dict], state, agent: str = "first_pass") -> str:
        """Apply a batch of confident proposals ``{group, row, type, description, confidence}`` in one commit: the rows are created (or
        reused when a row of that name exists) and the group's triggers that are in no row yet go to them."""
        with self._lock:
            rows = list(self.model.rows)
            have = self.model.assigned()
            applied = []
            for p in proposals:
                g = self.group_of(p["group"])
                if g is None:
                    continue
                trig = [t for t in g.triggers if t not in have]
                if not trig:
                    continue
                row = next((r for r in rows if r.name.strip().casefold() == p["row"].strip().casefold() or r.id == slug(p["row"])), None)
                if row is None:
                    row = Row(self.unique_id(p["row"], {r.id for r in rows}), clean(p["row"]), p["type"], (), clean(p.get("description")))
                    rows.append(row)
                if row.type not in TRACED_TYPES:
                    continue
                rows = [replace(r, triggers=r.triggers + tuple(trig)) if r.id == row.id else r for r in rows]
                have.update({t: (row.id,) for t in trig})
                applied.append({"group": g.key, "row": row.id, "triggers": len(trig), "confidence": p.get("confidence")})
            if not applied:
                return "nothing applied"
            what = f"first pass applied {len(applied)} confident proposal(s): " + "; ".join(f"{a['group']} -> {a['row']}" for a in applied[:self.cfg.report_lines])
            return self._commit(RowModel(tuple(rows)), state, agent, "first_pass", "cheap-tier proposals at or above the confidence threshold",
                                what, applied=applied)
