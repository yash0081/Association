"""The component model of one column-loop run: write it, apply the rules (Phase 14), run the checker (Phase 15), edit it, accept issues.

Phase A writes the whole model (``write``); Phase B changes it with patches (``edit``) and accepts issues (``accept``). Every change
re-applies the rules to all blocks and reruns the checker (a full rerun: it is fast enough, see the checker's tests; accepting an issue
only re-ranks, because no problem changes), saves the model as the next version under ``<run>/components/`` and gives the loop state
the ranked issues and the abstraction line.

A model that does not validate is refused with every problem listed. Phase B's guard: a patch whose result would raise the total
severity of the open issues by more than ``max_increase_pct`` percent is NOT applied (nothing is saved or changed) and the tool says
which issues would be new or worse, unless the call accepts those issues with a reason (``accept``): they are then hidden by the
accepted-issue filter, the total is recomputed without them and the patch is kept if it is now within the limit. Every action is
logged in the state (``state.actions``) and in ``<run>/actions.jsonl`` with the total severity before and after.
"""
from __future__ import annotations

import json
import re
import threading
from types import SimpleNamespace

from checker import CheckerConfig, check, weighted_edges
from components import ComponentModel, ModelError, ModelStore, apply_patch, apply_rules
from harness.state import Issue
from issues import AcceptedStore, IssueConfig, rank

MAX_REASON = 300
MAX_ISSUE_LINES = 10                  # issue lines a tool result lists; the rest is only counted


def clean_reason(reason: str | None) -> str:
    return re.sub(r"\s+", " ", reason or "").strip()[:MAX_REASON]


class ModelSession:
    def __init__(self, repo, run, cfg: CheckerConfig | None = None, accepted: AcceptedStore | None = None):
        self.repo, self.run, self.cfg = repo, run, cfg
        self.accepted = accepted if accepted is not None else AcceptedStore(run.dir / "accepted.json")
        self.store = ModelStore(run.dir / "components")
        self.model: ComponentModel | None = None
        self.applied = None
        self.result = None                                     # the checker's CheckResult for ``model``
        self.changes: list[dict] = []                          # one entry per saved version: version, step, reason, summary
        self._blocks = None
        self._edges = None
        self._lock = threading.RLock()

    # -- what the rules and the checker read -------------------------------------------------------------------------------
    @property
    def blocks(self) -> list:
        if self._blocks is None:
            self._blocks = [SimpleNamespace(id=b["id"], file=path, name_path=b["name_path"])
                            for path, rec in self.repo.index.records.items() for b in rec.blocks]
        return self._blocks

    @property
    def edges(self) -> list:
        if self._edges is None:
            self._edges = weighted_edges(self.repo.graph)
        return self._edges

    @property
    def issue_cfg(self) -> IssueConfig:
        return self.cfg.issues if self.cfg else IssueConfig()

    @property
    def complete(self) -> bool:
        """A model exists that passed validation and says something: at least one component and one rule."""
        m = self.model
        return m is not None and bool(m.components) and bool(m.rules)

    def severity(self) -> float:
        """Total severity of the open issues (accepted ones are hidden and do not count)."""
        return sum(i.severity for i in self.result.ranking.issues) if self.result else 0.0

    def _run_checker(self, model: ComponentModel):
        applied = apply_rules(model, self.blocks)
        return applied, check(model, applied, self.edges, self.cfg, self.accepted)

    def _sync_state(self, state) -> None:
        r = self.result
        issues = [Issue(i.id, i.line(), i.severity, r.ranking.evidence_text(i, 40)) for i in r.ranking.issues]
        issues += [Issue(i.id, i.line(), i.severity, r.ranking.evidence_text(i, 40), status="accepted") for i in r.ranking.accepted]
        state.set_issues(issues)
        state.abstraction = r.abstraction["text"]

    def sync_state(self, state) -> None:
        with self._lock:
            if self.result is not None:
                self._sync_state(state)

    def _save(self, model: ComponentModel, state, agent: str, reason: str, summary: str, phase: str) -> ComponentModel:
        saved = self.store.save(model, step=f"phase_{phase}:{state.step}")
        self.changes.append({"version": saved.version, "step": state.step, "agent": agent, "reason": reason, "summary": summary})
        self.run.append_note(agent, state.step, f"component model v{saved.version}", f"{reason}\n({summary})")
        return saved

    def _log(self, state, agent: str, kind: str, reason: str, before: float, after: float, note: bool = True, **data) -> dict:
        rec = state.log_action(kind, agent=agent, reason=reason, severity_before=round(before, 4), severity_after=round(after, 4),
                               model_version=self.model.version if self.model else None, **data)
        with open(self.run.dir / "actions.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        if note:
            self.run.append_note(agent, state.step, f"action {rec['n']}: {kind}",
                                 f"{reason}\n(total severity {before:.1f} -> {after:.1f}" + (", kept" if data.get("kept", True) else ", NOT applied") + ")")
        return rec

    # -- Phase A: write the whole model --------------------------------------------------------------------------------------------
    def write(self, data: dict, reason: str, state, agent: str = "main") -> str:
        reason = clean_reason(reason)
        if not reason:
            return "error: a reason is required: one line saying why the model changes."
        try:
            model = ComponentModel.from_dict(data)
        except ModelError as e:
            return "error: the model was not saved.\n" + "\n".join(f"- {p}" for p in e.problems)
        with self._lock:
            applied, result = self._run_checker(model)
            summary = self._diff(self.model, model)
            before = self.severity()
            saved = self._save(model, state, agent, reason, summary, "a")
            self.model, self.applied, self.result = saved, applied, result
            self._sync_state(state)
            self._log(state, agent, "write_model", reason, before, self.severity(), note=False, summary=summary)
        return self._report(saved, applied, result, reason, summary)

    def load_latest(self, state) -> ComponentModel:
        """Phase B on a model written earlier: load the newest saved version, apply the rules, run the checker."""
        with self._lock:
            model = self.store.load()
            self.applied, self.result = self._run_checker(model)
            self.model = model
            self._sync_state(state)
            return model

    # -- Phase B: patches and accepted issues -----------------------------------------------------------------------------------
    def edit(self, patch: dict, reason: str, state, agent: str = "main", accept: list[dict] | None = None,
             max_increase_pct: float | None = 10.0) -> str:
        reason = clean_reason(reason)
        if not reason:
            return "error: a reason is required: one line saying why the model changes."
        with self._lock:
            if self.model is None:
                return "error: there is no component model yet (Phase A writes it)."
            try:
                new, notes = apply_patch(self.model, patch)
            except ModelError as e:
                return "error: the patch was not applied.\n" + "\n".join(f"- {p}" for p in e.problems)
            before_issues = {i.id: i for i in self.result.ranking.issues}
            before = self.severity()
            applied, result = self._run_checker(new)
            prior = {}                                                           # accepted records to put back if the patch goes
            for a in accept or []:
                issue = next((i for i in result.ranking.issues if i.id == a["issue_id"]), None)
                reason_a = clean_reason(a.get("reason"))
                if issue is None or not reason_a:
                    self._restore(prior)
                    why = "gives no reason" if issue is not None else f"would not be open after this patch (open then: {', '.join(i.id for i in result.ranking.issues[:8]) or 'none'})"
                    return f"error: the patch was not applied: accept of {a['issue_id']} {why}."
                prior.setdefault(issue.id, self.accepted.records.get(issue.id))
                self.accepted.accept(issue, reason_a, self.issue_cfg)
            if prior:
                result.ranking = rank(result.problems, self.accepted, self.issue_cfg)
            after = sum(i.severity for i in result.ranking.issues)
            worse = sorted((i for i in result.ranking.issues if i.id not in before_issues or i.severity > before_issues[i.id].severity + 1e-9),
                           key=lambda i: (-(i.severity - (before_issues[i.id].severity if i.id in before_issues else 0.0)), i.id))
            limit = None if max_increase_pct is None else before * (1 + max_increase_pct / 100.0)
            if limit is not None and after > limit + 1e-9:
                self._restore(prior)
                self._log(state, agent, "edit", reason, before, after, kept=False, reverted=True, patch=patch,
                          worse=[i.id for i in worse[:10]])
                pct = f"+{100.0 * (after - before) / before:.0f}%" if before else "from nothing"
                lines = "\n".join(f"  {i.line()}" for i in worse[:MAX_ISSUE_LINES])
                return (f"patch NOT applied (reverted): total severity would go {before:.1f} -> {after:.1f} ({pct}), more than the "
                        f"{max_increase_pct:g}% allowed. The model is unchanged (v{self.model.version}). New or worse issues:\n{lines}\n"
                        "If these are real structure, call edit_component_model again with the same patch and "
                        'accept=[{"issue_id": <id>, "reason": <why it is fine>}, ...]; otherwise change the patch.')
            summary = self._patch_summary(patch, notes)
            saved = self._save(new, state, agent, reason, summary, "b")
            self.model, self.applied, self.result = saved, applied, result
            self._sync_state(state)
            self._log(state, agent, "edit", reason, before, after, note=False, kept=True, patch=patch, accepted=[a["issue_id"] for a in accept or []],
                      resolved=[i for i in before_issues if i not in {x.id for x in result.ranking.issues}][:20], worse=[i.id for i in worse[:10]])
            return self._edit_report(saved, before, after, before_issues, result, worse, reason, summary, notes, [a["issue_id"] for a in accept or []])

    def _restore(self, prior: dict) -> None:
        for iid, rec in prior.items():
            if rec is None:
                self.accepted.forget(iid)
            else:
                self.accepted.records[iid] = rec
                self.accepted.save()

    def accept(self, issue_id: str, reason: str, state, agent: str = "main") -> str:
        reason = clean_reason(reason)
        if not reason:
            return "error: a reason is required: why is this real structure and not a mistake?"
        with self._lock:
            if self.result is None:
                return "error: there is no component model yet."
            issue = self.result.ranking.get(issue_id)
            if issue is None or issue in self.result.ranking.accepted:
                if issue is not None:
                    return f"error: {issue_id} is already accepted."
                return f"error: no open issue {issue_id!r}. Open: {', '.join(i.id for i in self.result.ranking.issues[:10]) or 'none'}"
            before = self.severity()
            self.accepted.accept(issue, reason, self.issue_cfg)
            self.result.ranking = rank(self.result.problems, self.accepted, self.issue_cfg)
            self._sync_state(state)
            after = self.severity()
            self._log(state, agent, "accept", reason, before, after, issue=issue_id, summary=issue.summary)
        return (f"accepted {issue_id} ({issue.summary}). It stays hidden while its evidence stays similar; if the evidence changes a lot it "
                f"comes back. Total severity {before:.1f} -> {after:.1f}; {len(self.result.ranking.issues)} open issues.")

    # -- outputs ----------------------------------------------------------------------------------------------------------------------
    def block_map(self) -> dict[str, str]:
        """block id -> component id, ``conflict(a|b)`` or ``unmapped``."""
        out = {}
        if self.applied is None:
            return out
        for b, r in self.applied.assignments.items():
            out[b] = r.component if r.status == "component" else f"conflict({'|'.join(r.candidates)})" if r.status == "conflict" else "unmapped"
        return out

    # -- text -------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _diff(old: ComponentModel | None, new: ComponentModel) -> str:
        if old is None:
            return f"{len(new.components)} components, {len(new.mappings)} expected mappings, {len(new.rules)} rules"
        oc, nc = {c.id for c in old.components}, {c.id for c in new.components}
        orules, nrules = {(r.component, r.type, r.pattern) for r in old.rules}, {(r.component, r.type, r.pattern) for r in new.rules}
        om, nm = set(old.mappings), set(new.mappings)
        parts = [f"components +{len(nc - oc)} -{len(oc - nc)}", f"rules +{len(nrules - orules)} -{len(orules - nrules)}",
                 f"mappings +{len(nm - om)} -{len(om - nm)}"]
        changed = sorted(c.id for c in new.components if c.id in oc and c != old.component(c.id))
        if changed:
            parts.append("edited: " + ", ".join(changed))
        return ", ".join(parts)

    @staticmethod
    def _patch_summary(patch: dict, notes: list[str]) -> str:
        parts = [f"{k} {len(v)}" for k, v in patch.items() if v]
        return ", ".join(parts) + (" (" + "; ".join(notes) + ")" if notes else "")

    @staticmethod
    def _mapped_line(applied) -> str:
        n = applied.counts()
        mapped = n["blocks"] - n["unmapped"] - n["conflict"]
        pct = 100.0 * mapped / n["blocks"] if n["blocks"] else 100.0
        return (f"rules applied: {mapped}/{n['blocks']} blocks mapped ({pct:.0f}%), {n['unmapped']} unmapped, {n['conflict']} in conflicts"
                + (f", dead rules: {', '.join(applied.dead_rules())}" if applied.dead_rules() else ""))

    def _report(self, model, applied, result, reason: str, summary: str) -> str:
        lines = [f"saved component model v{model.version} ({summary}). Reason: {reason}", self._mapped_line(applied),
                 f"checker: {result.status_line()}"]
        shown = result.ranking.issues[:MAX_ISSUE_LINES]
        lines += [f"  {i.line()}" for i in shown]
        if len(result.ranking.issues) > len(shown):
            lines.append(f"  ... {len(result.ranking.issues) - len(shown)} more issues (Phase B works through them)")
        return "\n".join(lines)

    def _edit_report(self, model, before, after, before_issues, result, worse, reason, summary, notes, accepted) -> str:
        now = {i.id: i for i in result.ranking.issues}
        resolved = [i for iid, i in before_issues.items() if iid not in now]
        better = [(before_issues[iid], i) for iid, i in now.items() if iid in before_issues and i.severity < before_issues[iid].severity - 1e-9]
        pct = f"{100.0 * (after - before) / before:+.0f}%" if before else "n/a"
        lines = [f"patch applied: model v{model.version} ({summary}). Reason: {reason}",
                 f"total severity {before:.1f} -> {after:.1f} ({pct}); open issues {len(before_issues)} -> {len(now)}; {result.abstraction['text']}",
                 self._mapped_line(self.applied)]
        if accepted:
            lines.append("accepted with this patch: " + ", ".join(accepted))
        lines += [f"  resolved: {i.id} (was severity {i.severity:.1f}, {i.summary})" for i in resolved[:5]]
        lines += [f"  lower: {a.id} {a.severity:.1f} -> {b.severity:.1f}" for a, b in better[:5]]
        lines += [f"  new or worse: {i.line()}" for i in worse[:5]]
        more = len(resolved) - 5
        if more > 0:
            lines.append(f"  ... +{more} more resolved")
        return "\n".join(lines)
