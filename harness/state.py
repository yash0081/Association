"""Run directory, budgets, loop state, the status header and stop conditions.

Everything a loop knows about itself lives in ``LoopState``; ``render_status_header(state)`` turns it into the one-line
header the harness puts in front of the conversation before EVERY model call, e.g.

    budget 61% (step 8/30) | Phase A | coverage 7/12 folders (missing: billing, jobs) | open Q: 4 (~520 blocks) | top: Q2
    budget 40% (step 12/30) | Phase B | issues: 7 open, top severity 18 | abstraction: shared 22% of x | open Q: 0

A loop that wants another layout passes its own ``render`` function to the harness; the default covers both loops.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path


# ---- budget ---------------------------------------------------------------------------------------------------------
class Budget:
    """Tokens (in + out), dollars and steps. ``None`` = unlimited. A child budget is carved out of its parent's remainder
    and everything the child spends is charged to the parent too, so a subagent can never outspend the loop that started it."""

    DIMS = ("tokens", "cost", "steps")

    def __init__(self, tokens: int | None = None, cost: float | None = None, steps: int | None = None,
                 parent: "Budget | None" = None, label: str = "main"):
        self.limit = {"tokens": tokens, "cost": cost, "steps": steps}
        self.used = {"tokens": 0, "cost": 0.0, "steps": 0}
        self.parent, self.label = parent, label
        self._lock = threading.Lock()

    def charge(self, tokens: int = 0, cost: float = 0.0, steps: int = 0) -> None:
        with self._lock:
            self.used["tokens"] += tokens
            self.used["cost"] += cost
            self.used["steps"] += steps
        if self.parent:
            self.parent.charge(tokens, cost, steps)

    def remaining(self, dim: str):
        """What is left in ``dim``, counting every ancestor (None = unlimited all the way up)."""
        own = None if self.limit[dim] is None else max(0, self.limit[dim] - self.used[dim])
        up = self.parent.remaining(dim) if self.parent else None
        return up if own is None else own if up is None else min(own, up)

    def exhausted(self) -> str | None:
        for d in self.DIMS:
            r = self.remaining(d)
            if r is not None and r <= 0:
                return d
        return None

    def fraction(self) -> float:
        """Share of the tightest limit spent (0..1)."""
        fr = [min(1.0, self.used[d] / self.limit[d]) for d in self.DIMS if self.limit[d]]
        return max(fr) if fr else 0.0

    def child(self, tokens: int | None = None, cost: float | None = None, steps: int | None = None,
              label: str = "child") -> "Budget":
        want = {"tokens": tokens, "cost": cost, "steps": steps}
        clipped = {}
        for d in self.DIMS:
            rem = self.remaining(d)
            clipped[d] = want[d] if rem is None else rem if want[d] is None else min(want[d], rem)
        return Budget(clipped["tokens"], clipped["cost"], clipped["steps"], parent=self, label=label)

    def snapshot(self) -> dict:
        return {"label": self.label, "used": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.used.items()},
                "limit": dict(self.limit)}


# ---- run directory ----------------------------------------------------------------------------------------------------
class Run:
    """``runs/<id>/``: ``llm.jsonl`` (every model call), ``notes.md`` (set_hypothesis / add_question / note), sub-run dirs."""

    def __init__(self, root: str | os.PathLike = "runs", run_id: str | None = None):
        self.id = run_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        self.dir = Path(root) / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.llm_log = self.dir / "llm.jsonl"
        self.notes_path = self.dir / "notes.md"
        self._lock = threading.Lock()
        self._n = 0
        if not self.notes_path.exists():
            self.notes_path.write_text(f"# Notes: run {self.id}\n")

    def append_note(self, who: str, step: int, kind: str, text: str, scope: str | None = None) -> None:
        head = f"\n## [{who} step {step}] {kind}" + (f": {scope}" if scope else "")
        with self._lock, open(self.notes_path, "a", encoding="utf8") as f:
            f.write(f"{head}\n{text.strip()}\n")

    def next_sub_id(self, kind: str) -> str:
        with self._lock:
            self._n += 1
            return f"{kind}#{self._n}"


# ---- loop state ---------------------------------------------------------------------------------------------------------
@dataclass
class Question:
    id: str
    text: str
    est_blocks: int
    status: str = "open"                     # open | answered
    answer: str | None = None


@dataclass
class Issue:
    id: str
    summary: str
    severity: float
    evidence: str = ""                       # what expand_issue returns
    status: str = "open"                     # open | accepted | fixed


@dataclass
class Coverage:
    unit: str = "folders"
    total: list[str] = field(default_factory=list)
    covered: set[str] = field(default_factory=set)
    mode: str = "touch"                      # "touch": any look at a path counts; "hypothesis": only a hypothesis for exactly the unit

    def touch(self, path: str, source: str = "read") -> None:
        """Mark every unit that is ``path`` or contains it as covered (mode "hypothesis": the unit named by a hypothesis)."""
        path = path.strip().removeprefix("./").strip("/")
        if self.mode == "hypothesis":
            if source == "hypothesis" and path in self.total:
                self.covered.add(path)
            return
        for u in self.total:
            if path == u or path.startswith(u.rstrip("/") + "/"):
                self.covered.add(u)

    def missing(self) -> list[str]:
        return [u for u in self.total if u not in self.covered]


class LoopState:
    def __init__(self, name: str = "loop", phase: str = "A", budget: Budget | None = None, coverage: Coverage | None = None):
        self.name, self.phase = name, phase
        self.budget = budget or Budget()
        self.coverage = coverage or Coverage()
        self.step = 0
        self.questions: dict[str, Question] = {}
        self.hypotheses: dict[str, str] = {}
        self.issues: dict[str, Issue] = {}
        self.abstraction: str | None = None
        self.notes: list[str] = []
        self.actions: list[dict] = []                # what the loop did to the model: kind, reason, severity before/after (log_action)
        self.ever_raised = False             # a question or issue has existed: "nothing open" now means "all dealt with"
        self.unchanged_steps = 0
        self._last_fp: str | None = None
        self._lock = threading.Lock()
        self._qn = 0

    # -- the things tools and loop code change ------------------------------------------------------------------------
    def add_question(self, text: str, est_blocks: int = 0) -> Question:
        with self._lock:
            self._qn += 1
            q = Question(f"Q{self._qn}", text, max(0, int(est_blocks)))
            self.questions[q.id] = q
            self.ever_raised = True
            return q

    def resolve_question(self, qid: str, answer: str = "") -> Question | None:
        q = self.questions.get(qid)
        if q:
            q.status, q.answer = "answered", answer
        return q

    def set_hypothesis(self, scope: str, text: str) -> None:
        self.hypotheses[scope] = text
        self.coverage.touch(scope, "hypothesis")

    def add_note(self, text: str) -> None:
        self.notes.append(text)

    def log_action(self, kind: str, **data) -> dict:
        with self._lock:
            rec = {"n": len(self.actions) + 1, "step": self.step, "kind": kind, **data}
            self.actions.append(rec)
            return rec

    def severity_total(self) -> float:
        """Total severity of the open issues."""
        return sum(i.severity for i in self.issues.values() if i.status == "open")

    def set_issues(self, issues: list[Issue]) -> None:
        self.issues = {i.id: i for i in issues}
        self.ever_raised = self.ever_raised or bool(issues)

    # -- reading -------------------------------------------------------------------------------------------------------------
    def open_questions(self) -> list[Question]:
        return sorted((q for q in self.questions.values() if q.status == "open"), key=lambda q: (-q.est_blocks, q.id))

    def open_issues(self, above: float = 0.0) -> list[Issue]:
        return sorted((i for i in self.issues.values() if i.status == "open" and i.severity > above),
                      key=lambda i: (-i.severity, i.id))

    def fingerprint(self) -> str:
        """A digest of everything a step can change except budget and step count: equal fingerprints = no state change."""
        data = {"phase": self.phase, "covered": sorted(self.coverage.covered), "total": self.coverage.total,
                "q": [(q.id, q.est_blocks, q.status, q.answer) for q in self.questions.values()],
                "h": sorted(self.hypotheses.items()), "i": [(i.id, i.severity, i.status) for i in self.issues.values()],
                "a": self.abstraction, "n": len(self.notes), "x": len(self.actions)}
        return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def end_step(self) -> bool:
        """Called by the loop after each step: counts consecutive steps that changed nothing. Returns True if it changed."""
        fp = self.fingerprint()
        changed = fp != self._last_fp
        self._last_fp = fp
        self.unchanged_steps = 0 if changed else self.unchanged_steps + 1
        return changed


# ---- status header ------------------------------------------------------------------------------------------------------
def render_status_header(state: LoopState, max_missing: int = 3) -> str:
    b = state.budget
    parts = [f"budget {round(b.fraction() * 100)}%"
             + (f" (step {b.used['steps']}/{b.limit['steps']})" if b.limit["steps"] else f" (step {b.used['steps']})"),
             f"Phase {state.phase}"]
    cov = state.coverage
    if cov.total:
        miss = cov.missing()
        shown = ", ".join(miss[:max_missing]) + (f", +{len(miss) - max_missing} more" if len(miss) > max_missing else "")
        parts.append(f"coverage {len(cov.total) - len(miss)}/{len(cov.total)} {cov.unit}" + (f" (missing: {shown})" if miss else ""))
    oq = state.open_questions()
    parts.append(f"open Q: {len(oq)}" + (f" (~{sum(q.est_blocks for q in oq)} blocks)" if oq else ""))
    if oq:
        parts.append(f"top: {oq[0].id}")
    if state.issues:
        oi = state.open_issues()
        parts.append(f"issues: {len(oi)} open" + (f", top severity {oi[0].severity:g}" if oi else ""))
    if state.abstraction:
        parts.append(f"abstraction: {state.abstraction}")
    return " | ".join(parts)


# ---- stop conditions ------------------------------------------------------------------------------------------------------
@dataclass
class StopConfig:
    stop_when_idle: bool = True              # no open questions and no issue above ``issue_threshold`` (once something was raised)
    issue_threshold: float = 0.0             # an open issue counts only if its severity is above this
    no_change_steps: int | None = 3          # N consecutive steps with no state change (None = never)


def check_stop(state: LoopState, cfg: StopConfig) -> str | None:
    """Why the loop should stop now, or None. Budget first, then idle, then stalled."""
    if (dim := state.budget.exhausted()):
        return f"budget:{dim}"
    if cfg.stop_when_idle and state.ever_raised and not state.open_questions() and not state.open_issues(cfg.issue_threshold):
        return "idle"
    if cfg.no_change_steps and state.unchanged_steps >= cfg.no_change_steps:
        return "no_change"
    return None
