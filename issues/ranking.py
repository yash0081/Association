"""Accepted-issue filter, ranking and rendering (generic; see issues/model.py).

    ranking = rank(problems, accepted=AcceptedStore(path), cfg=IssueConfig())
    ranking.issues                      # open issues, highest severity first
    ranking.render()                    # one line per issue; full evidence for the top ``cfg.top_k``
    ranking.expand("i-1a2b3c4d")        # full evidence of any issue, accepted ones included

"Already accepted": ``AcceptedStore.accept(issue)`` records the issue's id and a fingerprint of its evidence (the exact hash and
a bottom-k sketch of the block hashes). A later issue is hidden while it matches a record: the same id with evidence still at
least ``accept_similarity`` similar, or (when the ids differ because the problems regrouped) any record with evidence that
similar. Evidence that has changed substantially brings the issue back, flagged ``reopened`` when it still has the id of an
accepted one. An issue with no evidence blocks matches by id only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .model import Issue, IssueConfig, Problem, build_issues


def _h(block: str) -> int:
    return int.from_bytes(hashlib.sha1(block.encode()).digest()[:7], "big")          # 56 bits: exact in JSON and in floats


def sketch(blocks, k: int) -> list[int]:
    """The k smallest block hashes. Two sketches estimate the Jaccard of their sets; it is exact while both sets fit in k."""
    return sorted({_h(b) for b in blocks})[:k]


def similarity(a: list[int], b: list[int], k: int) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    union = sorted(set(a) | set(b))[:k]
    sa, sb = set(a), set(b)
    return sum(1 for h in union if h in sa and h in sb) / len(union)


@dataclass
class AcceptedStore:
    path: Path | None = None
    records: dict[str, dict] = field(default_factory=dict)          # issue id -> record

    def __post_init__(self):
        if self.path is not None:
            self.path = Path(self.path)
            if self.path.exists():
                self.records = {r["id"]: r for r in json.loads(self.path.read_text(encoding="utf-8"))["accepted"]}

    def accept(self, issue: Issue, note: str = "", cfg: IssueConfig | None = None) -> dict:
        cfg = cfg or IssueConfig()
        rec = {"id": issue.id, "fingerprint": issue.fingerprint, "blocks": len(issue.blocks), "sketch": sketch(issue.blocks, cfg.sketch_size),
               "types": list(issue.types), "subjects": list(issue.subjects), "summary": issue.summary, "note": note}
        self.records[issue.id] = rec
        self.save()
        return rec

    def forget(self, issue_id: str) -> bool:
        gone = self.records.pop(issue_id, None) is not None
        self.save()
        return gone

    def save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"accepted": [self.records[k] for k in sorted(self.records)]}, indent=1) + "\n", encoding="utf-8")

    def match(self, issue: Issue, cfg: IssueConfig) -> tuple[str | None, bool]:
        """(id of the accepted record that hides ``issue`` or None, whether ``issue`` is a reopened accepted issue)."""
        same = self.records.get(issue.id)
        if not issue.blocks:
            return (issue.id, False) if same else (None, False)
        sk = sketch(issue.blocks, cfg.sketch_size)
        if same is not None:
            if same["fingerprint"] == issue.fingerprint or similarity(sk, same["sketch"], cfg.sketch_size) >= cfg.accept_similarity:
                return issue.id, False
        for rid in sorted(self.records):
            rec = self.records[rid]
            if rec["sketch"] and similarity(sk, rec["sketch"], cfg.sketch_size) >= cfg.accept_similarity:
                return rid, False
        return None, same is not None


@dataclass
class Ranking:
    issues: list[Issue]                       # open issues by severity
    accepted: list[Issue]                     # hidden: matched an accepted record
    cfg: IssueConfig
    problems: int = 0                         # problems that went in

    def get(self, issue_id: str) -> Issue | None:
        return next((i for i in self.issues + self.accepted if i.id == issue_id), None)

    def status(self) -> str:
        top = f", top severity {self.issues[0].severity:.1f}" if self.issues else ""
        hidden = f", {len(self.accepted)} accepted hidden" if self.accepted else ""
        return f"{len(self.issues)} open issues{top}{hidden}"

    def evidence_text(self, issue: Issue, limit: int | None = None) -> str:
        """The issue line, its problems (problems of one group collapse to one line) and its evidence blocks (``limit``: at most
        that many; None lists all)."""
        lines = [issue.line()]
        groups: dict[tuple, list[Problem]] = {}
        for p in issue.problems:
            groups.setdefault((p.type, p.group if p.group is not None else p.key), []).append(p)
        for ps in groups.values():
            p = ps[0]
            if len(ps) == 1:
                d = f"  - {p.type} [{', '.join(p.subjects) or '-'}] impact {p.impact:g} x confidence {p.confidence:.2f}: {p.summary}"
                if p.detail:
                    d += "\n      " + json.dumps(p.detail, sort_keys=True, default=str)
            else:
                conf = sum(q.confidence for q in ps) / len(ps)
                d = (f"  - {p.type} x{len(ps)} [{', '.join(sorted({s for q in ps for s in q.subjects})) or '-'}] impact "
                     f"{sum(q.impact for q in ps):g} x mean confidence {conf:.2f} (group {p.group}): {p.summary}")
            lines.append(d)
        shown = issue.blocks if limit is None else issue.blocks[:limit]
        if shown:
            lines.append("  evidence blocks: " + ", ".join(shown))
        if limit is not None and len(issue.blocks) > limit:
            lines.append(f"  ... +{len(issue.blocks) - limit} more blocks (expand_issue({issue.id}) lists all)")
        return "\n".join(lines)

    def expand(self, issue_id: str) -> str:
        i = self.get(issue_id)
        if i is None:
            return f"no issue {issue_id!r}; ids: " + ", ".join(x.id for x in self.issues[:10])
        return self.evidence_text(i) + ("\n  (accepted: hidden from the list)" if i in self.accepted else "")

    def render(self, top_k: int | None = None) -> str:
        k = self.cfg.top_k if top_k is None else top_k
        out = [f"Issues: {self.status()}"]
        out += [f"{n}. {i.line()}" for n, i in enumerate(self.issues, 1)]
        if self.issues[:k]:
            out.append(f"\nFull evidence for the top {min(k, len(self.issues))}:")
            out += [self.evidence_text(i, self.cfg.evidence_lines) for i in self.issues[:k]]
        return "\n".join(out)

    def to_json(self, full_top_k: bool = True) -> dict:
        k = self.cfg.top_k
        return {"status": self.status(), "problems": self.problems,
                "issues": [i.to_json() if (full_top_k and n < k) else {**i.to_json(), "problems": len(i.problems), "blocks": len(i.blocks)}
                           for n, i in enumerate(self.issues)],
                "accepted": [{"id": i.id, "severity": round(i.severity, 6), "summary": i.summary} for i in self.accepted]}


def rank(problems: list[Problem], accepted: AcceptedStore | None = None, cfg: IssueConfig | None = None) -> Ranking:
    cfg = cfg or IssueConfig()
    issues = build_issues(problems, cfg)
    if accepted is None or not accepted.records:
        return Ranking(issues, [], cfg, len(problems))
    shown, hidden = [], []
    for i in issues:
        rid, reopened = accepted.match(i, cfg)
        if rid is not None:
            hidden.append(i)
        else:
            i.reopened = reopened
            shown.append(i)
    return Ranking(shown, hidden, cfg, len(problems))
