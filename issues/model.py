"""Generic problem -> issue machinery, shared by the column loop's checker (Phase 15) and the row loop (Phase 18).

A *problem* is one finding of a checker: a type, the subjects it is about (components, rows, ... any labels), the evidence
blocks, an impact and a confidence. Problems that share evidence are merged into one *issue*, an issue's severity is the sum of
impact x confidence over its problems, and ``issues.ranking`` sorts issues by severity. Nothing here knows what a component is.

Merging (``build_issues``): two problems join the same issue when the Jaccard similarity of their evidence block sets is at least
``merge_jaccard``, or when they carry the same ``group`` (a checker's way to say "these are one finding seen block by block":
all blocks unmapped in one folder, all blocks that belong in the same other component). Joining is transitive.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class IssueConfig:
    merge_jaccard: float = 0.5          # evidence overlap that merges two problems into one issue
    top_k: int = 5                      # issues shown with full evidence in the rendered list
    accept_similarity: float = 0.7      # an accepted issue stays hidden while its evidence is at least this similar
    sketch_size: int = 128              # bottom-k hashes stored per accepted issue (exact for evidence up to this size)
    evidence_lines: int = 40            # evidence blocks listed per issue in the rendered list (expand_issue lists all)


@dataclass(frozen=True, slots=True, eq=False)
class Problem:
    type: str
    subjects: tuple[str, ...]           # components (column loop), rows (row loop), ...
    blocks: tuple[str, ...]             # evidence block ids, distinct
    impact: float
    confidence: float
    key: str                            # stable identity of the finding ("divergence:A>B"); unique within one check
    group: str | None = None            # problems with the same group always merge into one issue
    summary: str = ""
    detail: dict = field(default_factory=dict)       # JSON-able extras shown with the full evidence

    @property
    def sev(self) -> float:
        return self.impact * self.confidence

    @property
    def components(self) -> tuple[str, ...]:
        return self.subjects

    def to_json(self) -> dict:
        return {"type": self.type, "subjects": list(self.subjects), "blocks": list(self.blocks), "impact": self.impact,
                "confidence": round(self.confidence, 6), "key": self.key, "group": self.group, "summary": self.summary,
                "detail": self.detail}


@dataclass(eq=False)
class Issue:
    id: str
    problems: list[Problem]
    blocks: tuple[str, ...]             # union of the problems' evidence, sorted
    subjects: tuple[str, ...]           # union of the problems' subjects, sorted
    severity: float
    types: dict[str, int]               # problem type -> count, most frequent first
    fingerprint: str                    # hash of the evidence (of the problem keys when there is none)
    summary: str
    reopened: bool = False              # was accepted once, but its evidence has changed too much to stay accepted

    @property
    def impact(self) -> float:
        return sum(p.impact for p in self.problems)

    def line(self) -> str:
        subj = ", ".join(self.subjects[:4]) + (f", +{len(self.subjects) - 4}" if len(self.subjects) > 4 else "")
        return (f"{self.id} sev {self.severity:.1f} | {'+'.join(self.types)} | {subj or '-'} | {len(self.blocks)} blocks | "
                f"{self.summary}" + (" | reopened" if self.reopened else ""))

    def to_json(self) -> dict:
        return {"id": self.id, "severity": round(self.severity, 6), "impact": self.impact, "types": self.types,
                "subjects": list(self.subjects), "blocks": list(self.blocks), "fingerprint": self.fingerprint, "summary": self.summary,
                "reopened": self.reopened, "problems": [p.to_json() for p in self.problems]}


def fingerprint(blocks, keys=()) -> str:
    h = hashlib.sha1()
    for b in (sorted(blocks) if blocks else sorted(keys)):
        h.update(b.encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def merge_problems(problems: list[Problem], jaccard: float) -> list[list[Problem]]:
    """Cluster problems (single linkage over "same group" and "evidence Jaccard >= threshold"), in first-seen order."""
    n = len(problems)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first: dict[str, int] = {}
    posting: dict[str, list[int]] = {}
    for i, p in enumerate(problems):
        if p.group is not None:
            union(first.setdefault(p.group, i), i)
        for b in p.blocks:
            posting.setdefault(b, []).append(i)
    overlap: Counter = Counter()
    for ids in posting.values():
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                overlap[(ids[x], ids[y])] += 1
    for (i, j), c in overlap.items():
        if find(i) != find(j) and c / (len(problems[i].blocks) + len(problems[j].blocks) - c) >= jaccard:
            union(i, j)
    clusters: dict[int, list[Problem]] = {}
    for i, p in enumerate(problems):
        clusters.setdefault(find(i), []).append(p)
    return list(clusters.values())


def _summarize(ps: list[Problem]) -> str:
    top = max(ps, key=lambda p: (p.sev, p.impact))
    if len(ps) == 1:
        return top.summary
    same = top.group is not None and len({(p.type, p.group) for p in ps}) == 1
    return f"{top.summary} (+{len(ps) - 1} similar)" if same else f"{top.summary} (+{len(ps) - 1} related problems)"


def build_issues(problems: list[Problem], cfg: IssueConfig | None = None) -> list[Issue]:
    """Merge problems into issues, sorted by severity (highest first), then id."""
    cfg = cfg or IssueConfig()
    out = []
    for ps in merge_problems(problems, cfg.merge_jaccard):
        blocks = tuple(sorted({b for p in ps for b in p.blocks}))
        anchors = sorted({p.group or p.key for p in ps})
        types = Counter(p.type for p in ps)
        out.append(Issue(
            id="i-" + hashlib.sha1("|".join(anchors).encode()).hexdigest()[:8], problems=sorted(ps, key=lambda p: (-p.sev, p.key)),
            blocks=blocks, subjects=tuple(sorted({s for p in ps for s in p.subjects})), severity=sum(p.sev for p in ps),
            types=dict(sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))), fingerprint=fingerprint(blocks, [p.key for p in ps]),
            summary=_summarize(ps)))
    out.sort(key=lambda i: (-i.severity, i.id))
    return out
