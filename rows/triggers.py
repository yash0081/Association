"""The triggers of a repository as the row loop sees them: block -> ``TriggerInfo`` (kind, confidence from indexing, group)."""
from __future__ import annotations

from reach import trigger_kinds

from .model import TriggerInfo


def trigger_infos(repo) -> dict[str, TriggerInfo]:
    """The certain and likely kinded triggers plus the agent-confirmed ones (the same set the BFS of indexing starts from), without the
    tests: a test is not a capability. Confidence: the confirmation's, else the highest of the indexing triggers on that block and kind.
    Group: the entry point's route prefix or folder (``RepoContext.entries``)."""
    kinds = trigger_kinds(repo.facts, repo.confirmed)
    conf: dict[tuple[str, str], float] = {}
    for t in repo.facts.triggers.all:
        conf[(t.block_id, t.kind)] = max(conf.get((t.block_id, t.kind), 0.0), t.confidence)
    for bid, c in repo.confirmed.items():
        conf[(bid, c.kind)] = c.confidence
    group: dict[tuple[str, str], str] = {}
    for e in repo.entries:
        group.setdefault((e.block_id, e.kind), e.group)
    return {b: TriggerInfo(b, k, conf.get((b, k), 0.0), group.get((b, k), ""))
            for b, k in sorted(kinds.items()) if k != "test"}
