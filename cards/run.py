"""Phase 10 driver: changed blocks -> candidates -> groups -> cards -> labels -> confirmed triggers.

    res = classify_candidates(index, graph, facts, changed_ids, labeler)
    res.confirmed[block_id]      # agent-confirmed triggers (kind, label, evidence, confidence)
    res.labels[block_id]         # every candidate's final label record (members too), "trigger" yes | no | unsure

Group rule (a label applies to the whole pattern group): only the representatives (<= 3 per group) are sent. When every
representative got the same answer (trigger and, for yes, kind) every member of the group takes it: ``yes`` confirms the
whole group, ``no`` clears it. Representatives that disagree, or that any of them is ``unsure`` / rejected, leave the group
``unsure``: nobody is confirmed and the blocks stay root candidates. A member's own label text is empty (the specific label,
"POST /orders", belongs to the representative), its evidence is the line the trigger rules found for it, and
``inherited_from`` names the representative it took the answer from.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from edges import EdgeSet
from facts import Facts

from .card import build_card, build_header
from .label import Labeler
from .select import Candidate, Group, SelectConfig, group_candidates, select_candidates, walk_back


@dataclass(frozen=True)
class Confirmed:
    block_id: str
    kind: str
    label: str
    confidence: float
    pattern_key: str
    evidence: dict | None
    via: str                             # "agent" (a representative) | "group" (inherited)


@dataclass
class Classification:
    visited: set[str] = field(default_factory=set)
    candidates: list[Candidate] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    cards: list[dict] = field(default_factory=list)
    labels: dict[str, dict] = field(default_factory=dict)
    confirmed: dict[str, Confirmed] = field(default_factory=dict)


def classify_candidates(index, graph: EdgeSet, facts: Facts, changed_ids, labeler: Labeler,
                        cfg: SelectConfig | None = None) -> Classification:
    cfg = cfg or SelectConfig()
    res = Classification()
    res.visited = walk_back(graph, changed_ids, facts.hubs.is_hub, cfg)
    res.candidates = select_candidates(facts, res.visited)
    res.groups = group_candidates(res.candidates, cfg.max_reps)
    header = build_header(index, facts)
    for g in res.groups:
        res.cards += [build_card(index, facts, c, len(g.members)) for c in g.reps]
    answers = {r["id"]: r for r in labeler.label_trigger_cards(header, res.cards)} if res.cards else {}
    for g in res.groups:
        reps = [answers[c.block_id] for c in g.reps]
        res.labels.update({r["id"]: r for r in reps})
        agree = {(r["trigger"], r["kind"] if r["trigger"] == "yes" else "") for r in reps}
        verdict = reps[0]["trigger"] if len(agree) == 1 else "unsure"
        kind = reps[0]["kind"] if verdict == "yes" else "unknown"
        conf = min(r["confidence"] for r in reps)
        if len(agree) > 1:
            for r in reps:
                r["flags"] = r.get("flags", []) + ["group_disagreement"]
        for c in g.members:
            if c.block_id in answers:
                continue
            ev = c.trigger.evidence
            rec = {"id": c.block_id, "trigger": verdict, "kind": kind, "label": "", "confidence": conf if verdict != "unsure" else 0.0,
                   "evidence": {"file": ev.file, "line": ev.line, "text": ev.text}, "flags": [], "inherited_from": g.reps[0].block_id}
            res.labels[c.block_id] = rec
            labeler.log({"id": c.block_id, "pattern_key": g.key, "inherited": True}, rec, "group")
        for c in g.members:
            r = res.labels[c.block_id]
            if verdict == "yes":
                res.confirmed[c.block_id] = Confirmed(c.block_id, r["kind"], r["label"], r["confidence"], g.key, r["evidence"],
                                                      "agent" if c.block_id in answers else "group")
    return res
