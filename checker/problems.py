"""Problem detection (docs/column finding and row finding loops.md, "Problem detection"): one function per problem type, each
returning ``issues.Problem`` objects. Pure code, deterministic (everything is visited in sorted order).

  unmapped        a block no rule covers. confidence 1. One problem per block, ``group`` = its folder (so a folder of unmapped
                  blocks becomes one issue).
  conflict        a block where rules of different components tie. confidence 1. ``group`` = the tied rules.
  divergence      A -> B is not an expected mapping, B is not shared, N[A->B] >= 3.
                  confidence = clamp(log2(W[A->B] / (out(A) * out(B) / total)), 0, 3) / 3; evidence = the blocks at either end of
                  those edges.
  low_cohesion    a component of >= 5 blocks. coh = internal / (internal + out + in); confidence = clamp((median - coh) / median, 0, 1)
                  with the median over the components considered; evidence = its blocks.
  absence         an expected mapping A -> B with no edge at all. impact = ``absence_impact``, confidence 1, no evidence blocks.
  split           >= 2 internal groups of C each with >= 5 blocks and >= 20% of C: first by subfolder (else by file), then Leiden
                  (checker/split.py has the full rules, the scoring and what the evidence holds). confidence = clamp(1 - cross /
                  expected_cross, 0, 1), or with ``split_confidence="literal"`` the spec's clamp((1 - cross) / expected_cross, 0, 1).
  misplaced       a block b in C whose best other component D (not shared, >= 3 edges with b) has dep(b, D) above dep(b, C), dep
                  being the weight of b's edges (either direction) into a component. confidence = clamp(log2(dep(b,D) / dep(b,C)), 0, 2) / 2
                  (1 when b has no edge inside C). One problem per block, ``group`` = C -> D.
  dead_rule       a rule that matches no block. impact = ``dead_rule_impact``, confidence 1, no evidence blocks.

impact = the number of evidence blocks unless stated. Problems whose confidence is not above ``min_confidence`` (default 0) are
not reported: they carry no severity.
"""
from __future__ import annotations

import math
import posixpath
import statistics
from dataclasses import dataclass, field

from components import ComponentModel
from components.rules import Applied
from issues import IssueConfig, Problem

from .graph import ComponentGraph


@dataclass
class CheckerConfig:
    divergence_min_edges: int = 3
    divergence_max_log: float = 3.0
    cohesion_min_size: int = 5
    cohesion_include_shared: bool = True       # the spec has no exception for shared components
    absence_impact: float = 2.0
    dead_rule_impact: float = 2.0
    split_min_group: int = 5
    split_min_fraction: float = 0.2
    split_confidence: str = "relative"         # "relative": 1 - cross/expected_cross; "literal": (1 - cross)/expected_cross
    split_seed: int = 0                        # fixed seed of the Leiden fallback: same input, same groups
    split_leiden_iterations: int = -1          # Leiden iterations; -1 runs until the partition is stable
    misplaced_min_edges: int = 3
    misplaced_max_log: float = 2.0
    misplaced_skip_shared_target: bool = True  # a block tied to a shared component is not misplaced for it (as for divergence)
    min_confidence: float = 0.0                # report a problem only above this confidence
    issues: IssueConfig = field(default_factory=IssueConfig)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _keep(p: Problem, cfg: CheckerConfig) -> bool:
    return p.confidence > cfg.min_confidence


def unmapped(applied: Applied, cfg: CheckerConfig) -> list[Problem]:
    out = []
    for b in applied.unmapped():
        folder = posixpath.dirname(b.split("::", 1)[0]) or "."
        out.append(Problem("unmapped", (), (b,), 1, 1.0, f"unmapped:{b}", f"unmapped:{folder}", f"{b} is not covered by any rule",
                           {"folder": folder}))
    return out


def conflicts(applied: Applied, cfg: CheckerConfig) -> list[Problem]:
    out = []
    for b in applied.conflicts():
        r = applied.assignments[b]
        out.append(Problem("conflict", r.candidates, (b,), 1, 1.0, f"conflict:{b}", "conflict:" + "+".join(r.rules),
                           f"{b}: rules {', '.join(r.rules)} tie between {', '.join(r.candidates)} at {r.level} level",
                           {"rules": list(r.rules), "level": r.level}))
    return out


def divergence(g: ComponentGraph, model: ComponentModel, cfg: CheckerConfig) -> list[Problem]:
    shared = {c.id for c in model.components if c.kind == "shared"}
    expected = set(model.mappings)
    out = []
    for (a, b), w in sorted(g.W.items()):
        n = g.N[(a, b)]
        if (a, b) in expected or b in shared or n < cfg.divergence_min_edges:
            continue
        exp = g.out_w[a] * g.out_w.get(b, 0.0) / g.total
        ratio = w / exp if exp > 0 else math.inf
        conf = clamp(math.log2(ratio), 0.0, cfg.divergence_max_log) / cfg.divergence_max_log
        edges = sorted(g.cross[(a, b)], key=lambda e: (-e[2], e[0], e[1]))
        blocks = tuple(sorted({x for u, v, _ in edges for x in (u, v)}))
        p = Problem("divergence", (a, b), blocks, len(blocks), conf, f"divergence:{a}>{b}", None,
                    f"{a} depends on {b} ({n} edges, weight {w:.1f}) and that is not an expected mapping",
                    {"from": a, "to": b, "W": round(w, 4), "N": n, "expected_W": round(exp, 4),
                     "ratio": None if math.isinf(ratio) else round(ratio, 4),
                     "sample_edges": [[u, v, round(x, 4)] for u, v, x in edges[:5]]})
        if _keep(p, cfg):
            out.append(p)
    return out


def low_cohesion(g: ComponentGraph, model: ComponentModel, cfg: CheckerConfig) -> list[Problem]:
    shared = {c.id for c in model.components if c.kind == "shared"}
    cands = {}
    for c in sorted(g.size):
        if g.size[c] >= cfg.cohesion_min_size and (cfg.cohesion_include_shared or c not in shared):
            coh = g.cohesion(c)
            if coh is not None:
                cands[c] = coh
    if not cands:
        return []
    median = statistics.median(cands.values())
    if median <= 0:
        return []
    out = []
    for c, coh in cands.items():
        conf = clamp((median - coh) / median, 0.0, 1.0)
        blocks = tuple(g.members(c))
        p = Problem("low_cohesion", (c,), blocks, len(blocks), conf, f"low_cohesion:{c}", None,
                    f"{c} is held together less than most components (cohesion {coh:.2f} vs median {median:.2f})",
                    {"component": c, "size": g.size[c], "cohesion": round(coh, 4), "median": round(median, 4),
                     "internal": round(g.internal_w.get(c, 0.0), 4), "out": round(g.out_w.get(c, 0.0), 4),
                     "in": round(g.in_w.get(c, 0.0), 4)})
        if _keep(p, cfg):
            out.append(p)
    return out


def absence(g: ComponentGraph, model: ComponentModel, cfg: CheckerConfig) -> list[Problem]:
    out = []
    for a, b in sorted(model.mappings):
        if g.size.get(a) and g.size.get(b) and g.N.get((a, b), 0) == 0:
            p = Problem("absence", (a, b), (), cfg.absence_impact, 1.0, f"absence:{a}>{b}", None,
                        f"{a} -> {b} is an expected mapping but no edge goes that way", {"from": a, "to": b})
            if _keep(p, cfg):
                out.append(p)
    return out


def misplaced(g: ComponentGraph, model: ComponentModel, cfg: CheckerConfig) -> list[Problem]:
    shared = {c.id for c in model.components if c.kind == "shared"}
    out = []
    for b in sorted(g.dep):
        c = g.comp[b]
        d = g.dep[b]
        best, best_w = None, 0.0
        for x in sorted(d):
            w, n = d[x]
            if n < cfg.misplaced_min_edges or (cfg.misplaced_skip_shared_target and x in shared):
                continue
            if w > best_w:
                best, best_w = x, w
        if best is None:
            continue
        own = g.own.get(b, 0.0)
        ratio = best_w / own if own > 0 else math.inf
        conf = clamp(math.log2(ratio), 0.0, cfg.misplaced_max_log) / cfg.misplaced_max_log
        p = Problem("misplaced", (c, best), (b,), 1, conf, f"misplaced:{b}", f"misplaced:{c}>{best}",
                    f"{b} sits in {c} but has {d[best][1]} edges (weight {best_w:.1f}) to {best} against weight {own:.1f} inside {c}",
                    {"block": b, "in": c, "best": best, "edges_to_best": d[best][1], "dep_best": round(best_w, 4), "dep_own": round(own, 4)})
        if _keep(p, cfg):
            out.append(p)
    return out


def dead_rules(applied: Applied, cfg: CheckerConfig) -> list[Problem]:
    out = []
    for r in applied.rules.values():
        if r.dead:
            p = Problem("dead_rule", (r.component,), (), cfg.dead_rule_impact, 1.0, f"dead_rule:{r.rule}", None,
                        f"rule {r.rule} ({r.type} {r.pattern!r} -> {r.component}) matches no block",
                        {"rule": r.rule, "type": r.type, "pattern": r.pattern})
            if _keep(p, cfg):
                out.append(p)
    return out
