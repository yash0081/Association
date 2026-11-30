"""Split-candidate detection (docs/column finding and row finding loops.md, "Split candidate C").

A component C is a split candidate when its blocks fall into >= 2 internal groups that each hold >= 5 blocks and >= 20% of C.
The groups come from two steps, the second only when the first does not give two qualifying groups:

1. Folder / file grouping (deterministic). C's blocks are grouped by their immediate subfolder under C's common root folder (the
   deepest folder all of C's files sit under). If no block sits in a subfolder (C's files all lie directly in that one folder), they
   are grouped by file instead. Groups under 5 blocks, and blocks lying directly in the root folder when there are subfolders, go
   into an "other" bucket that is not a group. ``grouping_method`` is "folder" or "file".
2. Leiden on C's internal subgraph (edge strength = weight, fixed seed ``cfg.split_seed``, so the same input gives the same groups).
   Leiden, not Louvain: Louvain can return groups that are internally disconnected. ``grouping_method`` is "leiden". It needs the
   ``leidenalg`` and ``igraph`` packages and raises ImportError (naming them) only when this step is reached without them.

Scoring is the same for both: cross = share of C's internal edge weight between different parts, expected_cross = that share if
the same part sizes were assigned at random = 1 - sum(s(s-1)) / (n(n-1)). The parts are the groups of step 1 with >= 5 blocks plus
the "other" bucket as one more part (or all Leiden communities). Confidence is ``cfg.split_confidence``: "relative" 1 - cross /
expected_cross (default) or "literal" (1 - cross) / expected_cross, both clamped to [0, 1].

Evidence per qualifying group (``detail["groups"]``): ``path`` (the folder or file) for folder / file grouping, ``blocks`` (the member
block ids) for Leiden, plus ``block_count``, ``internal_weight`` (edges inside the group), ``cross_weight`` (edges leaving it to the
rest of C) and ``share`` of C. The agent can turn folder / file groups straight into dir / file rules, Leiden groups into sym / block
rules. ``detail["other"]`` describes the bucket (folder / file grouping only). The problem's evidence blocks are those of the
qualifying groups.
"""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from issues import Problem

if TYPE_CHECKING:
    from components import ComponentModel

    from .graph import ComponentGraph
    from .problems import CheckerConfig


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _common_folder(files: list[str]) -> list[str]:
    """Segments of the deepest folder that every file lies under ([] = the repo root)."""
    common: list[str] | None = None
    for f in files:
        folders = f.split("/")[:-1]
        if common is None:
            common = folders
        else:
            k = 0
            while k < len(common) and k < len(folders) and common[k] == folders[k]:
                k += 1
            common = common[:k]
    return common or []


def folder_file_groups(members: list[str], min_group: int) -> tuple[str, dict[str, list[str]], list[str], str]:
    """(method, {path: blocks} for the groups of >= min_group blocks, the "other" blocks, root folder)."""
    file_of = {b: b.split("::", 1)[0] for b in members}
    root = _common_folder(sorted(set(file_of.values())))
    depth = len(root)
    by_sub: dict[str, list[str]] = defaultdict(list)
    direct: list[str] = []
    for b in members:
        parts = file_of[b].split("/")
        if len(parts) - 1 > depth:                                    # lies in a subfolder of the root
            by_sub["/".join(parts[:depth + 1])].append(b)
        else:
            direct.append(b)
    if by_sub:
        method, groups, other = "folder", dict(by_sub), list(direct)
    else:
        method, groups, other = "file", defaultdict(list), []
        for b in members:
            groups[file_of[b]].append(b)
        groups = dict(groups)
    keep = {p: sorted(bs) for p, bs in sorted(groups.items()) if len(bs) >= min_group}
    for p, bs in groups.items():
        if p not in keep:
            other.extend(bs)
    return method, keep, sorted(other), "/".join(root) or "."


def leiden_groups(members: list[str], edges, seed: int, iterations: int) -> list[list[str]]:
    try:
        import igraph
        import leidenalg
    except ImportError as e:                                          # only reached when folder / file grouping was not enough
        raise ImportError("split-candidate detection falls back to Leiden when folders and files do not separate a component; "
                          "install the packages it needs: pip install leidenalg igraph") from e
    index = {b: i for i, b in enumerate(members)}
    weight: dict[tuple[int, int], float] = defaultdict(float)
    for u, v, w in edges:
        a, b = sorted((index[u], index[v]))
        if a != b:
            weight[(a, b)] += w
    pairs = sorted(weight)
    g = igraph.Graph(n=len(members), edges=pairs)
    g.es["weight"] = [weight[p] for p in pairs]
    part = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, weights="weight", n_iterations=iterations, seed=seed)
    out: dict[int, list[str]] = defaultdict(list)
    for b, k in zip(members, part.membership):
        out[k].append(b)
    return [sorted(bs) for bs in out.values()]


def _score(parts: list[list[str]], edges, n: int) -> dict:
    where = {b: i for i, p in enumerate(parts) for b in p}
    inside = [0.0] * len(parts)
    leaving = [0.0] * len(parts)
    total = cross = 0.0
    for u, v, w in edges:
        total += w
        pu, pv = where[u], where[v]
        if pu == pv:
            inside[pu] += w
        else:
            cross += w
            leaving[pu] += w
            leaving[pv] += w
    return {"cross": cross / total, "expected": 1 - sum(len(p) * (len(p) - 1) for p in parts) / (n * (n - 1)),
            "inside": inside, "leaving": leaving}


def split_candidates(g: "ComponentGraph", model: "ComponentModel", cfg: "CheckerConfig") -> list[Problem]:
    out = []
    for c in sorted(g.size):
        n = g.size[c]
        edges = g.internal.get(c)
        if n < 2 * cfg.split_min_group or not edges:
            continue
        members = g.members(c)
        need = max(cfg.split_min_group, cfg.split_min_fraction * n)

        method, groups, other, root = folder_file_groups(members, cfg.split_min_group)
        parts = list(groups.values()) + ([other] if other else [])
        labels = list(groups) + (["(other)"] if other else [])
        qualifying = [i for i, p in enumerate(parts[:len(groups)]) if len(p) >= need]
        if len(qualifying) < 2:
            method, other, root = "leiden", [], None
            parts = leiden_groups(members, edges, cfg.split_seed, cfg.split_leiden_iterations)
            labels = [None] * len(parts)
            qualifying = [i for i, p in enumerate(parts) if len(p) >= need]
            if len(qualifying) < 2:
                continue
            groups_n = len(parts)
        else:
            groups_n = len(groups)

        s = _score(parts, edges, n)
        cross, expected = s["cross"], s["expected"]
        if cfg.split_confidence == "literal":
            conf = _clamp((1 - cross) / expected, 0.0, 1.0) if expected > 0 else 0.0
        else:
            conf = _clamp(1 - cross / expected, 0.0, 1.0) if expected > 0 else 0.0

        def record(i: int) -> dict:
            rec = {"block_count": len(parts[i]), "share": round(len(parts[i]) / n, 4),
                   "internal_weight": round(s["inside"][i], 4), "cross_weight": round(s["leaving"][i], 4)}
            return {("blocks" if method == "leiden" else "path"): parts[i] if method == "leiden" else labels[i], **rec}

        qualifying.sort(key=lambda i: (-len(parts[i]), labels[i] or parts[i][0]))
        detail = {"component": c, "grouping_method": method, "size": n, "cross": round(cross, 4), "expected_cross": round(expected, 4),
                  "root": root, "groups": [record(i) for i in qualifying]}
        if method != "leiden":
            files = sorted({b.split("::", 1)[0] for b in other})
            detail["other"] = ({"block_count": len(other), "paths": files[:20], "internal_weight": round(s["inside"][groups_n], 4),
                                "cross_weight": round(s["leaving"][groups_n], 4)} if other else {"block_count": 0, "paths": []})
        blocks = tuple(sorted(b for i in qualifying for b in parts[i]))
        sizes = ", ".join(str(len(parts[i])) for i in qualifying)
        p = Problem("split_candidate", (c,), blocks, len(blocks), conf, f"split:{c}", None,
                    f"{c} falls into {len(qualifying)} groups by {method} ({sizes} blocks) joined by only {cross:.0%} of its internal "
                    f"weight (random assignment would give {expected:.0%})", detail)
        if p.confidence > cfg.min_confidence:
            out.append(p)
    return out

