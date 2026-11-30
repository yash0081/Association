"""Hubs: blocks a lot of the repo points at (docs/spec_indexing.md, "Detect hubs").

    (known incoming edges in the top ~1%  OR  more than `min_edges`)  AND  the callers sit in at least `min_dirs`
    different directories

Known incoming edges = edges with status known whose kind has a strength above zero (so containment never counts),
counted as edges, not as distinct callers. Spread = distinct directories of the files the edges come from. The second
condition is what separates a logger called from everywhere from a helper called 30 times by one module.
A hub stays in the graph; ``HubSet.is_hub`` is the hook ``context.find_context(..., is_hub=...)`` takes, and a trigger
walk must not pass through one (Phase 11).
"""
from __future__ import annotations

import math
import posixpath
from dataclasses import dataclass, field

from edges import EdgeSet


@dataclass(frozen=True)
class HubConfig:
    top_fraction: float = 0.01           # "top ~1%" of the blocks that have any known incoming edge
    min_edges: int = 20                  # ... or more than this many
    min_dirs: int = 3                    # callers must come from at least this many directories


@dataclass(frozen=True)
class Hub:
    block_id: str
    incoming: int                        # known incoming edges
    dirs: int                            # distinct caller directories
    reason: str                          # "top 1%" | ">20 edges" | both, joined by " + "


@dataclass
class HubSet:
    hubs: dict[str, Hub] = field(default_factory=dict)
    incoming: dict[str, int] = field(default_factory=dict)       # every block with known incoming edges
    dirs: dict[str, int] = field(default_factory=dict)
    cutoff: int = 0                                              # incoming count the top fraction starts at

    def is_hub(self, block_id: str) -> bool:
        return block_id in self.hubs


def detect_hubs(graph: EdgeSet, cfg: HubConfig | None = None) -> HubSet:
    """Cached on the edge set (one per snapshot): the same graph and config return the same ``HubSet`` object."""
    cfg = cfg or HubConfig()
    if cfg not in graph._hubs:
        graph._hubs[cfg] = _detect(graph, cfg)
    return graph._hubs[cfg]


def _detect(graph: EdgeSet, cfg: HubConfig) -> HubSet:
    count: dict[str, int] = {}
    dirs: dict[str, set[str]] = {}
    for e in graph.edges:
        if e.status != "known" or not e.target_block or e.target_block == e.source or graph.strength(e) <= 0:
            continue
        count[e.target_block] = count.get(e.target_block, 0) + 1
        dirs.setdefault(e.target_block, set()).add(posixpath.dirname(e.source.split("::", 1)[0]))
    res = HubSet(incoming=count, dirs={b: len(d) for b, d in dirs.items()})
    if not count:
        return res
    k = max(1, math.ceil(cfg.top_fraction * len(count)))
    res.cutoff = sorted(count.values(), reverse=True)[k - 1]
    for b, n in sorted(count.items()):
        why = [r for ok, r in ((n >= res.cutoff, f"top {cfg.top_fraction:.0%}"), (n > cfg.min_edges, f">{cfg.min_edges} edges"))
               if ok]
        if why and len(dirs[b]) >= cfg.min_dirs:
            res.hubs[b] = Hub(b, n, len(dirs[b]), " + ".join(why))
    return res
