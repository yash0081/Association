# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/resolver_registry.py
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Partial copy: LanguageResolver + run_language_resolvers (the global registry is kept but unused).

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class LanguageResolver:
    """One cross-file, language-specific resolution pass.

    ``resolve`` has the signature ``(per_file, all_nodes, all_edges) -> None`` and
    mutates ``all_nodes`` / ``all_edges`` in place, matching the existing
    member-call resolvers. ``suffixes`` gates activation: the pass runs only when
    the corpus contains at least one file with one of these extensions.
    """

    name: str
    suffixes: frozenset
    resolve: Callable


# Module-level registry, populated by callers via register(). Ordered: resolvers
# run in registration order, preserving any required sequencing between passes.
_REGISTRY: list[LanguageResolver] = []


def run_language_resolvers(
    paths: Sequence[Path],
    per_file: list[dict],
    all_nodes: list[dict],
    all_edges: list[dict],
    *,
    resolvers: Sequence[LanguageResolver] | None = None,
) -> None:
    """Run every resolver whose suffix appears in ``paths``.

    Behaviorally identical to the prior hand-wired sequence of suffix-gated,
    try/except-wrapped passes: same activation rule (suffix present), same
    failure handling (log a warning and continue to the next pass), same
    execution order (registration order).

    ``resolvers`` defaults to the global registry; tests pass an explicit list to
    exercise the driver in isolation.
    """
    active = _REGISTRY if resolvers is None else resolvers
    # Honour project-level remaps (#2961): a `.inc` declared PHP must wake
    # the PHP resolvers, not Pascal's.
    from .rcfile import effective_suffix
    suffixes_present = {effective_suffix(p) for p in paths}
    for resolver in active:
        if not (resolver.suffixes & suffixes_present):
            continue
        try:
            resolver.resolve(per_file, all_nodes, all_edges)
        except Exception as exc:
            _LOG.warning("%s resolution failed, skipping: %s", resolver.name, exc)
