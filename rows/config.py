"""Settings of the row loop (rows/loop.py). Every limit here is a default the caller can change; the rankings themselves (trigger groups,
shared candidates, issues) are never cut: these only bound what is printed into the status header and tool results."""
from __future__ import annotations

from dataclasses import dataclass, field

from .checks import RowCheckConfig


@dataclass
class RowConfig:
    # stop conditions
    severity_threshold: float = 1.0               # stop: no open issue with a severity above this
    shared_score_threshold: float = 4.0           # ... and no undecided shared candidate scoring above this ("high score")
    min_spread: int = 2                           # a shared candidate lies in the traces of at least this many rows
    no_change_steps: int = 6                      # steps in a row that change nothing before the loop gives up
    # budgets (slices of the run's budget)
    budget: dict = field(default_factory=lambda: {"tokens": 800_000, "steps": 80})
    first_pass_budget: dict = field(default_factory=lambda: {"tokens": 150_000})
    explore_budget: dict = field(default_factory=lambda: {"tokens": 60_000, "steps": 12})
    investigate_budget: dict = field(default_factory=lambda: {"tokens": 60_000, "steps": 12})
    # subagents are offered only in a repo with more blocks than this
    subagent_min_blocks: int = 3000
    # the CHEAP-tier first pass
    first_pass_batch: int = 20                    # trigger groups per call
    first_pass_min_confidence: float = 0.8        # proposals at or above this are applied; the others go to the main agent
    first_pass_examples: int = 3                  # example triggers shown per group
    # what the status header and tool results print
    header_rows: int = 40
    header_groups: int = 25
    header_shared: int = 15
    header_issues: int = 30
    header_top_k: int = 5
    header_evidence_blocks: int = 12
    report_lines: int = 5
    check: RowCheckConfig = field(default_factory=RowCheckConfig)
