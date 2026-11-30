"""Settings of the correction loop over the doc model (phase 26)."""
from __future__ import annotations

from dataclasses import dataclass, field

from issues import IssueConfig
from requirements import RequirementsConfig
from slices import SlicesConfig


@dataclass
class DocFixConfig:
    # -- problems: severity = impact x confidence ----------------------------------------------------------------------------------
    impact: dict = field(default_factory=lambda: {
        "coverage_unowned": 4.0, "coverage_multi": 3.0, "coverage_slice": 3.0, "not_in_hld": 2.0, "order": 2.0, "row_coherence": 1.0,
        "slice_fallback": 1.0, "link_check": 1.0, "critic_low": 1.0, "critic_medium": 2.0, "critic_high": 4.0})
    confidence: dict = field(default_factory=lambda: {
        "coverage": 1.0, "not_in_hld": 1.0, "not_in_hld_placed": 0.5, "order": 0.8, "row_coherence": 0.6, "slice_fallback": 1.0, "link_check": 1.0, "critic": 0.7})
    link_cap: int = 3                         # messages of one kind in one cell that count towards the impact of a link problem
    coherence_depth: int = 3                  # a block is coherent with its row when another block of the row is within this many known edges
    min_row_blocks: int = 2                   # rows with fewer blocks are not checked for coherence
    # -- the critic ----------------------------------------------------------------------------------------------------------------
    critic: bool = True
    critic_tier: str = "strong"
    critic_max_cells: int | None = None       # cells reviewed at most (rank order); None: as far as the budget goes
    critic_budget: dict = field(default_factory=lambda: {"tokens": 300_000})
    critic_parallel: int = 4
    critic_item_lines: int = 60
    allow_same_model: bool = False            # the critic must not be the model that wrote the cell; True switches the guard off
    # -- fixes and stopping --------------------------------------------------------------------------------------------------------
    severity_threshold: float = 1.0           # stop: no open issue above this
    max_increase: float = 1e-9                # a fix that raises the total severity by more than this is reverted (unless accepted with a reason)
    stop_window: int = 4                      # stop: the last N actions together lowered the total severity by less than ``min_gain``
    min_gain: float = 0.5
    hld_recurrence: int = 2                   # edit_hld only after this many smaller fixes on issues of the same kind, which are still open
    budget: dict = field(default_factory=lambda: {"tokens": 800_000, "steps": 60})
    no_change_steps: int = 6
    header_issues: int = 30
    header_top_k: int = 5
    header_evidence_blocks: int = 12
    requirements: RequirementsConfig = field(default_factory=RequirementsConfig)
    slices: SlicesConfig = field(default_factory=SlicesConfig)
    issues: IssueConfig = field(default_factory=IssueConfig)
