"""Settings of the slicing phase."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SlicesConfig:
    # -- the decision: rank by value / cost, slice in order until the budget is gone ----------------------------------------------
    min_value: float = 10                     # a block whose value (lines revealed outside its home cell, changed lines x2) is below this is annotated
    min_share: float = 0.2                    # ... or whose value is below this share of its lines
    llm_call_cost: float = 1.0                # cost = 1 + this x the model calls phase 23 needed for the block (1 = pure code)
    budget: float | None = None               # total cost of the blocks that may be sliced; None = no limit
    # -- building the slices -------------------------------------------------------------------------------------------------------
    min_reveal_lines: int = 5                 # a reveal shorter than this joins the previous one (the next one, for the first)
    max_reveals: int = 4                      # more reveals than this: the block is annotated instead
    context_max_lines: int = 6                # a definition shown as context is cut to this many lines
