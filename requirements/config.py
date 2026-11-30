"""Settings of the requirements phase."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RequirementsConfig:
    # -- what the writer sees and may write ---------------------------------------------------------------------------------------
    min_statements: int = 1                   # per cell
    max_statements: int = 8
    max_item_lines: int = 80                  # code of one block / slice shown to the writer, cut to this
    cell_tokens: int = 6000                   # estimated size of one cell prompt; the longest items are cut until it fits
    column_statements: tuple[int, int] = (1, 3)
    max_cells: int | None = None              # cells written by the model; the rest (lowest rank) get a stub. None: all, as far as the budget goes
    parallel: int = 4                         # cells per wave (a wave is admitted only if the budget is not exhausted)
    retry: bool = True                        # failed checks: one retry on the cheap tier, then the strong tier
    # -- links ---------------------------------------------------------------------------------------------------------------------
    test_depth: int = 6                       # how far a test block's call graph is followed
    interfaces_include_hubs: bool = False     # an edge into a hub (a utility called everywhere) is not an interface unless this is set
    context_lines: int = 3                    # greyed context lines shown to the writer per definition
