"""Settings of the cell-assignment phase."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CellsConfig:
    batch_tokens: int = 6_000                 # the blocks of one classifier call (estimated tokens, ~4 characters each); one block may use it all
    neighbors_shown: int = 3                  # neighbor names listed under each candidate cell (the candidates themselves are never cut by a count)
    retry: bool = True                        # an answer outside the candidates is asked again once on the cheap tier, then once on the strong tier
