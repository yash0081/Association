"""Settings of the HLD phase."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HldConfig:
    # -- what goes into the prompt (rank, then budget; tokens are estimates, ~4 characters each) --------------------------------------
    input_tokens: int = 24_000                    # the whole rendered input, except the grid (it must be complete, see render.py)
    shares: dict = field(default_factory=lambda: {"rows": 0.25, "columns": 0.10, "row_deps": 0.15, "col_deps": 0.20, "docs": 0.30})
    row_description_chars: int = 240
    column_description_chars: int = 160
    readme_tokens: int = 400                      # a README at most this long goes in full ("short READMEs"); longer ones as an outline
    outline_depth: int = 2
    outline_headings: int = 10
    max_doc_files: int = 300                      # docs read from the repository at all
    # -- the checks ----------------------------------------------------------------------------------------------------------------
    violation_threshold: float = 0.05             # revise when more than this share of the dependency edges point the wrong way
    max_tokens: int = 16_384                      # output tokens of the HLD call (the strong tier's own limit is 8192; a 14-row HLD does not fit in it)
    revision_tokens: int = 3_000                  # the violations sent back for the revision, ranked by weight, up to this size
    revision: bool = True                         # False: never ask again, only report
