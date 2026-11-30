"""Settings of the section-labeling phase."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SectionsConfig:
    # -- level 0: the skip check ---------------------------------------------------------------------------------------------------
    min_lines: int = 20                       # a block shorter than this stays whole in its home cell
    fingerprint_share: float = 0.8            # a library / type / class is one column's fingerprint when this share of its using blocks is in that column
    fingerprint_min_blocks: int = 2           # ... and at least this many blocks of that column use it
    # -- level 1: coarse to fine ---------------------------------------------------------------------------------------------------
    max_depth: int = 3                        # chunk levels: 1 = top-level arms or the first split
    min_chunk_lines: int = 10                 # a chunk shorter than this is never split further
    max_subchunks: int = 10                   # a split makes at most this many pieces
    max_chunks: int = 30                      # chunks examined per block; the rest of the block keeps its parent's label (method "default")
    # -- level 2: unknown chunks ---------------------------------------------------------------------------------------------------
    use_llm: bool = True
    tool_calls: int = 6                       # view / view_caller / view_callee calls per block
    view_lines: int = 120                     # lines one view() returns at most
    snippet_chars: int = 160                  # a call-site line in the outline, cut to this
