"""Phase 10 (second half): trigger distance by BFS (docs/spec_indexing.md)."""
from .bfs import BlockReach, ReachConfig, ReachMap, compute_reach, successors, trigger_kinds

__all__ = ["BlockReach", "ReachConfig", "ReachMap", "compute_reach", "successors", "trigger_kinds"]
