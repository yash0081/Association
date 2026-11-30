"""The column loop's checker (Phase 15): component graph, problem detection, ranking. No model. Stdlib only, except the Leiden fallback of split-candidate detection (leidenalg, igraph)."""
from .check import CheckResult, abstraction_state, check
from .graph import ComponentGraph, weighted_edges
from .problems import CheckerConfig

__all__ = ["CheckResult", "CheckerConfig", "ComponentGraph", "abstraction_state", "check", "weighted_edges"]
