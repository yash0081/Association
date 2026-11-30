"""Edge strength = kind weight x resolution factor (spec: call > type ref/inheritance > shared state > import;
resolution: known only). Both tables are configurable; the defaults below are ours, not the spec's."""
from __future__ import annotations

from dataclasses import dataclass, field

from adapter.schema import Edge

DEFAULT_WEIGHTS = {
    "call": 1.0,
    "indirect_call": 0.8,       # a callback passed by name: weaker than a direct call
    "type_ref": 0.6,
    "inheritance": 0.6,
    "implements": 0.6,
    "shared_state": 0.4,
    "import": 0.2,
    "containment": 0.0,         # structure, not a dependency to rank context by
}
DEFAULT_RESOLUTION = {"known": 1.0, "unknown": 0.0, "ambiguous": 0.0, "external": 0.0}


@dataclass
class EdgeConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    resolution: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_RESOLUTION))
    # a module-level assignment (`COUNT = 0`) is a write by the file-level block; False drops those writes
    module_level_writes: bool = True

    def strength(self, e: Edge) -> float:
        return self.weights.get(e.kind, 0.0) * self.resolution.get(e.status, 0.0)
