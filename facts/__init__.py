"""Phase 9: per-block facts, manifests, hubs and triggers (docs/spec_indexing.md)."""
from __future__ import annotations

from dataclasses import dataclass

from edges import EdgeSet
from symbols.table import SymbolIndex

from .blocks import BlockFacts, Decorator, PassedInto, build_block_facts, is_test_path
from .hubs import Hub, HubConfig, HubSet, detect_hubs
from .manifests import (Manifests, ManifestTarget, RepoType, is_manifest_input, manifests_from_json, manifests_to_json,
                        parse_manifests)
from .triggers import KINDS, Evidence, Trigger, TriggerConfig, Triggers, detect_triggers


@dataclass
class Facts:
    blocks: dict[str, BlockFacts]
    manifests: Manifests
    hubs: HubSet
    triggers: Triggers


def analyze_facts(index: SymbolIndex, graph: EdgeSet, hub_cfg: HubConfig | None = None,
                  trigger_cfg: TriggerConfig | None = None) -> Facts:
    blocks = build_block_facts(index, graph)
    manifests = parse_manifests(index)
    return Facts(blocks, manifests, detect_hubs(graph, hub_cfg), detect_triggers(index, graph, blocks, manifests, trigger_cfg))


__all__ = ["Facts", "analyze_facts", "BlockFacts", "Decorator", "PassedInto", "build_block_facts", "is_test_path", "Hub",
           "HubConfig", "HubSet", "detect_hubs", "Manifests", "ManifestTarget", "RepoType", "parse_manifests", "is_manifest_input", "manifests_to_json", "manifests_from_json", "KINDS",
           "Evidence", "Trigger", "TriggerConfig", "Triggers", "detect_triggers"]
