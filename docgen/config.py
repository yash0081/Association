"""``config/doc.yaml`` and the settings of every stage of ``doc``."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from cells.config import CellsConfig
from docfix import DocFixConfig
from harness.yamlmini import parse_yaml
from hld import HldConfig
from mapper.config import MapConfig
from sections import SectionsConfig

DEFAULT_DOC_FILE = Path(__file__).resolve().parent.parent / "config" / "doc.yaml"
_LIMITS = ("cost", "tokens", "steps")
STAGE_LIMITS = ("hld", "cells", "labels", "requirements", "correction")


@dataclass
class DocConfig:
    max_cost: float | None = 10.0                              # all stages together (USD)
    max_tokens: int | None = None
    stages: dict = field(default_factory=lambda: {"hld": {"cost": 0.5}, "cells": {"cost": 0.5}, "labels": {"cost": 1.0},
                                                  "requirements": {"cost": 3.0}, "correction": {"cost": 3.0}})
    summary_commits: int = 20
    map: MapConfig = field(default_factory=MapConfig)
    hld: HldConfig = field(default_factory=HldConfig)
    cells: CellsConfig = field(default_factory=CellsConfig)
    sections: SectionsConfig = field(default_factory=SectionsConfig)
    docfix: DocFixConfig = field(default_factory=DocFixConfig)

    @classmethod
    def load(cls, path: str | None = None, map_path: str | None = None) -> "DocConfig":
        data = parse_yaml(Path(path or DEFAULT_DOC_FILE).read_text(encoding="utf8")) or {}
        unknown = set(data) - {"max_cost", "max_tokens", "stages", "summary_commits"}
        if unknown:
            raise ValueError(f"unknown keys in doc config: {sorted(unknown)}")
        cfg = cls(map=MapConfig.load(map_path))
        stages = dict(data.get("stages") or {})
        bad = set(stages) - set(STAGE_LIMITS)
        if bad:
            raise ValueError(f"doc config stages: unknown stages {sorted(bad)} (use {', '.join(STAGE_LIMITS)})")
        cfg.stages = {}
        for k in STAGE_LIMITS:
            lim = dict(stages.get(k) or {})
            worse = set(lim) - set(_LIMITS)
            if worse:
                raise ValueError(f"doc config stage {k}: unknown limits {sorted(worse)} (use {', '.join(_LIMITS)})")
            cfg.stages[k] = {d: lim[d] for d in _LIMITS if lim.get(d) is not None}
        cfg.max_cost = None if data.get("max_cost") is None else float(data["max_cost"])
        cfg.max_tokens = None if data.get("max_tokens") is None else int(data["max_tokens"])
        cfg.summary_commits = int(data.get("summary_commits", cfg.summary_commits))
        return cfg
