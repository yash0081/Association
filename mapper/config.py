"""``config/map.yaml``: the combined cap and each loop's own budget."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from harness.yamlmini import parse_yaml

DEFAULT_MAP_FILE = Path(__file__).resolve().parent.parent / "config" / "map.yaml"
_LIMITS = ("cost", "tokens", "steps")


@dataclass
class MapConfig:
    max_cost: float | None = 4.0                      # both loops together (USD)
    max_tokens: int | None = None
    columns: dict = field(default_factory=lambda: {"cost": 2.5})   # the column loop's own limits (cost / tokens / steps)
    rows: dict = field(default_factory=lambda: {"cost": 2.5})

    @classmethod
    def load(cls, path: str | None = None) -> "MapConfig":
        data = parse_yaml(Path(path or DEFAULT_MAP_FILE).read_text(encoding="utf8")) or {}
        unknown = set(data) - {"max_cost", "max_tokens", "columns", "rows"}
        if unknown:
            raise ValueError(f"unknown keys in map config: {sorted(unknown)}")
        cfg = cls()
        for k in ("columns", "rows"):
            lim = dict(data.get(k) or {})
            bad = set(lim) - set(_LIMITS)
            if bad:
                raise ValueError(f"map config {k}: unknown limits {sorted(bad)} (use {', '.join(_LIMITS)})")
            setattr(cfg, k, {d: lim[d] for d in _LIMITS if lim.get(d) is not None})
        cfg.max_cost = None if data.get("max_cost") is None else float(data["max_cost"])
        cfg.max_tokens = None if data.get("max_tokens") is None else int(data["max_tokens"])
        return cfg
