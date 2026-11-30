"""The row model (docs/column finding and row finding loops.md, "Row Finding Protocol").

A *trigger* is an entry point from indexing (``TriggerInfo``: block, kind, confidence, group = route prefix or folder). A *row* groups
triggers by what they are for:

  capability     behavior visible from outside the system (user / API features)
  system         independent internal work (cron, CLI maintenance)
  foundation     shared code every row leans on                       } no triggers: ``blocks`` are the marked functions, which
  cross_cutting  shared code that cuts across rows (auth, logging)    } are left out of every trace

``RowModel`` validates the shape only (unique ids, known types, no trigger listed twice in one row, triggers only on capability /
system rows, marked blocks only on foundation / cross_cutting rows). Whether every trigger sits in exactly one row is a *check*
(rows/checks.py), not a validation: the model is built up step by step and a trigger may be in no row, or in two, for a while.
"""
from __future__ import annotations

import posixpath
from dataclasses import dataclass, field

ROW_TYPES = ("capability", "system", "foundation", "cross_cutting")
TRACED_TYPES = ("capability", "system")                      # rows that have triggers and so a trace
MARKING_TYPES = ("foundation", "cross_cutting")              # rows that mark blocks instead


class RowError(ValueError):
    """A row model that is malformed; the message lists every problem found."""


@dataclass(frozen=True)
class TriggerInfo:
    block_id: str
    kind: str
    confidence: float = 1.0               # from indexing (facts.triggers / the agent's confirmation)
    group: str = ""                       # route prefix for http-like triggers, else the folder ("" -> the block's folder)

    @property
    def uncertainty(self) -> float:
        """1 - confidence, within [0, 1]: an unsure trigger (low confidence) is highly uncertain."""
        return min(1.0, max(0.0, 1.0 - self.confidence))

    @property
    def prefix(self) -> str:
        return self.group or posixpath.dirname(self.block_id.split("::", 1)[0]) or "."


@dataclass(frozen=True)
class Row:
    id: str
    name: str
    type: str
    triggers: tuple[str, ...] = ()
    description: str = ""
    blocks: tuple[str, ...] = ()          # foundation / cross_cutting rows: the blocks marked

    @classmethod
    def from_dict(cls, d: dict) -> "Row":
        return cls(str(d.get("id", "")), str(d.get("name") or d.get("id", "")), str(d.get("type", "")),
                   tuple(d.get("triggers") or ()), str(d.get("description") or ""), tuple(d.get("blocks") or ()))

    def to_json(self) -> dict:
        return {"id": self.id, "name": self.name, "type": self.type, "triggers": list(self.triggers),
                "description": self.description, "blocks": list(self.blocks)}


@dataclass(frozen=True)
class RowModel:
    rows: tuple[Row, ...] = ()
    _by_id: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        errs, seen = [], set()
        for r in self.rows:
            if not r.id:
                errs.append("a row has no id")
            elif r.id in seen:
                errs.append(f"duplicate row id {r.id!r}")
            seen.add(r.id)
            if r.type not in ROW_TYPES:
                errs.append(f"row {r.id!r}: type {r.type!r} is not one of {', '.join(ROW_TYPES)}")
            if len(set(r.triggers)) != len(r.triggers):
                errs.append(f"row {r.id!r}: a trigger is listed twice")
            if r.type in MARKING_TYPES and r.triggers:
                errs.append(f"row {r.id!r}: a {r.type} row marks blocks, it has no triggers")
            if r.type in TRACED_TYPES and r.blocks:
                errs.append(f"row {r.id!r}: a {r.type} row has triggers, not marked blocks")
        if errs:
            raise RowError("; ".join(errs))
        object.__setattr__(self, "_by_id", {r.id: r for r in self.rows})

    @classmethod
    def from_dict(cls, d: dict) -> "RowModel":
        return cls(tuple(Row.from_dict(r) for r in d.get("rows", ())))

    def to_json(self) -> dict:
        return {"rows": [r.to_json() for r in self.rows]}

    def get(self, row_id: str) -> Row | None:
        return self._by_id.get(row_id)

    @property
    def traced(self) -> tuple[Row, ...]:
        """Rows that have triggers (capability, system), in model order."""
        return tuple(r for r in self.rows if r.type in TRACED_TYPES)

    def marked(self) -> frozenset[str]:
        """Every block marked foundation / cross_cutting: left out of all traces."""
        return frozenset(b for r in self.rows if r.type in MARKING_TYPES for b in r.blocks)

    def rows_of(self, trigger: str) -> tuple[str, ...]:
        """Ids of the rows that list ``trigger``: exactly one when the model is right."""
        return tuple(r.id for r in self.rows if trigger in r.triggers)

    def assigned(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}
        for r in self.rows:
            for t in r.triggers:
                out.setdefault(t, []).append(r.id)
        return {t: tuple(v) for t, v in out.items()}
