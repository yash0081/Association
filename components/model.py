"""The component model (docs/column finding and row finding loops.md, "Component model"): components, expected mappings, rules.

    model = ComponentModel.from_dict({...})          # or load_model(path): .json, .yaml / .yml
    model.to_dict()                                  # plain data, what is stored
    store = ModelStore(run_dir / "components")       # one file per loop step: model.v0001.json, model.v0002.json, ...
    saved = store.save(model, step="phase_a:survey") # returns the model with ``version`` / ``step`` filled in
    store.load()                                     # the latest; store.load(1) an older one

A model is immutable. Validation collects every problem and raises one ``ModelError`` listing them all (so a model written by an
LLM can be corrected in one round trip): duplicate / unknown component ids, bad kinds and rule types, malformed globs, a mapping
from a component to itself, duplicate rule ids. Rules with no id get ``r<position>`` (1-based), which is how per-rule match
counts are reported.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from harness.yamlmini import dump_yaml, parse_yaml

from .globs import GlobError, GlobTrie, compile_name

KINDS = ("normal", "shared")
RULE_TYPES = ("dir", "file", "sym", "block")          # least to most specific: dir < file < sym < block
SPECIFICITY = {"dir": 0, "file": 1, "sym": 2, "block": 3}
_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*$")


class ModelError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("invalid component model:\n  - " + "\n  - ".join(self.problems))


@dataclass(frozen=True)
class Component:
    id: str
    name: str
    description: str = ""
    kind: str = "normal"               # normal | shared


@dataclass(frozen=True)
class Rule:
    component: str
    type: str                          # dir | file | sym | block
    pattern: str
    id: str | None = None              # filled with r<position> when absent


@dataclass(frozen=True)
class ComponentModel:
    components: tuple[Component, ...] = ()
    mappings: tuple[tuple[str, str], ...] = ()          # expected (allowed) dependency directions: A -> B
    rules: tuple[Rule, ...] = ()
    version: int = 0                                    # set by ModelStore.save
    step: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "mappings", tuple((a, b) for a, b in self.mappings))
        object.__setattr__(self, "rules", tuple(r if r.id else replace(r, id=f"r{i}") for i, r in enumerate(self.rules, 1)))
        errs = validate(self)
        if errs:
            raise ModelError(errs)

    # -- lookups ---------------------------------------------------------------------------------------------------------
    def component(self, cid: str) -> Component:
        return self._by_id()[cid]

    def _by_id(self) -> dict[str, Component]:
        return {c.id: c for c in self.components}

    def allows(self, a: str, b: str) -> bool:
        """Is the dependency direction a -> b expected? (a component may always depend on itself.)"""
        return a == b or (a, b) in set(self.mappings)

    # -- plain data ------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": self.version, "step": self.step,
                "components": [{"id": c.id, "name": c.name, "description": c.description, "kind": c.kind} for c in self.components],
                "expected_mappings": [{"from": a, "to": b} for a, b in self.mappings],
                "rules": [{"id": r.id, "component": r.component, "type": r.type, "pattern": r.pattern} for r in self.rules]}

    @classmethod
    def from_dict(cls, d: dict) -> "ComponentModel":
        problems: list[str] = []
        if not isinstance(d, dict):
            raise ModelError([f"expected a mapping at the top level, got {type(d).__name__}"])
        unknown = sorted(set(d) - {"version", "step", "components", "expected_mappings", "rules"})
        if unknown:
            problems.append(f"unknown top-level keys: {', '.join(map(str, unknown))}")
        comps, maps, rules = [], [], []
        for i, c in enumerate(d.get("components") or []):
            if not isinstance(c, dict) or "id" not in c:
                problems.append(f"components[{i}]: needs a mapping with at least an id")
                continue
            extra = sorted(set(c) - {"id", "name", "description", "kind"})
            if extra:
                problems.append(f"components[{i}] ({c['id']}): unknown keys {', '.join(map(str, extra))}")
            comps.append(Component(str(c["id"]), str(c.get("name") or c["id"]), str(c.get("description") or ""), str(c.get("kind") or "normal")))
        for i, m in enumerate(d.get("expected_mappings") or []):
            pair = _pair(m)
            if pair is None:
                problems.append(f"expected_mappings[{i}]: want {{from: A, to: B}}, [A, B] or 'A -> B', got {m!r}")
            else:
                maps.append(pair)
        for i, r in enumerate(d.get("rules") or []):
            if not isinstance(r, dict) or not {"component", "type", "pattern"} <= set(r):
                problems.append(f"rules[{i}]: needs component, type and pattern")
                continue
            extra = sorted(set(r) - {"id", "component", "type", "pattern"})
            if extra:
                problems.append(f"rules[{i}]: unknown keys {', '.join(map(str, extra))}")
            rules.append(Rule(str(r["component"]), str(r["type"]), str(r["pattern"]), None if r.get("id") is None else str(r["id"])))
        if problems:
            raise ModelError(problems)
        version = d.get("version") or 0
        if not isinstance(version, int) or isinstance(version, bool):
            raise ModelError([f"version must be an integer, got {version!r}"])
        return cls(tuple(comps), tuple(maps), tuple(rules), version, None if d.get("step") is None else str(d["step"]))


def _pair(m) -> tuple[str, str] | None:
    if isinstance(m, dict) and set(m) == {"from", "to"}:
        return str(m["from"]), str(m["to"])
    if isinstance(m, (list, tuple)) and len(m) == 2:
        return str(m[0]), str(m[1])
    if isinstance(m, str) and m.count("->") == 1:
        a, b = (x.strip() for x in m.split("->"))
        return (a, b) if a and b else None
    return None


def validate(model: ComponentModel) -> list[str]:
    """Every problem with ``model`` (empty when it is fine)."""
    errs: list[str] = []
    seen: set[str] = set()
    for c in model.components:
        if not _ID.match(c.id):
            errs.append(f"component id {c.id!r} must be letters, digits, '_', '-' or '.'")
        if c.id in seen:
            errs.append(f"duplicate component id {c.id!r}")
        seen.add(c.id)
        if c.kind not in KINDS:
            errs.append(f"component {c.id!r}: kind {c.kind!r} is not one of {', '.join(KINDS)}")
    pairs: set[tuple[str, str]] = set()
    for a, b in model.mappings:
        for x in (a, b):
            if x not in seen:
                errs.append(f"expected mapping {a} -> {b}: unknown component {x!r}")
        if a == b:
            errs.append(f"expected mapping {a} -> {b}: a component may always depend on itself, drop it")
        elif (a, b) in pairs:
            errs.append(f"duplicate expected mapping {a} -> {b}")
        pairs.add((a, b))
    ids: set[str] = set()
    for r in model.rules:
        where = f"rule {r.id}"
        if r.id in ids:
            errs.append(f"duplicate rule id {r.id!r}")
        ids.add(r.id)
        if r.component not in seen:
            errs.append(f"{where}: unknown component {r.component!r}")
        if r.type not in RULE_TYPES:
            errs.append(f"{where}: type {r.type!r} is not one of {', '.join(RULE_TYPES)}")
            continue
        if not r.pattern.strip():
            errs.append(f"{where}: empty pattern")
            continue
        try:
            if r.type == "sym":
                compile_name(r.pattern)
            elif r.type in ("dir", "file"):
                GlobTrie().add(0, r.pattern, is_dir=r.type == "dir")
        except GlobError as e:
            errs.append(f"{where}: {e}")
    return errs


# -- files -----------------------------------------------------------------------------------------------------------------
def load_model(path: str | Path) -> ComponentModel:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        data = json.loads(text) if p.suffix == ".json" else parse_yaml(text) if p.suffix in (".yaml", ".yml") else None
    except ValueError as e:
        raise ModelError([f"{p.name}: {e}"]) from e
    if data is None:
        raise ModelError([f"{p.name}: only .json, .yaml and .yml models can be read"])
    return ComponentModel.from_dict(data)


def dump_model(model: ComponentModel, path: str | Path) -> None:
    p = Path(path)
    data = model.to_dict()
    if p.suffix == ".json":
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    elif p.suffix in (".yaml", ".yml"):
        text = dump_yaml(data) + "\n"
    else:
        raise ModelError([f"{p.name}: only .json, .yaml and .yml models can be written"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


class ModelStore:
    """One immutable file per loop step: ``<root>/model.v0001.json`` ... Versions only ever grow; ``save`` never overwrites."""

    def __init__(self, root: str | Path, fmt: str = "json"):
        if fmt not in ("json", "yaml"):
            raise ValueError("fmt is 'json' or 'yaml'")
        self.root, self.fmt = Path(root), fmt

    def _path(self, version: int, ext: str | None = None) -> Path:
        return self.root / f"model.v{version:04d}.{ext or self.fmt}"

    def versions(self) -> list[int]:
        out = []
        for p in self.root.glob("model.v*.*") if self.root.exists() else []:
            m = re.fullmatch(r"model\.v(\d+)\.(json|yaml|yml)", p.name)
            if m:
                out.append(int(m.group(1)))
        return sorted(set(out))

    def save(self, model: ComponentModel, step: str | None = None) -> ComponentModel:
        vs = self.versions()
        saved = replace(model, version=(vs[-1] + 1) if vs else 1, step=step if step is not None else model.step)
        dump_model(saved, self._path(saved.version))
        return saved

    def load(self, version: int | None = None) -> ComponentModel:
        vs = self.versions()
        if not vs:
            raise FileNotFoundError(f"no component model saved under {self.root}")
        v = vs[-1] if version is None else version
        if v not in vs:
            raise KeyError(f"component model version {v} not found (have {vs})")
        for ext in ("json", "yaml", "yml"):
            if self._path(v, ext).exists():
                return load_model(self._path(v, ext))
        raise FileNotFoundError(v)                                               # unreachable: versions() just saw it
