"""Applying the rules of a component model to blocks (docs/column finding and row finding loops.md, "Applying rules"). Pure code.

    applied = apply_rules(model, blocks)        # blocks: anything with .id, .file, .name_path (adapter.schema.Block)
    applied.assignments[block_id]               # Resolution: component | conflict(candidates) | unmapped
    applied.rules["r3"]                         # RuleStats: matched / decided / conflicted (matched == 0: a dead rule)

Per block, every rule that matches it is collected:

  dir    the rule's glob matches a folder above the file (the repo root is the folder ``''``). A dir rule covers everything below.
  file   the glob matches the whole file path.
  sym    the glob matches the block's qualified name (``Account.deposit``; ``*`` also crosses dots) or the name of a declaration
         that encloses it (``Account`` covers ``Account.deposit``). The file-level block has no name.
  block  the pattern is the block id, or the id of an enclosing declaration (``f.py::Account`` covers ``f.py::Account.deposit``).

and the most specific kind wins: block > sym > file > dir. Within a kind the order is: dir rules, the deepest matched folder;
sym / block rules, the deepest matched declaration (the block's own name beats an enclosing class's); then fewer wildcards
(``src/auth`` beats ``src/*``, ``Account.deposit`` beats ``Account.*``). If the rules still tied at the top name more than one
component, the block is a conflict; with no matching rule it is unmapped. Tied rules naming the same component are fine.

Speed: dir / file globs live in a segment trie (components.globs) and are matched once per file, not per block; sym rules use a
name index (exact names by hash, prefix / suffix patterns by bisect on sorted names, only fully floating patterns scan the distinct
names); block rules are an id lookup. So the cost is about the number of files plus the number of blocks.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field

from .globs import WILD, GlobTrie, compile_name, expand_braces, wild_name
from .model import ComponentModel

COMPONENT, CONFLICT, UNMAPPED = "component", "conflict", "unmapped"


@dataclass(frozen=True, slots=True)
class Resolution:
    status: str                              # component | conflict | unmapped
    component: str | None = None             # the component, when status == component
    candidates: tuple[str, ...] = ()         # the components tied for the block, sorted (one entry unless conflict)
    level: str | None = None                 # block | sym | file | dir: the specificity that decided; None when unmapped
    rules: tuple[str, ...] = ()              # ids of the winning rules

    def to_json(self) -> dict:
        return {"status": self.status, "component": self.component, "candidates": list(self.candidates), "level": self.level,
                "rules": list(self.rules)}


@dataclass(frozen=True)
class RuleStats:
    rule: str
    component: str
    type: str
    pattern: str
    matched: int = 0           # blocks the rule matches, whether or not it wins
    decided: int = 0           # blocks where it is among the most specific matches (it decides, alone or tied)
    conflicted: int = 0        # of those, blocks that ended in a conflict

    @property
    def dead(self) -> bool:
        return self.matched == 0

    @property
    def shadowed(self) -> int:
        """Blocks it matches but a more specific rule overrides."""
        return self.matched - self.decided

    def to_json(self) -> dict:
        return {"rule": self.rule, "component": self.component, "type": self.type, "pattern": self.pattern, "matched": self.matched,
                "decided": self.decided, "conflicted": self.conflicted, "shadowed": self.shadowed, "dead": self.dead}


@dataclass
class Applied:
    assignments: dict[str, Resolution]                       # block id -> resolution, in the order the blocks were given
    rules: dict[str, RuleStats]                              # rule id -> stats, in model order
    model_version: int = 0
    _counts: dict = field(default_factory=dict, repr=False)

    def component_of(self, block_id: str) -> str | None:
        return self.assignments[block_id].component

    def blocks_of(self, component: str) -> list[str]:
        return [b for b, r in self.assignments.items() if r.component == component]

    def conflicts(self) -> list[str]:
        return [b for b, r in self.assignments.items() if r.status == CONFLICT]

    def unmapped(self) -> list[str]:
        return [b for b, r in self.assignments.items() if r.status == UNMAPPED]

    def dead_rules(self) -> list[str]:
        return [r.rule for r in self.rules.values() if r.dead]

    def counts(self) -> dict:
        """{'blocks', 'unmapped', 'conflict', 'components': {id: n}} (computed once)."""
        if not self._counts:
            comps: dict[str, int] = {}
            n = {UNMAPPED: 0, CONFLICT: 0}
            for r in self.assignments.values():
                if r.status == COMPONENT:
                    comps[r.component] = comps.get(r.component, 0) + 1
                else:
                    n[r.status] += 1
            self._counts = {"blocks": len(self.assignments), **n, "components": dict(sorted(comps.items()))}
        return self._counts

    def to_json(self, include_blocks: bool = True) -> dict:
        out = {"model_version": self.model_version, "counts": self.counts(), "dead_rules": self.dead_rules(),
               "rules": [r.to_json() for r in self.rules.values()]}
        if include_blocks:
            out["blocks"] = {b: r.to_json() for b, r in self.assignments.items()}
        return out


_UNMAPPED = Resolution(UNMAPPED)


def _resolve(level: str, kept: list[int], comp: list[str], rule_ids: list[str]) -> Resolution:
    cands = tuple(sorted({comp[r] for r in kept}))
    ids = tuple(rule_ids[r] for r in sorted(set(kept)))
    if len(cands) == 1:
        return Resolution(COMPONENT, cands[0], cands, level, ids)
    return Resolution(CONFLICT, None, cands, level, ids)


class _FileInfo:
    __slots__ = ("res", "kept", "matched", "n", "fell")

    def __init__(self, res, kept, matched):
        self.res, self.kept, self.matched, self.n, self.fell = res, kept, matched, 0, 0


def _sym_hits(pattern: str, names: list[str], reversed_names: list[str], name_set: set[str]) -> dict[str, int]:
    """{distinct name: wild count} for the names matching one sym pattern (the least wild brace alternative that matches)."""
    hits: dict[str, int] = {}

    def add(n: str, w: int) -> None:
        if w < hits.get(n, 1 << 30):
            hits[n] = w

    for alt in expand_braces(pattern):
        if not any(c in alt for c in WILD):
            if alt in name_set:
                add(alt, 0)
            continue
        rx, w = compile_name(alt)[0], wild_name(alt)
        cut = min(alt.index(c) for c in WILD if c in alt)
        prefix = alt[:cut]
        suffix = "" if "[" in alt else alt[max(alt.rfind("*"), alt.rfind("?")) + 1:]
        if prefix:
            i = bisect_left(names, prefix)
            while i < len(names) and names[i].startswith(prefix):
                if rx.fullmatch(names[i]):
                    add(names[i], w)
                i += 1
        elif suffix:
            key = suffix[::-1]
            i = bisect_left(reversed_names, key)
            while i < len(reversed_names) and reversed_names[i].startswith(key):
                n = reversed_names[i][::-1]
                if rx.fullmatch(n):
                    add(n, w)
                i += 1
        else:
            for n in names:
                if rx.fullmatch(n):
                    add(n, w)
    return hits


def _top(scored: dict[int, tuple]) -> list[int]:
    """The rules holding the highest score."""
    best = max(scored.values())
    return sorted(r for r, v in scored.items() if v == best)


def apply_rules(model: ComponentModel, blocks) -> Applied:
    blocks = list(blocks)
    rules = model.rules
    comp = [r.component for r in rules]
    rule_ids = [r.id for r in rules]
    matched = [0] * len(rules)
    decided = [0] * len(rules)
    conflicted = [0] * len(rules)

    trie = GlobTrie()
    block_rules: dict[str, list[int]] = {}
    sym_rules = []
    for i, r in enumerate(rules):
        if r.type in ("dir", "file"):
            trie.add(i, r.pattern, is_dir=r.type == "dir")
        elif r.type == "block":
            block_rules.setdefault(r.pattern.strip(), []).append(i)
        else:
            sym_rules.append(i)

    sym_hits: dict[str, list[tuple[int, int]]] = {}                    # name (or enclosing name) -> [(rule, wild)]
    if sym_rules:
        names_all: set[str] = set()
        for b in blocks:
            n = b.name_path
            while n and n not in names_all:                                # the name and every enclosing name
                names_all.add(n)
                n = n.rpartition(".")[0]
        names = sorted(names_all)
        rev = sorted(n[::-1] for n in names)
        for i in sym_rules:
            for n, w in _sym_hits(rules[i].pattern.strip(), names, rev, names_all).items():
                sym_hits.setdefault(n, []).append((i, w))
    sym_cache: dict[str, tuple | None] = {}                            # name_path -> (rules covering it, Resolution, kept)

    def sym_for(name: str):
        if name in sym_cache:
            return sym_cache[name]
        scored: dict[int, tuple[int, int]] = {}
        parts = name.split(".")
        for k in range(1, len(parts) + 1):
            for r, w in sym_hits.get(".".join(parts[:k]), ()):
                if (k, -w) > scored.get(r, (0, 0)):
                    scored[r] = (k, -w)                                    # a rule's best: the deepest name, then least wild
        out = None
        if scored:
            kept = _top(scored)
            out = (tuple(scored), _resolve("sym", kept, comp, rule_ids), kept)
        sym_cache[name] = out
        return out

    files: dict[str, _FileInfo] = {}
    out: dict[str, Resolution] = {}
    for b in blocks:
        info = files.get(b.file)
        if info is None:
            dir_matched, file_matched = trie.match_file(b.file)
            if file_matched:
                least = min(file_matched.values())
                kept, level = sorted(r for r, w in file_matched.items() if w == least), "file"
            elif dir_matched:
                kept, level = _top(dir_matched), "dir"
            else:
                kept, level = [], None
            info = files[b.file] = _FileInfo(_resolve(level, kept, comp, rule_ids) if kept else _UNMAPPED, kept,
                                             list(dir_matched) + list(file_matched))
        info.n += 1
        res = None
        if block_rules:
            scored = {}
            parts = b.name_path.split(".") if b.name_path else ()
            for r in block_rules.get(b.id, ()):
                scored[r] = (len(parts), 0)
            for k in range(len(parts) - 1, 0, -1):                       # enclosing declarations, nearest first
                for r in block_rules.get(f"{b.file}::{'.'.join(parts[:k])}", ()):
                    scored.setdefault(r, (k, 0))
            if scored:
                for r in scored:
                    matched[r] += 1
                kept = _top(scored)
                res = _resolve("block", kept, comp, rule_ids)
                for r in kept:
                    decided[r] += 1
                    if res.status == CONFLICT:
                        conflicted[r] += 1
        sym = sym_for(b.name_path) if (sym_rules and b.name_path) else None
        if sym:
            for r in sym[0]:
                matched[r] += 1
            if res is None:
                res = sym[1]
                for r in sym[2]:
                    decided[r] += 1
                    if res.status == CONFLICT:
                        conflicted[r] += 1
        if res is None:
            info.fell += 1
            res = info.res
        out[b.id] = res

    for info in files.values():
        for r in info.matched:
            matched[r] += info.n
        for r in info.kept:
            decided[r] += info.fell
            if info.res.status == CONFLICT:
                conflicted[r] += info.fell
    stats = {rule_ids[i]: RuleStats(rule_ids[i], r.component, r.type, r.pattern, matched[i], decided[i], conflicted[i])
             for i, r in enumerate(rules)}
    return Applied(out, stats, model.version)
