"""Patches to a component model: the edits the column loop makes in Phase B.

    new_model, notes = apply_patch(model, {"add_rules": [{"component": "billing", "type": "dir", "pattern": "src/pay"}],
                                           "remove_rules": ["r3"], "add_mappings": [{"from": "api", "to": "billing"}]})

Keys (every one optional, at least one needed), applied in this order within each kind: remove, edit, add.

    components   add_components [{id, name, description?, kind?}]   edit_components [{id, name?, description?, kind?}]
                 remove_components [id]   (its rules and expected mappings go with it; ``notes`` says which)
    rules        add_rules [{component, type, pattern}]   edit_rules [{id, component?, type?, pattern?}]   remove_rules [rule id]
    mappings     add_mappings [{from, to}]   remove_mappings [{from, to}]

Rule ids stay what they were (a new rule gets ``r<highest number + 1>``), so the ids in issues and per-rule stats keep their
meaning across edits. Every problem is collected and raised as one ``ModelError`` (the model is unchanged then): a patch the
model wrote can be corrected in one round trip. The result is validated like any model (globs, unknown components, ...).
"""
from __future__ import annotations

import re
from dataclasses import replace

from .model import Component, ComponentModel, ModelError, Rule, _pair

KEYS = ("add_components", "edit_components", "remove_components", "add_rules", "edit_rules", "remove_rules",
        "add_mappings", "remove_mappings")
_RULE_N = re.compile(r"r(\d+)$")


def _items(patch: dict, key: str, problems: list[str]) -> list:
    v = patch.get(key) or []
    if not isinstance(v, list):
        problems.append(f"{key}: expected a list, got {type(v).__name__}")
        return []
    return v


def apply_patch(model: ComponentModel, patch: dict) -> tuple[ComponentModel, list[str]]:
    problems: list[str] = []
    notes: list[str] = []
    if not isinstance(patch, dict):
        raise ModelError([f"patch must be a mapping, got {type(patch).__name__}"])
    unknown = sorted(set(patch) - set(KEYS))
    if unknown:
        problems.append(f"unknown patch keys: {', '.join(map(str, unknown))} (allowed: {', '.join(KEYS)})")
    if not any(patch.get(k) for k in KEYS):
        problems.append("the patch changes nothing: give at least one of " + ", ".join(KEYS))

    comps: dict[str, Component] = {c.id: c for c in model.components}
    rules: dict[str, Rule] = {r.id: r for r in model.rules}
    maps: list[tuple[str, str]] = list(model.mappings)

    # -- components -------------------------------------------------------------------------------------------------------------
    for cid in _items(patch, "remove_components", problems):
        if cid not in comps:
            problems.append(f"remove_components: no component {cid!r}")
            continue
        del comps[cid]
        gone_rules = [rid for rid, r in rules.items() if r.component == cid]
        gone_maps = [m for m in maps if cid in m]
        for rid in gone_rules:
            del rules[rid]
        maps = [m for m in maps if cid not in m]
        notes.append(f"removed component {cid}" + (f" with its rules {', '.join(gone_rules)}" if gone_rules else "")
                     + (f" and mappings {', '.join(f'{a}->{b}' for a, b in gone_maps)}" if gone_maps else ""))
    for i, e in enumerate(_items(patch, "edit_components", problems)):
        if not isinstance(e, dict) or "id" not in e:
            problems.append(f"edit_components[{i}]: needs an id")
        elif e["id"] not in comps:
            problems.append(f"edit_components[{i}]: no component {e['id']!r}")
        elif (extra := sorted(set(e) - {"id", "name", "description", "kind"})):
            problems.append(f"edit_components[{i}] ({e['id']}): unknown keys {', '.join(map(str, extra))}")
        else:
            c = comps[e["id"]]
            comps[c.id] = replace(c, **{k: str(e[k]) for k in ("name", "description", "kind") if k in e})
    for i, a in enumerate(_items(patch, "add_components", problems)):
        if not isinstance(a, dict) or "id" not in a:
            problems.append(f"add_components[{i}]: needs an id and a name")
        elif a["id"] in comps:
            problems.append(f"add_components[{i}]: component {a['id']!r} already exists (use edit_components)")
        elif (extra := sorted(set(a) - {"id", "name", "description", "kind"})):
            problems.append(f"add_components[{i}] ({a['id']}): unknown keys {', '.join(map(str, extra))}")
        else:
            comps[str(a["id"])] = Component(str(a["id"]), str(a.get("name") or a["id"]), str(a.get("description") or ""), str(a.get("kind") or "normal"))

    # -- rules ----------------------------------------------------------------------------------------------------------------------
    for rid in _items(patch, "remove_rules", problems):
        if rid not in rules:
            problems.append(f"remove_rules: no rule {rid!r}" + (" (it went with a removed component)" if rid in {r.id for r in model.rules} else ""))
        else:
            del rules[rid]
    for i, e in enumerate(_items(patch, "edit_rules", problems)):
        if not isinstance(e, dict) or "id" not in e:
            problems.append(f"edit_rules[{i}]: needs an id")
        elif e["id"] not in rules:
            problems.append(f"edit_rules[{i}]: no rule {e['id']!r}")
        elif (extra := sorted(set(e) - {"id", "component", "type", "pattern"})):
            problems.append(f"edit_rules[{i}] ({e['id']}): unknown keys {', '.join(map(str, extra))}")
        else:
            rules[e["id"]] = replace(rules[e["id"]], **{k: str(e[k]) for k in ("component", "type", "pattern") if k in e})
    nxt = max([int(m.group(1)) for r in model.rules if (m := _RULE_N.match(r.id or ""))] + [0]) + 1
    for i, a in enumerate(_items(patch, "add_rules", problems)):
        if not isinstance(a, dict) or not {"component", "type", "pattern"} <= set(a):
            problems.append(f"add_rules[{i}]: needs component, type and pattern")
        elif (extra := sorted(set(a) - {"component", "type", "pattern"})):
            problems.append(f"add_rules[{i}]: unknown keys {', '.join(map(str, extra))}")
        else:
            rules[f"r{nxt}"] = Rule(str(a["component"]), str(a["type"]), str(a["pattern"]), f"r{nxt}")
            nxt += 1

    # -- mappings ---------------------------------------------------------------------------------------------------------------------
    for i, m in enumerate(_items(patch, "remove_mappings", problems)):
        pair = _pair(m)
        if pair is None or pair not in maps:
            problems.append(f"remove_mappings[{i}]: no expected mapping {m!r}")
        else:
            maps.remove(pair)
    for i, m in enumerate(_items(patch, "add_mappings", problems)):
        pair = _pair(m)
        if pair is None:
            problems.append(f"add_mappings[{i}]: want {{from: A, to: B}}, got {m!r}")
        elif pair in maps:
            problems.append(f"add_mappings[{i}]: {pair[0]} -> {pair[1]} already exists")
        else:
            maps.append(pair)

    if problems:
        raise ModelError(problems)
    new = ComponentModel(tuple(comps.values()), tuple(maps), tuple(rules.values()), model.version, model.step)      # validates
    return new, notes
