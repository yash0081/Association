"""The combined grid: rows (what the system does) x columns (what it is made of), with a block count per cell.

``build_grid`` is a pure function of the two loops' final models; it reads nothing else. Input for the HLD phase.

    grid["cells"][row_id][column_id] = number of blocks that are in the row's trace (or marked foundation / cross-cutting for that row)
                                       AND mapped to that component. Only non-zero cells are listed.

A block can be in the traces of several rows (a shared function that was not marked), so a column's cells can add up to more than its
block count; ``totals.in_several_rows`` says how many blocks are counted more than once. Blocks of a row that no component rule maps
(or that sit in a rule conflict) are counted in the row's ``unmapped``; blocks of a component that no row reaches in the column's
``unreached``.
"""
from __future__ import annotations

from typing import Iterable

GRID_VERSION = 1


def _component_of(block_map: dict[str, str], block: str) -> str | None:
    c = block_map.get(block)
    return None if c is None or c == "unmapped" or c.startswith("conflict(") else c


def build_grid(rows: Iterable[dict], components: Iterable[dict], block_map: dict[str, str], changed: Iterable[str] = (), meta: dict | None = None) -> dict:
    """``rows``: dicts with id, name, type, description, triggers (list of ids) and blocks (the set of blocks the row covers: its trace for
    capability / system rows, its marked blocks for foundation / cross_cutting rows). ``components``: dicts with id, name, kind, description.
    ``block_map``: block -> component id | ``conflict(a|b)`` | ``unmapped`` (column loop's block_map)."""
    rows, components = list(rows), list(components)
    changed = frozenset(changed)
    comp_ids = [c["id"] for c in components]
    comp_totals = {c: 0 for c in comp_ids}
    n_unmapped = n_conflict = 0
    for b, c in block_map.items():
        if c in comp_totals:
            comp_totals[c] += 1
        elif c == "unmapped":
            n_unmapped += 1
        elif c.startswith("conflict("):
            n_conflict += 1
    seen: dict[str, int] = {}                                           # block -> number of rows that cover it
    cells: dict[str, dict[str, int]] = {}
    changed_cells: dict[str, dict[str, int]] = {}
    out_rows = []
    for r in rows:
        blocks = set(r["blocks"])
        cell, ccell, unmapped = {}, {}, 0
        for b in sorted(blocks):
            seen[b] = seen.get(b, 0) + 1
            c = _component_of(block_map, b)
            if c is None or c not in comp_totals:
                unmapped += 1
                continue
            cell[c] = cell.get(c, 0) + 1
            if b in changed:
                ccell[c] = ccell.get(c, 0) + 1
        cells[r["id"]] = dict(sorted(cell.items()))
        if ccell:
            changed_cells[r["id"]] = dict(sorted(ccell.items()))
        out_rows.append({"id": r["id"], "name": r["name"], "type": r["type"], "description": r.get("description", ""),
                         "triggers": len(r["triggers"]), "trigger_ids": list(r["triggers"]), "blocks": len(blocks), "unmapped": unmapped,
                         "changed_blocks": len(blocks & changed)})
    reached = set(seen)
    out_cols = []
    for c in components:
        in_rows = sum(1 for b in reached if _component_of(block_map, b) == c["id"])
        out_cols.append({"id": c["id"], "name": c["name"], "kind": c.get("kind", "normal"), "description": c.get("description", ""),
                         "blocks": comp_totals[c["id"]], "reached_by_rows": in_rows, "unreached": comp_totals[c["id"]] - in_rows,
                         "changed_blocks": sum(1 for b in changed if block_map.get(b) == c["id"])})
    grid = {
        "version": GRID_VERSION,
        "rows": out_rows,
        "columns": out_cols,
        "cells": cells,
        "totals": {"blocks": len(block_map), "mapped": sum(comp_totals.values()), "unmapped": n_unmapped, "conflict": n_conflict,
                   "in_a_row": len(reached), "in_no_row": max(0, len(block_map) - len(reached & set(block_map))),
                   "in_several_rows": sum(1 for n in seen.values() if n > 1),
                   "cells_nonzero": sum(len(c) for c in cells.values()), "changed_blocks": len(changed)},
        "notes": ("cells[row][column] = blocks in both; a block in several rows' traces is counted in each of them; a row's blocks "
                  "with no component are in rows[].unmapped; a component's blocks no row reaches are in columns[].unreached"),
    }
    if changed_cells:
        grid["changed_cells"] = changed_cells
    if meta:
        grid["meta"] = meta
    return grid


def row_records(session) -> list[dict]:
    """The row loop's final rows as ``build_grid`` input (a ``rows.RowSession``)."""
    out = []
    for r in session.model.rows:
        blocks = session.index.row(r) if r.type in ("capability", "system") else set(r.blocks)
        out.append({"id": r.id, "name": r.name, "type": r.type, "description": r.description, "triggers": list(r.triggers),
                    "blocks": set(blocks)})
    return out


def component_records(model) -> list[dict]:
    """The column loop's final components as ``build_grid`` input (a ``components.ComponentModel``)."""
    return [{"id": c.id, "name": c.name, "kind": c.kind, "description": c.description} for c in (model.components if model else [])]
