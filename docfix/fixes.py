"""The fixes, smallest first. Each works on a copy of the model and returns a ``Fix`` (the new model, what to recheck); a fix that cannot be made raises
``FixError`` with every reason at once. Nothing here calls a model except ``rewrite_cell`` (the EARS writer, with the issue) in session.py.

  rung 1  move_block(block, to_cell)         make ``to_cell`` the only home of the block (the old home is dropped, or kept as a reference)
  rung 2  reslice(block, mode)               "slice": try to slice it whatever its value; "annotate": keep it whole with notes
  rung 3  rewrite_cell(cell, issues)         (session.py) the EARS writer writes the cell's requirements again, told what was wrong
  rung 4  reorder_columns(row, order)        the doc order of the columns inside one row
  rung 5  edit_hld(patch)                    add_columns [{row, column, name?}] | merge_rows [{from, into}] | split_row [{row, new_row: {id, name}, blocks}] |
                                             reorder_rows [row ids]
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

from cells.model import Doc
from requirements.model import CALL_KINDS
from requirements.writer import auto_column, auto_row

from .model import DocModel, FixError

RUNG_TOOL = {1: "move_block", 2: "reslice", 3: "rewrite_cell", 4: "reorder_columns", 5: "edit_hld"}
HLD_KEYS = ("add_columns", "merge_rows", "split_row", "reorder_rows")


@dataclass
class Fix:
    model: DocModel
    summary: str
    checks: tuple[str, ...]
    link_cells: set[str] | None = None               # cells whose link check is rerun (None: all)
    critic_cells: set[str] | None = None


def _uses(model: DocModel) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for e in model.static.edges:
        if e.kind in CALL_KINDS and not e.hub and e.source != e.target:
            out.setdefault(e.source, set()).add(e.target)
    return out


def insert_ordered(model: DocModel, cell: str, block: str, home: bool) -> None:
    """Put a block in a cell after everything it uses there and before the first block that uses it (a call cycle: after what it uses)."""
    entries = model.members.setdefault(cell, [])
    uses = _uses(model)
    ids = [b for b, _ in entries]
    used = [ids.index(u) + 1 for u in uses.get(block, ()) if u in ids]
    users = [ids.index(b) for b in ids if block in uses.get(b, ())]
    pos = max(used) if used else (min(users) if users else len(ids))
    entries.insert(pos, (block, home))


def _cells_touching(model: DocModel, block: str) -> set[str]:
    return set(model.cells_of(block))


# ---- rung 1 -------------------------------------------------------------------------------------------------------------------------
def move_block(model: DocModel, block: str, to_cell: str, keep_reference: bool = False) -> Fix:
    if block not in model.static.blocks:
        raise FixError(f"unknown block {block!r}")
    if to_cell not in model.cell_ids():
        raise FixError(f"{to_cell!r} is not a cell of the HLD. Cells: {', '.join(model.cell_ids()[:12])}")
    homes = model.homes(block)
    if homes == [to_cell]:
        raise FixError(f"{to_cell} is already the only home of {block}")
    m = model.copy()
    before = _cells_touching(m, block)
    old = [c for c in homes if c != to_cell]
    for c in old:
        m.members[c] = [(b, False) if b == block else (b, h) for b, h in m.members[c]] if keep_reference else [(b, h) for b, h in m.members[c] if b != block]
    if any(b == block for b, _ in m.members.get(to_cell, ())):
        m.members[to_cell] = [(b, True) if b == block else (b, h) for b, h in m.members[to_cell]]
    else:
        insert_ordered(m, to_cell, block, True)
    rec = m.section_recs.get(block)
    if rec is not None:
        m.section_recs = {**m.section_recs, block: _rehome(rec, old, to_cell)}
    cells = before | _cells_touching(m, block) | {to_cell}
    where = ", ".join(old) if old else "no cell"
    return Fix(m, f"moved {block}: {where} -> {to_cell}" + (" (kept as a reference)" if old and keep_reference else ""),
               ("coverage", "not_in_hld", "order", "row_coherence", "slice", "link", "critic"), cells)


def _rehome(rec: dict, old: list[str], to_cell: str) -> dict:
    rec = copy.deepcopy(rec)
    rec["home"] = to_cell
    for s in rec["sections"]:
        cells = [to_cell if c in old else c for c in s.get("cells", ())]
        s["cells"] = list(dict.fromkeys(cells))
    return rec


# ---- rung 2 -------------------------------------------------------------------------------------------------------------------------
def reslice(model: DocModel, block: str, mode: str) -> Fix:
    if mode not in ("slice", "annotate"):
        raise FixError("mode is 'slice' or 'annotate'")
    if block not in model.static.blocks:
        raise FixError(f"unknown block {block!r}")
    cells = model.cells_of(block)
    if len(cells) < 2:
        raise FixError(f"{block} is in {len(cells)} cell(s): only a block shown in several cells is sliced or annotated")
    if model.force.get(block) == mode:
        raise FixError(f"{block} is already set to '{mode}'")
    m = model.copy()
    m.force[block] = mode
    return Fix(m, f"{'re-sliced' if mode == 'slice' else 'annotated instead of sliced'}: {block}", ("coverage", "slice", "link", "critic"), set(cells))


# ---- rung 4 -------------------------------------------------------------------------------------------------------------------------
def _row(hld: dict, row: str) -> dict | None:
    return next((r for r in hld["rows"] if r["id"] == row), None)


def reorder_columns(model: DocModel, row: str, order: list[str]) -> Fix:
    r = _row(model.hld, row)
    if r is None:
        raise FixError(f"unknown row {row!r}. Rows: {', '.join(x['id'] for x in model.hld['rows'])}")
    have = [c["id"] for c in sorted(r["columns"], key=lambda c: c.get("position", 0))]
    if sorted(order) != sorted(have) or len(set(order)) != len(order):
        raise FixError(f"order must list exactly the columns of row {row} once each: {', '.join(have)}")
    if list(order) == have:
        raise FixError(f"the columns of row {row} are already in this order")
    m = model.copy()
    mr = _row(m.hld, row)
    by = {c["id"]: c for c in mr["columns"]}
    mr["columns"] = [{**by[c], "position": i} for i, c in enumerate(order, 1)]
    return Fix(m, f"reordered the columns of row {row}: {', '.join(have)} -> {', '.join(order)}", ("order", "slice", "coverage", "link", "critic"),
               {f"{row}/{c}" for c in order})


# ---- rung 5 -------------------------------------------------------------------------------------------------------------------------
def _renumber(hld: dict) -> None:
    hld["rows"] = sorted(hld["rows"], key=lambda r: r["position"] if isinstance(r.get("position"), (int, float)) and not isinstance(r.get("position"), bool) else 10 ** 9)
    for i, r in enumerate(hld["rows"], 1):
        r["position"] = i


def _add_cell(m: DocModel, row: str, column: str, name: str | None, problems: list[str]) -> str | None:
    r = _row(m.hld, row)
    if r is None:
        problems.append(f"add_columns: unknown row {row!r}")
        return None
    if any(c["id"] == column for c in r["columns"]):
        problems.append(f"add_columns: row {row} already has the column {column!r}")
        return None
    known = next((c for c in m.hld["columns"] if c["id"] == column), None)
    if known is None:
        if not name:
            problems.append(f"add_columns: {column!r} is not a column of the HLD; give a name to create it")
            return None
        m.hld["columns"].append({"id": column, "name": name, "kind": "normal", "responsibility": ""})
        m.top.texts[column], m.top.source[column] = [auto_column(name, "")], "auto"
    r["columns"].append({"id": column, "name": (known or {}).get("name") or name, "position": len(r["columns"]) + 1, "reason": "added by the correction loop",
                         "blocks": 0, "changed_blocks": 0})
    cid = f"{row}/{column}"
    m.members.setdefault(cid, [])
    return cid


def edit_hld(model: DocModel, patch: dict) -> Fix:
    if not isinstance(patch, dict) or not patch:
        raise FixError("the patch is empty")
    bad = [k for k in patch if k not in HLD_KEYS]
    if bad:
        raise FixError(f"unknown patch keys: {', '.join(bad)}. Keys: {', '.join(HLD_KEYS)}")
    m = model.copy()
    problems: list[str] = []
    notes: list[str] = []
    touched: set[str] = set()
    for a in patch.get("add_columns", ()):
        cid = _add_cell(m, a["row"], a["column"], a.get("name"), problems)
        if cid is None:
            continue
        touched.add(cid)
        placed = 0
        for b in sorted(m.nat):
            miss = m.nat[b].get("missing", [])
            if cid in miss:
                m.nat[b]["missing"] = [x for x in miss if x != cid]
                if b not in m.static.blocks:
                    pass
                elif not m.homes(b):
                    insert_ordered(m, cid, b, True)
                elif not any(x == b for x, _ in m.members[cid]):
                    insert_ordered(m, cid, b, False)
                placed += 1
        notes.append(f"added {cid}" + (f" ({placed} block{'s' if placed != 1 else ''} placed in it)" if placed else ""))
    for mg in patch.get("merge_rows", ()):
        a, b = mg["from"], mg["into"]
        ra, rb = _row(m.hld, a), _row(m.hld, b)
        if ra is None or rb is None or a == b:
            problems.append(f"merge_rows: {a!r} into {b!r}: both must be different rows of the HLD")
            continue
        gone = {}
        for c in sorted(ra["columns"], key=lambda c: c.get("position", 0)):
            into = f"{b}/{c['id']}"
            if not any(x["id"] == c["id"] for x in rb["columns"]):
                _add_cell(m, b, c["id"], c.get("name"), problems)
            for blk, home in m.members.pop(f"{a}/{c['id']}", []):
                cur = m.members.setdefault(into, [])
                if any(x == blk for x, _ in cur):
                    if home:
                        m.members[into] = [(x, True) if x == blk else (x, h) for x, h in cur]
                else:
                    insert_ordered(m, into, blk, home)
            gone[f"{a}/{c['id']}"] = into
            m.stmts.pop(f"{a}/{c['id']}", None)
            m.critic.pop(f"{a}/{c['id']}", None)
            touched.add(into)
        m.hld["rows"] = [r for r in m.hld["rows"] if r["id"] != a]
        m.top.texts.pop(a, None)
        m.top.source.pop(a, None)
        m.section_recs = {k: _replace_cells(v, gone) for k, v in m.section_recs.items()}
        notes.append(f"merged row {a} into {b}")
    for sp in patch.get("split_row", ()):
        row, new = sp["row"], sp["new_row"]
        r = _row(m.hld, row)
        if r is None or any(x["id"] == new["id"] for x in m.hld["rows"]):
            problems.append(f"split_row: row {row!r} must exist and {new['id']!r} must be a new id")
            continue
        names = {c["id"] for c in r["columns"]}
        moving = set(sp["blocks"])
        homed = {b for c in names for b, h in m.members.get(f"{row}/{c}", ()) if h}
        if not moving or moving - homed:
            problems.append(f"split_row: blocks must be homed in a cell of row {row}: {', '.join(sorted(moving - homed)) or 'none given'}")
            continue
        nr = {**copy.deepcopy(r), "id": new["id"], "name": new.get("name") or new["id"], "position": r.get("position", 0) + 0.5, "overview": "", "reason": "split by the correction loop"}
        m.hld["rows"].append(nr)
        remap = {}
        for c in sorted(r["columns"], key=lambda c: c.get("position", 0)):
            old_id, new_id = f"{row}/{c['id']}", f"{new['id']}/{c['id']}"
            keep = [(b, h) for b, h in m.members.get(old_id, []) if b not in moving]
            moved = [(b, h) for b, h in m.members.get(old_id, []) if b in moving]
            m.members[old_id], m.members[new_id] = keep, moved
            remap[old_id] = new_id
            touched |= {old_id, new_id}
        for b in moving:
            if b in m.section_recs:
                m.section_recs = {**m.section_recs, b: _replace_cells(m.section_recs[b], remap)}
        m.top.texts[new["id"]], m.top.source[new["id"]] = [auto_row(nr["name"], "")], "auto"
        notes.append(f"split row {row}: {len(moving)} blocks into the new row {new['id']}")
    if "reorder_rows" in patch:
        want = list(patch["reorder_rows"])
        have = [r["id"] for r in sorted(m.hld["rows"], key=lambda r: r["position"])]
        if sorted(want) != sorted(have):
            problems.append(f"reorder_rows: list every row once: {', '.join(have)}")
        else:
            for i, rid in enumerate(want, 1):
                _row(m.hld, rid)["position"] = i
            notes.append("reordered rows: " + ", ".join(want))
    if problems:
        raise FixError("the patch was not applied:\n" + "\n".join(f"- {p}" for p in problems))
    _renumber(m.hld)
    live = {c.id for c in Doc(m.hld).cells}
    for c in [c for c in m.members if c not in live]:
        m.members.pop(c)
    for c in [c for c in m.stmts if c not in live]:
        m.stmts.pop(c)
    return Fix(m, "; ".join(notes), ("coverage", "not_in_hld", "order", "row_coherence", "slice", "link", "critic"), None)


def _replace_cells(rec: dict, remap: dict[str, str]) -> dict:
    rec = copy.deepcopy(rec)
    for s in rec["sections"]:
        s["cells"] = list(dict.fromkeys(remap.get(c, c) for c in s.get("cells", ())))
    if rec.get("home") in remap:
        rec["home"] = remap[rec["home"]]
    return rec
