"""Checks of an HLD answer, in code.

Structure (``errors``)
  missing_row / duplicate_row / unknown_row / bad_row_positions        every row exactly once; positions 1..n
  missing_column / duplicate_column / unknown_column /
  column_without_blocks / bad_column_positions                         per row: exactly the columns with >= 1 block in that (row, column)
  missing_responsibility / unknown_responsibility / empty_text         every column that has blocks in some row has a responsibility;
                                                                       every row has a reason and an overview
Order (``violations``)
  An edge that goes from an EARLIER position to a LATER one is a violation: something is used before it is introduced. Counted for rows
  (row dependencies, hld/deps.py) and, inside each row, for the row's columns. Edges whose ends are not both placed are not counted
  (the structure errors say why). The order of a list is the sort by ``position`` (ties and gaps do not matter for counting).

A version is better than another when it has fewer structure errors, then fewer violated edges, then less violated weight.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .inputs import HldInputs


@dataclass
class Violation:
    scope: str                      # rows | columns
    row: str | None                 # the row whose columns they are (scope columns)
    source: str                     # placed earlier, uses ...
    target: str                     # ... this one, placed later
    edges: int
    weight: float
    source_pos: int
    target_pos: int

    def to_json(self) -> dict:
        return {"scope": self.scope, "row": self.row, "source": self.source, "target": self.target, "edges": self.edges,
                "weight": self.weight, "source_pos": self.source_pos, "target_pos": self.target_pos}

    def line(self) -> str:
        where = "rows" if self.scope == "rows" else f"columns of row {self.row}"
        return (f"{where}: {self.source} (position {self.source_pos}) uses {self.target} (position {self.target_pos}), which comes later: "
                f"{self.edges} edge{'s' if self.edges != 1 else ''}, weight {self.weight:g}")


@dataclass
class Report:
    errors: list[dict] = field(default_factory=list)            # {"code", "message", "row"?, "column"?}
    violations: list[Violation] = field(default_factory=list)
    edges_total: int = 0
    edges_violated: int = 0
    weight_violated: float = 0.0
    rows_edges: tuple[int, int] = (0, 0)                        # (violated, total) for row dependencies
    columns_edges: tuple[int, int] = (0, 0)

    @property
    def share(self) -> float:
        return self.edges_violated / self.edges_total if self.edges_total else 0.0

    @property
    def score(self) -> tuple[int, int, float]:
        return (len(self.errors), self.edges_violated, round(self.weight_violated, 6))

    def needs_revision(self, threshold: float) -> bool:
        return bool(self.errors) or self.share > threshold

    def ranked(self) -> list[Violation]:
        return sorted(self.violations, key=lambda v: (-v.weight, -v.edges, v.scope, v.row or "", v.source, v.target))

    def to_json(self) -> dict:
        return {"errors": self.errors, "violations": [v.to_json() for v in self.ranked()],
                "edges_total": self.edges_total, "edges_violated": self.edges_violated, "share": round(self.share, 6),
                "weight_violated": round(self.weight_violated, 6),
                "rows": {"violated": self.rows_edges[0], "total": self.rows_edges[1]},
                "columns": {"violated": self.columns_edges[0], "total": self.columns_edges[1]}}


def _order(items: list[dict], valid: set[str]) -> list[str]:
    """Ids by position (array order breaks ties); the first occurrence of an id only; only ids in ``valid``."""
    seen: list[str] = []
    for it in sorted(enumerate(items), key=lambda p: (p[1].get("position") if isinstance(p[1].get("position"), int) else 10**9, p[0])):
        i = it[1].get("id")
        if i in valid and i not in seen:
            seen.append(i)
    return seen


def _ids(items: list[dict]) -> list:
    return [it.get("id") for it in items]


def _positions_ok(items: list[dict]) -> bool:
    return sorted(it.get("position") for it in items if isinstance(it.get("position"), int)) == list(range(1, len(items) + 1)) \
        and all(isinstance(it.get("position"), int) for it in items)


def count_violations(row_order: list[str], column_orders: dict[str, list[str]], inputs: HldInputs) -> tuple[list[Violation], tuple[int, int], tuple[int, int]]:
    """(violations, (violated, total) of the row dependencies, same for the column dependencies). Totals count the edges whose two ends
    are both placed."""
    out: list[Violation] = []
    pos = {r: i + 1 for i, r in enumerate(row_order)}
    r_bad = r_tot = 0
    for (a, b), d in sorted(inputs.row_deps.items()):
        if a in pos and b in pos:
            r_tot += d.edges
            if pos[a] < pos[b]:
                r_bad += d.edges
                out.append(Violation("rows", None, a, b, d.edges, d.weight, pos[a], pos[b]))
    c_bad = c_tot = 0
    for row, deps in sorted(inputs.col_deps.items()):
        cpos = {c: i + 1 for i, c in enumerate(column_orders.get(row, []))}
        for (a, b), d in sorted(deps.items()):
            if a in cpos and b in cpos:
                c_tot += d.edges
                if cpos[a] < cpos[b]:
                    c_bad += d.edges
                    out.append(Violation("columns", row, a, b, d.edges, d.weight, cpos[a], cpos[b]))
    return out, (r_bad, r_tot), (c_bad, c_tot)


def check(hld: dict, inputs: HldInputs) -> Report:
    rep = Report()

    def err(code: str, message: str, **kw) -> None:
        rep.errors.append({"code": code, "message": message, **kw})

    rows = hld.get("rows") or []
    row_ids = [r.id for r in inputs.rows]
    got = _ids(rows)
    for rid in row_ids:
        n = got.count(rid)
        if n == 0:
            err("missing_row", f"row {rid} is not in the order", row=rid)
        elif n > 1:
            err("duplicate_row", f"row {rid} appears {n} times", row=rid)
    for rid in dict.fromkeys(g for g in got if g not in row_ids):
        err("unknown_row", f"{rid!r} is not a row", row=rid)
    if rows and not _positions_ok(rows):
        err("bad_row_positions", f"row positions must be exactly 1..{len(rows)}, each once")
    for r in rows:
        for key in ("reason", "overview"):
            if r.get("id") in row_ids and not str(r.get(key) or "").strip():
                err("empty_text", f"row {r.get('id')} has an empty {key}", row=r.get("id"))

    column_orders: dict[str, list[str]] = {}
    col_ids = {c.id for c in inputs.columns}
    for r in rows:
        rid = r.get("id")
        if rid not in row_ids or rid in column_orders:
            continue
        cols = r.get("columns") or []
        want = set(inputs.columns_of(rid))
        have = _ids(cols)
        for c in sorted(want):
            n = have.count(c)
            if n == 0:
                err("missing_column", f"row {rid}: column {c} has {inputs.cells[rid][c][0]} blocks in this row but is not in its order", row=rid, column=c)
            elif n > 1:
                err("duplicate_column", f"row {rid}: column {c} appears {n} times", row=rid, column=c)
        for c in dict.fromkeys(h for h in have if h not in want):
            if c in col_ids:
                err("column_without_blocks", f"row {rid}: column {c} has no blocks in this row", row=rid, column=c)
            else:
                err("unknown_column", f"row {rid}: {c!r} is not a column", row=rid, column=c)
        if cols and not _positions_ok(cols):
            err("bad_column_positions", f"row {rid}: column positions must be exactly 1..{len(cols)}, each once", row=rid)
        column_orders[rid] = _order(cols, want)

    resp = {c.get("id"): str(c.get("responsibility") or "").strip() for c in hld.get("columns") or []}
    for c in sorted(inputs.used_columns()):
        if not resp.get(c):
            err("missing_responsibility", f"column {c} has no responsibility statement", column=c)
    for c in resp:
        if c not in col_ids:
            err("unknown_responsibility", f"{c!r} is not a column", column=c)

    rep.violations, rep.rows_edges, rep.columns_edges = count_violations(_order(rows, set(row_ids)), column_orders, inputs)
    rep.edges_total = rep.rows_edges[1] + rep.columns_edges[1]
    rep.edges_violated = rep.rows_edges[0] + rep.columns_edges[0]
    rep.weight_violated = sum(v.weight for v in rep.violations)
    return rep
