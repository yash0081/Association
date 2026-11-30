"""Building the slices of one block (pure code) and checking them.

Reveal model: every phase 23 section is revealed in the FIRST cell (doc order) among its cells. Steps:

  1. adjacent sections with the same first cell become one reveal
  2. a reveal shorter than ``min_reveal_lines`` joins the previous reveal (the next one when it is the first), keeping the other's cell
  3. more than ``max_reveals`` reveals (or fewer than two): the block is annotated instead
  4. context: for every reveal, the definitions (def-use inside the function, ``defuse.py``) of the names it uses that were defined in a reveal
     of ANOTHER cell, shown greyed and not owned
  5. checks: every line owned exactly once, every reveal in an HLD cell, no reveal before one it depends on in doc order

Any failed step gives a reason; the caller then annotates the block instead.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from sections.syntax import Syntax, find_function

from .config import SlicesConfig
from .defuse import analyze
from .model import BlockIn, Reveal, SlicesInput, slice_id

BIG = 10 ** 9


@dataclass
class Dep:
    reveal: str                                # the reveal that uses the name
    on: str                                    # the reveal that defines it
    name: str


def doc_sorted(cells, order: dict[str, int]) -> list[str]:
    return sorted(set(cells), key=lambda c: (order.get(c, BIG), c))


def first_cell(section: dict, order: dict[str, int]) -> str | None:
    cells = doc_sorted(section.get("cells") or (), order)
    return cells[0] if cells else None


# ---- value ---------------------------------------------------------------------------------------------------------------------------
def valuation(b: BlockIn, inp: SlicesInput) -> tuple[float, int]:
    """(value, raw lines): lines revealed outside the home cell, a changed line counting twice; and the same lines unweighted."""
    value, raw = 0.0, 0
    for s in b.sections:
        if first_cell(s, inp.cell_order) == b.home:
            continue
        for ln in range(s["start"], s["end"] + 1):
            raw += 1
            changed = b.status == "changed" and (b.changed_lines is None or ln in b.changed_lines)
            value += 2 if changed else 1
    return value, raw


# ---- reveals -------------------------------------------------------------------------------------------------------------------------
def _merge(a: Reveal, c: Reveal, cell: str, small: bool) -> Reveal:
    return Reveal("", a.start, c.end, cell, tuple(sorted(set(a.needed_in) | set(c.needed_in))), a.sections + c.sections,
                  a.merged_small or c.merged_small or small)


def build_reveals(b: BlockIn, inp: SlicesInput, cfg: SlicesConfig) -> tuple[list[Reveal] | None, str | None]:
    order = inp.cell_order
    secs = sorted(b.sections, key=lambda s: (s["start"], s["end"]))
    if not secs:
        return None, "the block has no labeled sections"
    reveals: list[Reveal] = []
    for s in secs:
        cell = first_cell(s, order)
        if cell is None:
            return None, f"section {s['start']}-{s['end']} belongs to no cell"
        info = {"start": s["start"], "end": s["end"], "method": s.get("method"), "evidence": s.get("evidence"), "rows": s.get("rows", [])}
        if s.get("condition"):
            info["condition"] = s["condition"]
        reveals.append(Reveal("", s["start"], s["end"], cell, tuple(doc_sorted(s["cells"], order)), [info]))

    def join_same_cell() -> None:
        out: list[Reveal] = []
        for r in reveals:
            if out and out[-1].cell == r.cell and out[-1].end + 1 == r.start:
                out[-1] = _merge(out[-1], r, r.cell, False)
            else:
                out.append(r)
        reveals[:] = out

    join_same_cell()
    while len(reveals) > 1:
        i = next((k for k, r in enumerate(reveals) if r.lines < cfg.min_reveal_lines), None)
        if i is None:
            break
        j = i - 1 if i > 0 else i + 1
        lo, hi = sorted((i, j))
        merged = _merge(reveals[lo], reveals[hi], reveals[j].cell, True)           # the cell of the reveal that absorbs the small one
        reveals[lo:hi + 1] = [merged]
        join_same_cell()
    if len(reveals) > cfg.max_reveals:
        return None, f"{len(reveals)} reveals, more than the limit of {cfg.max_reveals}"
    if len(reveals) < 2:
        return None, "one reveal only: there is nothing to slice"
    for r in reveals:
        r.id = slice_id(b.id, r.start, r.end)
    return reveals, None


# ---- context and dependencies ----------------------------------------------------------------------------------------------------------
def attach_context(b: BlockIn, reveals: list[Reveal], syn: Syntax, cfg: SlicesConfig) -> tuple[list[Dep] | None, str | None]:
    """Fills ``Reveal.context`` and returns the dependencies between reveals, or (None, why the analysis is not available)."""
    tree = syn.tree(b.file)
    fn = find_function(tree, b.start, b.end) if tree is not None else None
    if fn is None:
        return None, "no def-use analysis for this block (its file is not parsed or it is not a function)"
    du = analyze(tree, fn)

    def owner(line: int) -> Reveal | None:
        return next((r for r in reveals if r.start <= line <= r.end), None)

    deps: list[Dep] = []
    for r in reveals:
        seen: set[tuple[str, str]] = set()
        ctx: dict[tuple[int, int], dict] = {}
        for name, line in du.uses:
            if not (r.start <= line <= r.end):
                continue
            d = du.reaching(name, line)
            if d is None or r.start <= d.line <= r.end:
                continue
            o = owner(d.line)
            if o is None or o.id == r.id:
                continue
            if (name, o.id) not in seen:
                seen.add((name, o.id))
                deps.append(Dep(r.id, o.id, name))
            if o.cell != r.cell:
                key = (d.first, min(d.last, d.first + cfg.context_max_lines - 1))
                e = ctx.setdefault(key, {"start": key[0], "end": key[1], "names": [], "from": o.id, "from_cell": o.cell})
                if name not in e["names"]:
                    e["names"].append(name)
        r.context = sorted(ctx.values(), key=lambda e: (e["start"], e["end"]))
    return deps, None


# ---- checks --------------------------------------------------------------------------------------------------------------------------
def _runs(lines: list[int]) -> str:
    out, i = [], 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j + 1] == lines[j] + 1:
            j += 1
        out.append(str(lines[i]) if i == j else f"{lines[i]}-{lines[j]}")
        i = j + 1
    return ", ".join(out)


def check_slices(b: BlockIn, reveals: list[Reveal], deps: list[Dep], cell_order: dict[str, int]) -> list[str]:
    """The problems found (empty = fine): lines owned twice or not at all, a reveal outside the HLD, a reveal before one it depends on."""
    errors: list[str] = []
    owners: Counter = Counter()
    for r in reveals:
        owners.update(range(r.start, r.end + 1))
    twice = sorted(ln for ln, n in owners.items() if n > 1)
    outside = sorted(ln for ln in owners if not (b.start <= ln <= b.end))
    none = [ln for ln in range(b.start, b.end + 1) if ln not in owners]
    if twice:
        errors.append(f"lines owned more than once: {_runs(twice)}")
    if none:
        errors.append(f"lines owned by no reveal: {_runs(none)}")
    if outside:
        errors.append(f"lines outside the block: {_runs(outside)}")
    for r in reveals:
        if r.cell not in cell_order:
            errors.append(f"reveal {r.start}-{r.end} is in {r.cell}, which is not a cell of the HLD")
    by_id = {r.id: r for r in reveals}
    for d in deps:
        r, o = by_id[d.reveal], by_id[d.on]
        if r.cell in cell_order and o.cell in cell_order and cell_order[o.cell] > cell_order[r.cell]:
            errors.append(f"reveal {r.start}-{r.end} ({r.cell}) uses {d.name!r} defined in {o.start}-{o.end}, which is revealed later in {o.cell}")
    return errors


# ---- what every cell shows ---------------------------------------------------------------------------------------------------------------
def reveal_label(r: Reveal) -> str:
    cond = next((s["condition"] for s in r.sections if s.get("condition")), None)
    return f"lines {r.start}-{r.end}" + (f" ({cond})" if cond else "")


def cell_views(b: BlockIn, reveals: list[Reveal], inp: SlicesInput) -> dict[str, list[dict]]:
    """Cell -> what it shows of the block, in line order: its own reveals expanded (with their greyed context), the reveals it needs that an
    earlier cell revealed as one-line links. A reveal needed in no cell the block is in is not shown anywhere."""
    order = inp.cell_order
    cells = doc_sorted([c for r in reveals for c in r.needed_in] + list(b.cells) + [r.cell for r in reveals], order)
    out: dict[str, list[dict]] = {}
    for c in cells:
        entries = []
        for r in reveals:
            if r.cell == c:
                entries.append({"kind": "expanded", "slice": r.id, "start": r.start, "end": r.end, "context": r.context})
            elif c in r.needed_in:
                row = inp.cell_info.get(r.cell, (r.cell.split("/")[0], ""))[0]
                forward = order.get(r.cell, BIG) > order.get(c, BIG)
                entries.append({"kind": "link", "slice": r.id, "start": r.start, "end": r.end, "revealed_in": r.cell, "forward": forward,
                                "text": f"…{reveal_label(r)}, see §{row}.{b.name}"})
        if entries:
            out[c] = entries
    return out


def plan_block(b: BlockIn, inp: SlicesInput, cfg: SlicesConfig, syn: Syntax) -> tuple[list[Reveal] | None, str | None]:
    """The checked reveals of the block, or (None, the reason it has to be annotated)."""
    reveals, why = build_reveals(b, inp, cfg)
    if reveals is None:
        return None, why
    deps, why = attach_context(b, reveals, syn, cfg)
    if deps is None:
        return None, why
    errors = check_slices(b, reveals, deps, inp.cell_order)
    if errors:
        return None, "check failed: " + "; ".join(errors)
    return reveals, None
