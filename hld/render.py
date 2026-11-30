"""The user message of the HLD call: Phase 20's outputs, compressed with rank-then-budget.

Each section has a share of ``HldConfig.input_tokens``. Its items are ranked first, then taken in rank order until the share is used;
what does not fit is cut to less detail or left out, and the section says how much (so the model knows it is looking at a summary).

  Rows           ranked by changed share x trace size. Every row always has its line (it must be placed); the top ones in full (type,
                 triggers, trace size, changed share, description), the rest as ``id | name | type | trace N | changed P%``.
  Columns        ranked by changed blocks, then blocks. Every column has its line; descriptions are cut when the share is used up.
  Grid           per row, its columns with blocks (changed). NOT budgeted: the model may only order the columns that have blocks in a
                 row, so the list has to be complete. Rows in rank order, columns by block count.
  Row deps       "A -> B: n edges" (A's trace uses blocks first owned by B), by edges then weight, until the share is used.
  Column deps    per row (rank order), "c1 -> c2 n", by edges, until the share is used.
  Docs           READMEs first, then by depth: a short README in full, the others as an outline; until the share is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from harness.util import est_tokens

from .config import HldConfig
from .inputs import DocIn, HldInputs, RowIn


@dataclass
class Rendered:
    text: str
    tokens: int
    omitted: dict = field(default_factory=dict)         # what each section left out or cut: counts


def _cut(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: max(0, n - 1)].rstrip() + "…"


def _pct(x: float) -> str:
    return f"{round(100 * x)}%"


def _row_full(r: RowIn, cfg: HldConfig) -> str:
    trig = f"{r.triggers} triggers" + (f" ({r.trigger_summary})" if r.trigger_summary else "") if r.type in ("capability", "system") else "marked blocks, no triggers"
    return (f"{r.id} | {r.name} | {r.type} | {trig} | trace {r.trace_blocks} blocks | changed {_pct(r.changed_share)} | "
            f"{_cut(r.description, cfg.row_description_chars) or '-'}")


def _row_short(r: RowIn) -> str:
    return f"{r.id} | {r.name} | {r.type} | trace {r.trace_blocks} blocks | changed {_pct(r.changed_share)}"


def _take(lines: list[str], budget: int) -> tuple[list[str], int]:
    """The lines that fit in ``budget`` tokens, in order, and how many were left out."""
    out, used = [], 0
    for i, ln in enumerate(lines):
        t = est_tokens(ln) + 1
        if used + t > budget:
            return out, len(lines) - i
        out.append(ln)
        used += t
    return out, 0


def _doc_block(d: DocIn, cfg: HldConfig, depth: int, heads: int) -> str:
    head = f"{d.path} (~{d.tokens} tokens)"
    if d.text is not None:
        return head + " [full text]\n" + "\n".join("    " + ln for ln in d.text.strip().splitlines())
    hs = [h for h in d.outline if h[0] <= depth]
    if not hs:
        return head + " (no headings)"
    base = min(h[0] for h in hs)
    shown = hs[:heads]
    return head + "\n" + "\n".join(f"    {'  ' * (lv - base)}{title}" for lv, title in shown) + (f"\n    ... +{len(hs) - len(shown)} more headings" if len(hs) > len(shown) else "")


def render_inputs(inp: HldInputs, cfg: HldConfig | None = None) -> Rendered:
    cfg = cfg or HldConfig()
    share = {k: int(cfg.input_tokens * v) for k, v in cfg.shares.items()}
    omitted: dict = {}
    ranked = inp.ranked_rows()
    out: list[str] = []

    # rows
    full, cut = [], 0
    used = 0
    for r in ranked:
        f = _row_full(r, cfg)
        if used + est_tokens(f) + 1 <= share["rows"]:
            full.append(f)
            used += est_tokens(f) + 1
        else:
            full.append(_row_short(r))
            cut += 1
    omitted["rows_short"] = cut
    out += [f"# Rows ({len(ranked)}; every one must be placed), ranked by changed share x trace size",
            "id | name | type | triggers | trace size | changed share | description"] + full
    if cut:
        out.append(f"(the last {cut} rows are shortened to fit the budget)")

    # columns
    cols = sorted(inp.columns, key=lambda c: (-sum(inp.cells.get(r, {}).get(c.id, (0, 0))[1] for r in inp.cells),
                                              -sum(inp.cells.get(r, {}).get(c.id, (0, 0))[0] for r in inp.cells), c.id))
    lines, cut, used = [], 0, 0
    for c in cols:
        exp = f" | expected to use: {', '.join(c.expected)}" if c.expected else ""
        f = f"{c.id} | {c.name} | {c.kind} | {_cut(c.description, cfg.column_description_chars) or '-'}{exp}"
        if used + est_tokens(f) + 1 > share["columns"]:
            f = f"{c.id} | {c.name} | {c.kind}{exp}"
            cut += 1
        lines.append(f)
        used += est_tokens(f) + 1
    omitted["columns_short"] = cut
    out += ["", f"# Columns ({len(cols)}), ranked by changed blocks"] + lines
    if cut:
        out.append(f"(the last {cut} column descriptions are left out to fit the budget)")

    # grid (complete)
    out += ["", "# Grid: for each row, the columns that have blocks in it: column=blocks (changed blocks). Only these may be ordered in that row."]
    for r in ranked:
        cells = sorted(inp.cells.get(r.id, {}).items(), key=lambda kv: (-kv[1][0], kv[0]))
        out.append(f"{r.id}: " + (", ".join(f"{c}={n} ({ch})" for c, (n, ch) in cells) or "(no mapped blocks)"))

    # row dependencies
    rank_of = {r.id: i for i, r in enumerate(ranked)}
    deps = sorted(inp.row_deps.items(), key=lambda kv: (-kv[1].edges, -kv[1].weight, rank_of.get(kv[0][0], 0), kv[0]))
    lines, left = _take([f"{a} -> {b}: {d.edges} edges (weight {d.weight:g})" for (a, b), d in deps], share["row_deps"])
    omitted["row_deps"] = left
    out += ["", "# Dependencies between rows: A -> B n = n known edges from A's trace into blocks first owned by B (B must come before A)"]
    out += lines or ["(none)"]
    if left:
        out.append(f"(+{left} pairs with fewer edges left out)")

    # column dependencies per row
    lines, left, used = [], 0, 0
    pairs_left = 0
    for r in ranked:
        d = inp.col_deps.get(r.id) or {}
        if not d:
            continue
        items = sorted(d.items(), key=lambda kv: (-kv[1].edges, -kv[1].weight, kv[0]))
        text = f"{r.id}: " + ", ".join(f"{a} -> {b} {x.edges}" for (a, b), x in items)
        if used + est_tokens(text) + 1 > share["col_deps"]:
            kept, rest = [], len(items)
            for (a, b), x in items:
                piece = f"{a} -> {b} {x.edges}"
                if used + est_tokens(f"{r.id}: " + ", ".join(kept + [piece])) + 1 > share["col_deps"]:
                    break
                kept.append(piece)
                rest -= 1
            pairs_left += rest
            if kept:
                text = f"{r.id}: " + ", ".join(kept) + f", +{rest} more"
                lines.append(text)
                used += est_tokens(text) + 1
            continue
        lines.append(text)
        used += est_tokens(text) + 1
    omitted["col_deps"] = pairs_left
    out += ["", "# Dependencies between columns inside each row: c1 -> c2 n = n known edges from c1's blocks into c2's blocks of that row (c2 first)"]
    out += lines or ["(none)"]
    if pairs_left:
        out.append(f"({pairs_left} column pairs with fewer edges left out)")

    # docs
    docs = sorted(inp.docs, key=lambda d: (not d.readme, d.path.count("/"), d.path))
    blocks, used, shown = [], 0, 0
    for d in docs:
        for depth, heads in ((cfg.outline_depth, cfg.outline_headings), (1, 5)):
            b = _doc_block(d, cfg, depth, heads)
            if used + est_tokens(b) + 1 <= share["docs"]:
                blocks.append(b)
                used += est_tokens(b) + 1
                shown += 1
                break
        else:
            break
    omitted["docs"] = len(docs) - shown
    out += ["", "# Repo docs (READMEs first)"] + (blocks or ["(no docs)"])
    if omitted["docs"]:
        out.append(f"(+{omitted['docs']} more docs not shown)")
    text = "\n".join(out) + "\n"
    return Rendered(text, est_tokens(text), omitted)
