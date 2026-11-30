"""Render the finished doc (phase 26's ``final_doc/`` plus the static inputs) to Markdown and a JSON sidecar. Pure code, no model call, no clock: the same files
give the same bytes.

    ri = RenderInput(...)            # docgen.load.render_input(...) builds it from a run directory
    out = render(ri)                 # Rendered: .markdown, .sidecar, .owned (the checks read these)

Layout: title, PR summary, HLD overview, one section per row (``R<n>``) with one subsection per column (``R<n>.C<m>``), interfaces per column pair, supporting
code, open issues. Every requirement id (``R1.C2.3``), row (``R1``), cell (``R1.C2``), column (``C2``), slice / block item and issue is an anchor
(``<a id="...">``), and every pair of things that refer to each other links both ways (a requirement cites an item, the item lists the requirements citing it).

Code. An item shows its lines ``start..end`` minus the lines of the blocks nested inside it (a class without its methods, a file without its functions): those are
the item's *owned* lines; each nested block is one ``...`` line, linked to its own item when it has one. A changed line (``git diff -U0``, head side) is marked
``+``, a greyed context line ``~``. Every changed line is owned by exactly one item: the cell items, the supporting blocks, the changed blocks that no cell
holds, and, for lines in no block at all (files the index does not parse), plain line ranges.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from requirements import RequirementsInput
from requirements.model import CellDoc, Item

SIDECAR_VERSION = 1


# ---- input -------------------------------------------------------------------------------------------------------------------------
@dataclass
class RenderInput:
    inp: RequirementsInput                                       # the FINAL hld, cells, slices, annotations, and every block the doc can show
    requirements: dict                                           # requirements.json
    links: dict                                                  # links.json
    interfaces: list[dict]                                       # interfaces.json "pairs"
    open_issues: dict = field(default_factory=lambda: {"issues": [], "threshold": None, "status": "", "total_severity": 0.0})
    accepted: list[dict] = field(default_factory=list)
    supporting: list[dict] = field(default_factory=list)         # phase 22: [{"block", "reason", "by"}]
    changed: frozenset[str] = frozenset()                        # every changed block at head
    diff: dict[str, frozenset[int]] = field(default_factory=dict)  # file -> lines added or changed at head
    spans: dict[str, list[tuple[int, int, str, str]]] = field(default_factory=dict)   # file -> (start, end, block, kind) of every block, for the nesting
    meta: dict = field(default_factory=dict)                     # title, repo, base, head, commits [{sha, subject}], files_changed, ...
    req_cfg: object = None                                       # the RequirementsConfig the cell documents were built with (None: the default)


@dataclass
class Rendered:
    markdown: str
    sidecar: dict
    owned: list[dict]                                            # {anchor, file, segments [[a, b]], where}: the lines each item owns (the checks count them)


# ---- anchors, small helpers --------------------------------------------------------------------------------------------------------
def anchor_of(item_id: str) -> str:
    """A fragment-safe anchor for a slice or block id (``src/a.py::f#1a2b3c4d``)."""
    return "s-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", item_id).strip("-")[-48:] + "-" + hashlib.sha1(item_id.encode("utf8")).hexdigest()[:8]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-")


def _short(bid: str) -> str:
    file, _, name = bid.partition("::")
    return name or file.rsplit("/", 1)[-1]


def _nests(inner: tuple, outer: tuple) -> bool:
    """``inner`` and ``outer`` are (start, end, id, kind). Equal ranges: the file block holds everything, else the longer id is the inner one."""
    (s, e, i, k), (os_, oe, oi, ok) = inner, outer
    if i == oi or not (os_ <= s and e <= oe):
        return False
    if (s, e) != (os_, oe):
        return True
    rank = lambda kind: 0 if kind == "file" else 1                    # noqa: E731
    return (rank(k), i) > (rank(ok), oi)


def children_of(spans: list[tuple[int, int, str, str]], bid: str, start: int, end: int) -> list[tuple[int, int, str]]:
    """The largest blocks nested in the block ``bid`` (start..end), by start line."""
    me = next((x for x in spans if x[2] == bid), (start, end, bid, ""))
    cands = sorted((x for x in spans if _nests(x, me)), key=lambda x: (x[0], -x[1], x[2]))
    out: list[tuple[int, int, str, str]] = []
    for x in cands:
        if out and x[0] >= out[-1][0] and x[1] <= out[-1][1]:
            continue
        out.append(x)
    return [(s, e, i) for s, e, i, _ in out]


def segments(start: int, end: int, kids: list[tuple[int, int, str]]) -> tuple[list[list[int]], list[list]]:
    """(owned line runs, nested blocks) of a range, nested blocks clipped to the range."""
    owned: list[list[int]] = []
    nested: list[list] = []
    cur = start
    for s, e, i in sorted(kids):
        s, e = max(s, start), min(e, end)
        if e < s or e < cur:
            continue
        s = max(s, cur)
        if s > cur:
            owned.append([cur, s - 1])
        nested.append([s, e, i])
        cur = e + 1
    if cur <= end:
        owned.append([cur, end])
    return owned, nested


def _fence(texts) -> str:
    longest = max([len(m) for t in texts for m in re.findall(r"`+", t)] or [0])
    return "`" * max(3, longest + 1)


class _Text:
    def __init__(self, read):
        self.read, self.cache = read, {}

    def lines(self, file: str) -> list[str]:
        if file not in self.cache:
            self.cache[file] = (self.read(file) or "").splitlines()
        return self.cache[file]


# ---- the renderer ------------------------------------------------------------------------------------------------------------------
class Renderer:
    def __init__(self, ri: RenderInput):
        self.ri = ri
        self.inp = ri.inp
        self.text = _Text(ri.inp.text)
        self.out: list[str] = []
        self.anchors: dict[str, str] = {}                        # anchor -> kind
        self.link_pairs: list[dict] = []
        self.owned: list[dict] = []
        self.home_anchor: dict[str, str] = {}                    # block -> anchor of its first owned item
        self.item_anchor: dict[str, str] = {}                    # item id -> anchor (the first one)
        self.item_cell: dict[str, str] = {}                      # anchor -> cell prefix that shows it
        rows = sorted(ri.inp.hld.get("rows", []), key=lambda r: (r.get("position", 0), r["id"]))
        self.reqs = ri.requirements
        self.row_req = {r["hld_id"]: r for r in ri.requirements.get("rows", [])}
        self.col_req = {c["hld_id"]: c for c in ri.requirements.get("columns", [])}
        self.cell_rec = {c["cell"]: c for c in ri.requirements.get("cells", [])}
        self.cell_prefix = {cid: rec["id"] for cid, rec in self.cell_rec.items()}
        self.prefix_cell = {v: k for k, v in self.cell_prefix.items()}
        self.rows = rows
        self.req_by_id = {r["id"]: r for c in ri.requirements.get("cells", []) for r in c["requirements"]}
        self.docs = _docs(ri)
        self.issues_of_cell: dict[str, list[dict]] = {}
        for i in ri.open_issues.get("issues", []):
            for c in i.get("cells", i.get("subjects", [])):
                if c in self.cell_prefix:
                    self.issues_of_cell.setdefault(c, []).append(i)

    # -- anchors -----------------------------------------------------------------------------------------------------------------
    def claim(self, anchor: str, kind: str) -> str:
        base, n = anchor, 1
        while anchor in self.anchors:
            n += 1
            anchor = f"{base}-{n}"
        self.anchors[anchor] = kind
        return anchor

    def link(self, src: str, dst: str, kind: str) -> None:
        self.link_pairs.append({"from": src, "to": dst, "kind": kind})

    def w(self, *lines: str) -> None:
        self.out.extend(lines)

    # -- code ----------------------------------------------------------------------------------------------------------------------
    def kids(self, bid: str, file: str, start: int, end: int) -> list[tuple[int, int, str]]:
        return children_of(self.ri.spans.get(file, []), bid, start, end)

    def code(self, bid: str, file: str, start: int, end: int, context: list[dict] | None = None) -> dict:
        """The item's lines: owned runs, nested blocks, and the printable lines."""
        lines = self.text.lines(file)
        diff = self.ri.diff.get(file, frozenset())
        owned, nested = segments(start, end, self.kids(bid, file, start, end))
        rows: list[list] = []
        for a, b in owned:
            rows += [[n, lines[n - 1] if n <= len(lines) else "", 1 if n in diff else 0] for n in range(a, b + 1)]
        return {"owned": owned, "nested": nested, "lines": rows}

    def code_md(self, c: dict, file: str, start: int, end: int) -> list[str]:
        rows: list = [("l", r[0], r) for r in c["lines"]] + [("n", n[0], n) for n in c["nested"]]
        rows.sort(key=lambda x: (x[1], x[0]))
        texts = [r[2][1] for r in rows if r[0] == "l"]
        f = _fence(texts)
        out = [f]
        for kind, _, r in rows:
            if kind == "l":
                out.append(f"{'+' if r[2] else ' '}{r[0]:>5} | {r[1]}")
            else:
                name = _short(r[2])
                tgt = self.home_anchor.get(r[2])
                out.append(f"      ... {name} (lines {r[0]}-{r[1]}" + (f", shown in {self.cell_label(tgt)}" if tgt and tgt in self.item_cell else "") + ")")
        out.append(f)
        return out

    def cell_label(self, anchor: str) -> str:
        c = self.item_cell.get(anchor)
        return f"[{c}](#{anchor})" if c else f"[{anchor}](#{anchor})"

    # -- planning: which items each cell shows, in order ------------------------------------------------------------------------
    def walk(self, cell) -> list[tuple]:
        doc: CellDoc = self.docs[cell.id]
        items = {i.id: i for i in doc.items}
        order = [b for b, _ in cell.blocks]
        order += sorted(b for b, rec in self.inp.slices.items() if cell.id in rec.get("cells_view", {}) and b not in order)
        out, seen, used = [], set(), set()
        for bid in order:
            if bid in seen or bid not in self.inp.blocks:
                continue
            seen.add(bid)
            if bid in self.inp.slices:
                for e in self.inp.slices[bid].get("cells_view", {}).get(cell.id, []):
                    if e["kind"] == "link":
                        out.append(("link", bid, e))
                    elif e["slice"] in items:
                        out.append(("item", items[e["slice"]]))
                        used.add(e["slice"])
            elif bid in items:
                out.append(("item", items[bid]))
                used.add(bid)
        out += [("item", i) for i in doc.items if i.id not in used]
        return out

    def plan(self) -> dict[str, list[tuple]]:
        plans: dict[str, list[tuple]] = {}
        for cell in self.inp.cells:
            pre = self.cell_prefix.get(cell.id, _safe(cell.id))
            ents = []
            for e in self.walk(cell):
                if e[0] == "item" and e[1].kind != "reference":
                    it = e[1]
                    a = self.claim(anchor_of(it.id), "item")
                    self.item_cell[a] = pre
                    self.item_anchor.setdefault(it.id, a)
                    self.home_anchor.setdefault(it.block, a)
                    ents.append(("item", it, a))
                elif e[0] == "item":
                    ents.append(("ref", e[1]))
                else:
                    ents.append(e)
            plans[cell.id] = ents
        return plans

    def plan_extras(self, plans) -> tuple[dict[str, dict], list[str]]:
        """Supporting blocks and changed blocks no cell holds: they get their anchors now, so the code of a block that nests them can link to them."""
        homed = {i[1].block for ents in plans.values() for i in ents if i[0] == "item"}
        sup: dict[str, dict] = {}
        for s in self.ri.supporting:
            if s["block"] not in homed and s["block"] in self.inp.blocks:
                sup.setdefault(s["block"], s)
        unplaced = sorted(b for b in self.ri.changed if b not in homed and b not in sup and b in self.inp.blocks)
        for where, ids in (("supporting", sorted(sup)), ("unplaced", unplaced)):
            for bid in ids:
                a = self.claim(anchor_of(bid), "item")
                self.item_cell[a] = where
                self.item_anchor.setdefault(bid, a)
                self.home_anchor.setdefault(bid, a)
        return sup, unplaced

    def _row_has_content(self, r: dict, plans) -> bool:
        for cell in (c for c in self.inp.cells if c.row == r["id"]):
            if plans.get(cell.id) or self.cell_rec.get(cell.id, {}).get("requirements") or self.issues_of_cell.get(cell.id):
                return True
        return False

    # -- document ----------------------------------------------------------------------------------------------------------------
    def render(self) -> Rendered:
        ri = self.ri
        plans = self.plan()
        self.extras = self.plan_extras(plans)
        side: dict = {"version": SIDECAR_VERSION, "meta": ri.meta}
        self.header(side)
        self.hld(side)
        side["rows"] = []
        unchanged_rows: list[dict] = []
        for r in self.rows:
            if self._row_has_content(r, plans):
                side["rows"].append(self.row(r, plans))
            else:
                unchanged_rows.append(r)
        if unchanged_rows:
            self.unchanged_rows_section(unchanged_rows, side)
        self.interfaces_section(side)
        self.supporting_section(plans, side)
        self.issues_section(side)
        side["anchors"] = dict(sorted(self.anchors.items()))
        side["links"] = sorted(self.link_pairs, key=lambda x: (x["from"], x["to"], x["kind"]))
        side["owned"] = self.owned
        md = "\n".join(self.out).rstrip("\n") + "\n"
        return Rendered(md, side, self.owned)

    def unchanged_rows_section(self, rows: list[dict], side: dict) -> None:
        self.anchors["unchanged-flows"] = "section"
        self.w('<a id="unchanged-flows"></a>', "## Unchanged flows", "", "Flows with no changed or context code in this change:", "")
        for r in rows:
            rq = self.row_req.get(r["id"], {})
            rid = rq.get("id") or _safe(r["id"])
            name = rq.get("name") or r.get("name") or r["id"]
            self.anchors[rid] = "row"
            overview = r.get("overview") or ""
            self.w(f'- <a id="{rid}"></a>**{rid}** **{name}**' + (f": {overview}" if overview else ""))
            side["rows"].append({"id": rid, "anchor": rid, "hld_id": r["id"], "name": name, "overview": overview,
                                 "requirement": {"id": rid, "text": rq.get("text", "")},
                                 "triggers": list(self.inp.rows_info.get(r["id"], {}).get("triggers", [])), "cells": [], "unchanged": True})
        self.w("")

    def header(self, side: dict) -> None:
        m = self.ri.meta
        title = m.get("title") or "Design doc"
        self.w(f"# {title}", "")
        n_cells = len(self.inp.cells)
        n_reqs = sum(len(c["requirements"]) for c in self.reqs.get("cells", []))
        facts = [f"{m['commits_total']} commits" if m.get("commits_total") is not None else None,
                 f"{m['files_changed']} files" if m.get("files_changed") is not None else None,
                 f"{len(self.ri.changed)} changed blocks"]
        self.w("## Summary", "",
               f"This change ({', '.join(f for f in facts if f)}) is described as {len(self.rows)} flows (rows) across {len(self.inp.hld.get('columns', []))} components "
               f"(columns): {n_cells} cells and {n_reqs} requirements.", "")
        if m.get("base") or m.get("head"):
            self.w(f"Compared: `{m.get('base', '?')}` .. `{m.get('head', '?')}`" + (f" in `{m['repo']}`" if m.get("repo") else "") + ".", "")
        if m.get("commits"):
            self.w("Commits:", "")
            self.w(*[f"- `{c['sha'][:7]}` {c['subject']}" for c in m["commits"]])
            if m.get("commits_total", 0) > len(m["commits"]):
                self.w(f"- ... and {m['commits_total'] - len(m['commits'])} more")
            self.w("")
        self.w("Reading the code blocks: `+` marks a line added or changed in this change; `~` marks a greyed context line that is shown for understanding only; "
               "`...` stands for a block nested inside (shown in its own place). Every changed line appears exactly once as owned code.", "")
        side["summary"] = {"rows": len(self.rows), "columns": len(self.inp.hld.get("columns", [])), "cells": n_cells, "requirements": n_reqs,
                           "changed_blocks": len(self.ri.changed)}

    def hld(self, side: dict) -> None:
        self.w("## High-level design", "", "### Rows (flows), in order", "")
        side["hld"] = {"rows": [], "columns": []}
        for r in self.rows:
            rq = self.row_req.get(r["id"], {})
            rid = rq.get("id") or _safe(r["id"])
            name = rq.get("name") or r.get("name") or r["id"]
            self.claim(rid, "row")
            self.w(f"- [{rid}](#{rid}) **{name}**" + (f" ({r['type']})" if r.get("type") else "") + (f": {r['overview']}" if r.get("overview") else ""))
            cols = ", ".join(f"{self.col_req.get(c['id'], {}).get('id', c['id'])}" for c in sorted(r.get("columns", []), key=lambda c: (c.get("position", 0), c["id"])))
            if cols:
                self.w(f"  - columns: {cols}")
            side["hld"]["rows"].append({"id": rid, "hld_id": r["id"], "name": name, "type": r.get("type", ""), "overview": r.get("overview", ""),
                                        "columns": [self.col_req.get(c["id"], {}).get("id", c["id"]) for c in sorted(r.get("columns", []), key=lambda c: (c.get("position", 0), c["id"]))]})
        self.w("", "### Columns (components), with their responsibilities", "")
        for c in self.inp.hld.get("columns", []):
            cq = self.col_req.get(c["id"], {})
            cid = cq.get("id") or _safe(c["id"])
            name = cq.get("name") or c.get("name") or c["id"]
            self.anchors.setdefault(cid, "column")
            self.w(f'- <a id="{cid}"></a>**{cid}** **{name}**' + (f" ({c['kind']})" if c.get("kind") else "") + (f": {c['responsibility']}" if c.get("responsibility") else ""))
            for s in cq.get("statements", []):
                self.w(f"  - {s}")
            side["hld"]["columns"].append({"id": cid, "hld_id": c["id"], "name": name, "kind": c.get("kind", ""), "responsibility": c.get("responsibility", ""),
                                           "statements": list(cq.get("statements", []))})
        self.w("")

    def row(self, r: dict, plans) -> dict:
        rq = self.row_req.get(r["id"], {})
        rid = rq.get("id") or _safe(r["id"])
        name = rq.get("name") or r.get("name") or r["id"]
        self.anchors[rid] = "row"
        self.w(f'<a id="{rid}"></a>', f"## {rid} {name}", "")
        info = self.inp.rows_info.get(r["id"], {})
        if r.get("overview"):
            self.w(r["overview"], "")
        self.w(f"**{rid}** {rq.get('text', '')}".rstrip(), "")
        for t in info.get("triggers", []):
            self.w(f"- trigger: {t}")
        if info.get("triggers"):
            self.w("")
        rec = {"id": rid, "anchor": rid, "hld_id": r["id"], "name": name, "overview": r.get("overview", ""), "requirement": {"id": rid, "text": rq.get("text", "")},
               "triggers": list(info.get("triggers", [])), "cells": []}
        for cell in (c for c in self.inp.cells if c.row == r["id"]):
            rec["cells"].append(self.cell(cell, plans[cell.id], rid))
        return rec

    def cell(self, cell, entries: list[tuple], rid: str) -> dict:
        pre = self.cell_prefix.get(cell.id, _safe(cell.id))
        self.anchors[pre] = "cell"
        cr = self.cell_rec.get(cell.id, {"requirements": []})
        col = self.col_req.get(cell.column, {})
        cid = col.get("id") or _safe(cell.column)
        self.w(f'<a id="{pre}"></a>', f"### {pre} {cell.column_name}", "")
        if col.get("statements"):
            self.w(f"*Responsibility ([{cid}](#{cid})):* {' '.join(col['statements'])}", "")
        rec = {"id": pre, "anchor": pre, "cell": cell.id, "column": cid, "name": cell.column_name, "requirements": [], "items": [], "references": [], "links": [],
               "uses": [], "used_by": [], "issues": []}
        self.link(pre, rid, "in_row")
        self.link(rid, pre, "has_cell")
        if cr["requirements"]:
            self.w("**Requirements**", "")
        for rq in cr["requirements"]:
            rec["requirements"].append(self.requirement(rq, pre))
        if cr["requirements"]:
            self.w("")
        for i in self.issues_of_cell.get(cell.id, []):
            iid = "issue-" + _safe(i["id"])
            self.w(f"- open issue [{i['id']}](#{iid}) (severity {i.get('severity', 0):.1f}): {i.get('summary', '')}")
            rec["issues"].append(i["id"])
            self.link(pre, iid, "has_issue")
            self.link(iid, pre, "issue_in")
        if rec["issues"]:
            self.w("")
        for e in entries:
            if e[0] == "item":
                rec["items"].append(self.item(e[1], e[2], pre, self.where(cell.id)))
            elif e[0] == "link":
                rec["links"].append(self.collapsed(e[1], e[2], pre))
            elif e[0] == "ref":
                rec["references"].append(self.reference(e[1], pre))
        self.uses(cell.id, pre, rec)
        if not (cr["requirements"] or entries):
            self.w("*Nothing to show in this cell.*", "")
        return rec

    def where(self, cell_id: str) -> str:
        return self.cell_prefix.get(cell_id, _safe(cell_id))

    # -- requirements ------------------------------------------------------------------------------------------------------------
    def requirement(self, rq: dict, pre: str) -> dict:
        rid = rq["id"]
        self.anchors[rid] = "requirement"
        tests = self.ri.links.get("tests", {}).get(rid, [])
        cites = []
        parts = []
        for c in rq["cites"]:
            a = self.item_anchor.get(c["id"])
            label = f"{_short(c['block'])} L{c['lines']}"
            if a:
                parts.append(f"[{label}](#{a})")
                self.link(rid, a, "cites")
                self.link(a, rid, "cited_by")
            else:
                parts.append(f"`{label}`")
            cites.append({"item": c["id"], "anchor": a, "block": c["block"], "lines": c["lines"]})
        flags = (" *(stub)*" if rq.get("status") == "stub" else "") + (" *(possibly stale)*" if rq.get("status") == "possibly_stale" else "")
        self.w(f'- <a id="{rid}"></a>**{rid}** {rq["text"]}{flags}')
        if parts:
            self.w(f"  - cites: {', '.join(parts)}")
        tl = []
        for t in tests:
            a = self.home_anchor.get(t)
            tl.append(f"[{_short(t)}](#{a})" if a else f"`{t}`")
            if a:
                self.link(rid, a, "tested_by")
                self.link(a, rid, "tests")
        if tl:
            self.w(f"  - tests: {', '.join(tl)}")
        return {"id": rid, "anchor": rid, "template": rq.get("template"), "text": rq["text"], "status": rq.get("status", "ok"), "tier": rq.get("tier"), "cites": cites,
                "tests": list(tests), "parents": rq.get("parents", {})}

    # -- items -------------------------------------------------------------------------------------------------------------------
    def item(self, it: Item, anchor: str, pre: str, where: str, reason: str | None = None) -> dict:
        b = self.inp.blocks.get(it.block)
        c = self.code(it.block, it.file, it.start, it.end)
        status = "changed" if it.changed else "context"
        label = f"`{it.name or it.file.rsplit('/', 1)[-1]}`" + ("" if it.kind == "block" else " (slice)")
        self.w(f'<a id="{anchor}"></a>', f"#### {label} - `{it.file}:{it.start}-{it.end}` - {status}", "")
        citing = self.ri.links.get("item_to_requirements", {}).get(it.id, [])
        if citing:
            self.w("*Required by:* " + ", ".join(f"[{r}](#{r})" for r in citing), "")
        if reason:
            self.w(f"*Why here:* {reason}", "")
        self.w(*self.code_md(c, it.file, it.start, it.end), "")
        for n in it.notes:
            self.w(f"> {n}")
        if it.notes:
            self.w("")
        ctxs = []
        for x in it.context:
            xs = [[n, (self.text.lines(it.file)[n - 1] if n <= len(self.text.lines(it.file)) else "")] for n in range(x["start"], x["start"] + len(x["text"].splitlines()))]
            f = _fence([t for _, t in xs])
            self.w(f"*Context, not owned: {', '.join(x['names'])} (lines {x['start']}-{x['end']})*", "", f, *[f"~{n:>5} | {t}" for n, t in xs], f, "")
            ctxs.append({"start": x["start"], "end": x["end"], "names": list(x["names"]), "lines": xs})
        hist = (self.ri.links.get("history", {}).get(it.block) or {}).get("commits", [])
        if hist and it.changed:
            self.w("*History:* " + "; ".join(f"`{h['sha'][:7]}` {h['subject']}" for h in hist[:3]), "")
        self.owned.append({"anchor": anchor, "item": it.id, "block": it.block, "file": it.file, "segments": c["owned"], "where": where})
        return {"anchor": anchor, "id": it.id, "kind": it.kind, "block": it.block, "name": it.name, "file": it.file, "start": it.start, "end": it.end,
                "status": status, "signature": it.signature, "owned": c["owned"], "nested": c["nested"], "lines": c["lines"], "notes": list(it.notes),
                "context": ctxs, "required_by": list(citing), "history": [{"sha": h["sha"], "subject": h["subject"]} for h in hist],
                "block_status": b.status if b else None}

    def reference(self, it: Item, pre: str) -> dict:
        a = self.home_anchor.get(it.block)
        where = f" - shown in {self.cell_label(a)}" if a else ""
        self.w(f"- see `{it.name}` (`{it.file}:{it.start}-{it.end}`){where}" + ("" if not it.signature else f": `{it.signature}`"))
        for n in it.notes:
            self.w(f"  - {n}")
        if a:
            self.link(pre, a, "references")
            self.link(a, pre, "referenced_in")
        self.w("")
        return {"block": it.block, "name": it.name, "file": it.file, "start": it.start, "end": it.end, "signature": it.signature, "shown_in": a, "notes": list(it.notes)}

    def collapsed(self, bid: str, e: dict, pre: str) -> dict:
        a = self.item_anchor.get(e["slice"])
        self.w(f"- {'[' + e['text'] + '](#' + a + ')' if a else e['text']}", "")
        if a:
            self.link(pre, a, "links_to")
            self.link(a, pre, "linked_from")
        return {"block": bid, "slice": e["slice"], "text": e["text"], "revealed_in": e.get("revealed_in"), "anchor": a, "start": e.get("start"), "end": e.get("end")}

    def uses(self, cell_id: str, pre: str, rec: dict) -> None:
        mine = [u for u in self.ri.links.get("uses", []) if u["from_cell"] == cell_id and u["to_cell"] in self.cell_prefix]
        theirs = [u for u in self.ri.links.get("uses", []) if u["to_cell"] == cell_id and u["from_cell"] in self.cell_prefix]
        for key, lst, label in (("uses", mine, "uses"), ("used_by", theirs, "used by")):
            for u in lst:
                other = self.cell_prefix[u["to_cell"] if key == "uses" else u["from_cell"]]
                calls = ", ".join(f"`{_short(c['source'])}` -> `{_short(c['target'])}`" for c in u["calls"][:4]) + (" ..." if len(u["calls"]) > 4 else "")
                self.w(f"- {label} §[{other}](#{other}): {calls}")
                rec[key].append({"cell": other, "calls": u["calls"]})
                self.link(pre, other, key)
                self.link(other, pre, "used_by" if key == "uses" else "uses")
        if mine or theirs:
            self.w("")

    # -- interfaces ----------------------------------------------------------------------------------------------------------------
    def interfaces_section(self, side: dict) -> None:
        self.anchors["interfaces"] = "section"
        self.w('<a id="interfaces"></a>', "## Interfaces", "")
        side["interfaces"] = []
        if not self.ri.interfaces:
            self.w("None: no call crosses from one column to another.", "")
        names = {c["id"]: self.col_req.get(c["id"], {}) for c in self.inp.hld.get("columns", [])}
        for p in self.ri.interfaces:
            a = f"I-{p['from_column']}-{p['to_column']}"
            self.anchors[a] = "interface"
            nf, nt = names.get(p["from"], {}).get("name", p["from"]), names.get(p["to"], {}).get("name", p["to"])
            self.w(f'<a id="{a}"></a>', f"### {p['from_column']} -> {p['to_column']}: {nf} -> {nt}", "", "| caller | callee | signature | kind | lines |", "|---|---|---|---|---|")
            ents = []
            for x in p["interfaces"]:
                ca, ce = self.home_anchor.get(x["caller"]), self.home_anchor.get(x["callee"])
                caller = f"[{_short(x['caller'])}](#{ca})" if ca else f"`{_short(x['caller'])}`"
                callee = f"[{_short(x['callee'])}](#{ce})" if ce else f"`{_short(x['callee'])}`"
                sig = f"`{x['callee_signature']}`".replace("|", "\\|") if x.get("callee_signature") else ""
                self.w(f"| {caller} | {callee} | {sig} | {', '.join(x['kinds'])} | {', '.join(map(str, x['lines']))} |")
                if ca:
                    self.link(a, ca, "caller")
                    self.link(ca, a, "in_interface")
                if ce:
                    self.link(a, ce, "callee")
                    self.link(ce, a, "in_interface")
                ents.append({**x, "caller_anchor": ca, "callee_anchor": ce})
            self.w("")
            side["interfaces"].append({"anchor": a, "from_column": p["from_column"], "to_column": p["to_column"], "count": p["count"], "interfaces": ents})

    # -- supporting code ----------------------------------------------------------------------------------------------------------
    def supporting_section(self, plans, side: dict) -> None:
        self.anchors["supporting"] = "section"
        self.w('<a id="supporting"></a>', "## Supporting code", "")
        sup, unplaced = self.extras
        groups = []
        sides = {"supporting": [], "unplaced": [], "other": []}
        if sup:
            self.w("### Supporting blocks", "", "Blocks classified as supporting: they belong to no single flow and component.", "")
            for bid in sorted(sup):
                sides["supporting"].append(self.extra(bid, "supporting", sup[bid].get("reason") or sup[bid].get("by")))
            groups.append("supporting")
        if unplaced:
            self.w("### Changed blocks not placed in any cell", "", "These changed blocks are in no cell of the HLD; the correction loop lists them as issues.", "")
            for bid in unplaced:
                sides["unplaced"].append(self.extra(bid, "unplaced", "changed, but placed in no cell"))
            groups.append("unplaced")
        sides["other"] = self.other_lines()
        if sides["other"]:
            groups.append("other")
        if not groups:
            self.w("None.", "")
        side["supporting"] = sides

    def extra(self, bid: str, where: str, reason: str | None) -> dict:
        b = self.inp.blocks[bid]
        it = Item(bid, "block", bid, b.file, b.start, b.end, b.name, b.status == "changed", False, b.signature, [], [], "")
        return self.item(it, self.item_anchor[bid], where, where, reason)

    def other_lines(self) -> list[dict]:
        """Changed lines no block owns (so far): plain ranges."""
        counted: dict[str, set[int]] = {}
        for o in self.owned:
            s = counted.setdefault(o["file"], set())
            for a, b in o["segments"]:
                s.update(range(a, b + 1))
        out = []
        files = sorted(f for f, ls in self.ri.diff.items() if ls - counted.get(f, set()))
        if files:
            self.w("### Changed lines in no block", "", "Lines changed in files (or places) the index has no block for: shown as plain line ranges.", "")
        for f in files:
            lines = self.text.lines(f)
            todo = sorted(self.ri.diff[f] - counted.get(f, set()))
            if not lines:
                out.append({"file": f, "ranges": [], "unrenderable": True, "lines": len(todo)})
                self.w(f"- `{f}`: {len(todo)} changed lines, but the file has no text at head (binary, or removed)", "")
                continue
            runs: list[list[int]] = []
            for n in todo:
                if runs and n == runs[-1][1] + 1:
                    runs[-1][1] = n
                else:
                    runs.append([n, n])
            for a, b in runs:
                iid = f"{f}#{a}-{b}"
                anc = self.claim(anchor_of(iid), "item")
                self.item_cell[anc] = "other"
                rows = [[n, lines[n - 1] if n <= len(lines) else "", 1] for n in range(a, b + 1)]
                self.w(f'<a id="{anc}"></a>', f"#### `{f}:{a}-{b}` - changed", "")
                fc = _fence([r[1] for r in rows])
                self.w(fc, *[f"+{r[0]:>5} | {r[1]}" for r in rows], fc, "")
                self.owned.append({"anchor": anc, "item": iid, "block": None, "file": f, "segments": [[a, b]], "where": "other"})
                out.append({"anchor": anc, "file": f, "start": a, "end": b, "lines": rows})
        return out

    # -- open issues ---------------------------------------------------------------------------------------------------------------
    def issues_section(self, side: dict) -> None:
        oi = self.ri.open_issues
        self.anchors["open-issues"] = "section"
        self.w('<a id="open-issues"></a>', "## Open issues", "")
        if oi.get("status"):
            self.w(oi["status"], "")
        issues = oi.get("issues", [])
        side["open_issues"] = {"status": oi.get("status", ""), "threshold": oi.get("threshold"), "total_severity": oi.get("total_severity", 0.0), "issues": []}
        if not issues:
            self.w("None.", "")
        for i in issues:
            iid = "issue-" + _safe(i["id"])
            self.anchors[iid] = "issue"
            cells = [c for c in i.get("cells", i.get("subjects", [])) if c in self.cell_prefix]
            blocks = [b for b in i.get("blocks", [])]
            refs = [f"[{self.cell_prefix[c]}](#{self.cell_prefix[c]})" for c in cells]
            for c in cells:
                self.link(iid, self.cell_prefix[c], "issue_in")
                self.link(self.cell_prefix[c], iid, "has_issue")
            bl = []
            for b in blocks[:6]:
                a = self.home_anchor.get(b)
                bl.append(f"[{_short(b)}](#{a})" if a else f"`{_short(b)}`")
            self.w(f'- <a id="{iid}"></a>**{i["id"]}** (severity {i.get("severity", 0):.1f}; {", ".join(i.get("types", []))}) {i.get("summary", "")}'
                   + (f" - cells: {', '.join(refs)}" if refs else "") + (f" - blocks: {', '.join(bl)}" + (" ..." if len(blocks) > 6 else "") if bl else ""))
            side["open_issues"]["issues"].append({"id": i["id"], "anchor": iid, "severity": i.get("severity"), "types": i.get("types", []), "summary": i.get("summary", ""),
                                                  "cells": [self.cell_prefix[c] for c in cells], "blocks": blocks, "above_threshold": i.get("above_threshold")})
        if issues:
            self.w("")
        if self.ri.accepted:
            self.w("### Accepted (not open)", "")
            for a in self.ri.accepted:
                self.w(f"- **{a['id']}** {a.get('summary', '')} - accepted: {a.get('reason', '')}")
            self.w("")
        side["accepted_issues"] = list(self.ri.accepted)


def _docs(ri: RenderInput) -> dict[str, CellDoc]:
    from requirements import build_cell_docs
    return build_cell_docs(ri.inp, ri.req_cfg)


def render(ri: RenderInput) -> Rendered:
    return Renderer(ri).render()
