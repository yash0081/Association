"""The code checks of the correction loop. Each returns ``issues.Problem`` objects (type, subjects, evidence blocks, impact, confidence, key, group), so the
generic merge / rank / accepted filter of phase 15 applies unchanged. Pure code, deterministic.

  coverage        a changed block / slice not owned exactly once
                    coverage_unowned  no cell is the home of the block (impact 4); in the group of its not_in_hld problem when that is the cause
                    coverage_multi    several cells are its home (3)
                    coverage_slice    the reveals of a sliced block do not tile its lines once, a reveal's cell is not in the HLD, or a slice is expanded in
                                      two cells (3)
  not_in_hld      a block whose natural cell (phase 22) is not in the HLD. Group = the missing cell, so the blocks missing one cell are one issue.
                    Confidence 1 while the block has no home, lower once it is placed elsewhere (the HLD still lacks the cell).
  order           something used before it is introduced, in doc order: a block uses (a known call edge) a block whose home cell comes later (one problem
                    per pair of cells), or uses a block that comes later inside the same cell (2)
  row_coherence   a block in a row's cells with no known edge path (<= ``coherence_depth``, not through a hub) to any other block of the row (1, group = row)
  slice           a block that phase 24 had to annotate because its slices failed the lossless / dependency / context checks (1)
  link            a phase 25 check still failing for a cell: a requirement that cites nothing in the cell, a changed block no statement cites, a wrong
                    template, an invented name, a stub (the writer never passed), a cell with changed code and no requirement (1 per message, capped)
  critic          the critic's findings, by severity (low 1, medium 2, high 4; confidence 0.7)
"""
from __future__ import annotations

from collections import Counter, deque

from issues import Problem
from requirements.ears import check_cell
from requirements.model import CALL_KINDS

from .config import DocFixConfig
from .model import Derived, DocModel

CHECKS = ("coverage", "not_in_hld", "order", "row_coherence", "slice", "link", "critic")
PER_CELL = ("link", "critic")                       # checks whose problems are kept per cell, so one cell can be rechecked alone


def _ranges(lines: list[int]) -> str:
    out, start, prev = [], None, None
    for n in sorted(lines) + [None]:
        if start is None:
            start = prev = n
        elif n is not None and n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = n
    return ", ".join(out)


def _missing(model: DocModel, block: str, ids: set[str]) -> list[str]:
    return [c for c in (model.nat.get(block) or {}).get("missing", ()) if c not in ids]


# ---- coverage ----------------------------------------------------------------------------------------------------------------------
def coverage(model: DocModel, d: Derived, cfg: DocFixConfig) -> list[Problem]:
    out: list[Problem] = []
    ids = {c.id for c in d.doc.cells}
    imp, conf = cfg.impact, cfg.confidence["coverage"]
    for b in model.changed_blocks():
        homes = [c for c in model.homes(b) if c in ids]
        if not homes:
            miss = _missing(model, b, ids)
            out.append(Problem("coverage_unowned", tuple(miss), (b,), imp["coverage_unowned"], conf, f"coverage_unowned:{b}",
                               f"not_in_hld:{miss[0]}" if miss else None, f"changed block {b} is the home of no cell"))
        elif len(homes) > 1:
            out.append(Problem("coverage_multi", tuple(homes), (b,), imp["coverage_multi"], conf, f"coverage_multi:{b}", None,
                               f"changed block {b} is the home of {len(homes)} cells: {', '.join(homes)}"))
        o = d.slices.blocks.get(b)
        if o is not None and o.decision == "sliced":
            count = Counter(ln for r in o.reveals for ln in range(r.start, r.end + 1))
            bad = [ln for ln in range(o.start, o.end + 1) if count[ln] != 1] + [ln for ln in count if not o.start <= ln <= o.end]
            gone = sorted({r.cell for r in o.reveals if r.cell not in ids})
            twice = sorted(s for s, n in Counter(e["slice"] for es in o.views.values() for e in es if e["kind"] == "expanded").items() if n > 1)
            if bad or gone or twice:
                why = ([f"lines {_ranges(bad)} are not owned exactly once"] if bad else []) + ([f"revealed in cells outside the HLD: {', '.join(gone)}"] if gone else []) \
                    + ([f"slices expanded in two cells: {', '.join(twice)}"] if twice else [])
                out.append(Problem("coverage_slice", tuple(sorted({r.cell for r in o.reveals})), (b,), imp["coverage_slice"], conf, f"coverage_slice:{b}", None,
                                   f"sliced block {b}: " + "; ".join(why), {"bad_lines": _ranges(bad), "outside": gone, "twice": twice}))
    return out


# ---- not in the HLD ---------------------------------------------------------------------------------------------------------------
def not_in_hld(model: DocModel, d: Derived, cfg: DocFixConfig) -> list[Problem]:
    out: list[Problem] = []
    ids = {c.id for c in d.doc.cells}
    for b in sorted(model.nat):
        miss = _missing(model, b, ids)
        if not miss:
            continue
        unowned = not [c for c in model.homes(b) if c in ids]
        conf = cfg.confidence["not_in_hld" if unowned else "not_in_hld_placed"]
        out.append(Problem("not_in_hld", tuple(miss), (b,), cfg.impact["not_in_hld"], conf, f"not_in_hld:{b}", f"not_in_hld:{miss[0]}",
                           f"{b}: its cell {', '.join(miss)} is not in the HLD" + ("" if unowned else " (placed elsewhere)"), {"missing": miss}))
    return out


# ---- order ------------------------------------------------------------------------------------------------------------------------
def order_violations(model: DocModel, d: Derived, cfg: DocFixConfig) -> list[Problem]:
    ids = [c.id for c in d.doc.cells]
    pos = {c: i for i, c in enumerate(ids)}
    home = model.home_of()
    cross: dict[tuple[str, str], list[tuple[str, str]]] = {}
    inside: dict[str, list[tuple[str, str]]] = {}
    index: dict[str, dict[str, int]] = {}
    for c in ids:
        for i, (b, _) in enumerate(model.members.get(c, ())):
            index.setdefault(c, {}).setdefault(b, i)
    cells_of: dict[str, list[str]] = {}
    for c in ids:
        for b in index.get(c, ()):
            cells_of.setdefault(b, []).append(c)
    for e in sorted(model.static.edges, key=lambda e: (e.source, e.target)):
        if e.kind not in CALL_KINDS or e.hub or e.source == e.target:
            continue
        hs, ht = home.get(e.source), home.get(e.target)
        if hs is not None and ht is not None and hs != ht and pos[ht] > pos[hs]:
            cross.setdefault((hs, ht), []).append((e.source, e.target))
        for c in cells_of.get(e.source, ()):
            ix = index[c]
            if e.target in ix and ix[e.source] < ix[e.target]:
                inside.setdefault(c, []).append((e.source, e.target))
    out: list[Problem] = []
    conf = cfg.confidence["order"]
    for (hs, ht), uses in sorted(cross.items()):
        out.append(Problem("order", (hs, ht), tuple(sorted({b for u in uses for b in u})), cfg.impact["order"], conf, f"order:{hs}>{ht}", None,
                           f"{hs} uses {ht}, which comes later in the doc ({len(uses)} use{'s' if len(uses) > 1 else ''})", {"uses": [list(u) for u in uses[:10]]}))
    for c, uses in sorted(inside.items()):
        out.append(Problem("order", (c,), tuple(sorted({b for u in uses for b in u})), cfg.impact["order"], conf, f"order:{c}:inside", None,
                           f"inside {c} a block comes before something it uses ({len(uses)} use{'s' if len(uses) > 1 else ''})", {"uses": [list(u) for u in uses[:10]]}))
    return out


# ---- row coherence ----------------------------------------------------------------------------------------------------------------
def row_coherence(model: DocModel, d: Derived, cfg: DocFixConfig) -> list[Problem]:
    adj: dict[str, set[str]] = {}
    hubs = set()
    for e in model.static.edges:
        if e.source != e.target:
            adj.setdefault(e.source, set()).add(e.target)
            adj.setdefault(e.target, set()).add(e.source)
            if e.hub:
                hubs.add(e.target)
    by_row: dict[str, set[str]] = {}
    for c in d.doc.cells:
        by_row.setdefault(c.row, set()).update(b for b, h in model.members.get(c.id, ()) if h)
    out: list[Problem] = []
    for row, blocks in sorted(by_row.items()):
        if len(blocks) < cfg.min_row_blocks:
            continue
        for b in sorted(blocks):
            seen, queue, found = {b}, deque([(b, 0)]), False
            while queue and not found:
                x, depth = queue.popleft()
                if depth >= cfg.coherence_depth:
                    continue
                for y in sorted(adj.get(x, ())):
                    if y in seen:
                        continue
                    seen.add(y)
                    if y in blocks:
                        found = True
                        break
                    if y not in hubs:
                        queue.append((y, depth + 1))
            if not found:
                out.append(Problem("row_coherence", (row,), (b,), cfg.impact["row_coherence"], cfg.confidence["row_coherence"], f"row_coherence:{row}:{b}",
                                   f"row_coherence:{row}", f"{b} has no known edge path to the other {len(blocks) - 1} blocks of row {row}"))
    return out


# ---- slices -----------------------------------------------------------------------------------------------------------------------
def slice_fallbacks(model: DocModel, d: Derived, cfg: DocFixConfig) -> list[Problem]:
    return [Problem("slice_fallback", tuple(o.cells), (o.block,), cfg.impact["slice_fallback"], cfg.confidence["slice_fallback"], f"slice_fallback:{o.block}", None,
                    f"{o.block} fell back to annotation: {o.reason}", {"reason": o.reason})
            for o in d.slices.annotated() if o.reason_code == "unsliceable"]


# ---- links (the phase 25 checks) ----------------------------------------------------------------------------------------------------
def link_problems(model: DocModel, d: Derived, cfg: DocFixConfig, cells=None) -> list[Problem]:
    owner = {i.id: cid for cid, doc in d.docs.items() for i in doc.items if i.kind != "reference"}
    row_ids = {r["id"] for r in model.hld.get("rows", ())}
    col_ids = {c["id"] for c in model.hld.get("columns", ())}
    out: list[Problem] = []
    for cid in sorted(cells if cells is not None else d.docs):
        doc = d.docs.get(cid)
        if doc is None or not [i for i in doc.items if i.kind != "reference"]:
            continue
        o = model.stmts.get(cid)
        msgs: dict[str, list[str]] = {}
        if o is None or (o.source == "empty") or (not o.statements and o.source != "stub"):
            if doc.required:
                msgs["no_requirements"] = [f"the cell has changed code ({', '.join(i.id for i in doc.required)}) and no requirement"]
        elif o.source == "stub":
            msgs["stub"] = list(o.problems) or [o.stub_reason or "the writer never passed the checks"]
        else:
            for p in check_cell(o.statements, doc, owner, cfg.requirements):
                msgs.setdefault(p.kind, []).append(p.message)
        if doc.cell.row not in row_ids or doc.cell.row not in model.top.texts:
            msgs.setdefault("parent", []).append(f"the parent row requirement of {cid} does not exist")
        if doc.cell.column not in col_ids or doc.cell.column not in model.top.texts:
            msgs.setdefault("parent", []).append(f"the parent column responsibility of {cid} does not exist")
        blocks = {i.block for i in doc.required} | {i.block for s in (o.statements if o else ()) for c in s["cites"] for i in doc.items if i.id == c["id"]}
        for kind, ms in sorted(msgs.items()):
            out.append(Problem("link_check", (cid,), tuple(sorted(blocks)), cfg.impact["link_check"] * min(len(ms), cfg.link_cap), cfg.confidence["link_check"],
                               f"link:{cid}:{kind}", f"link:{cid}", f"cell {cid}: {kind}: {ms[0]}", {"kind": kind, "messages": ms[:8]}))
    return out


# ---- critic findings ---------------------------------------------------------------------------------------------------------------
def critic_problems(model: DocModel, d: Derived, cfg: DocFixConfig, cells=None) -> list[Problem]:
    out: list[Problem] = []
    for cid in sorted(model.critic):
        if cid not in d.docs or (cells is not None and cid not in cells):
            continue
        items = {i.id: i for i in d.docs[cid].items}
        for n, f in enumerate(model.critic[cid].get("findings", ())):
            item = items.get(f["evidence"]["id"])
            out.append(Problem("critic", (cid,), (item.block,) if item else (), cfg.impact["critic_" + f["severity"]], cfg.confidence["critic"], f"critic:{cid}:{n}",
                               f"critic:{cid}", f"cell {cid}: {f['problem'][:120]}", {"requirement": f.get("requirement_id"), "evidence": f["evidence"], "severity": f["severity"]}))
    return out


def run_check(name: str, model: DocModel, d: Derived, cfg: DocFixConfig, cells=None) -> list[Problem]:
    if name == "coverage":
        return coverage(model, d, cfg)
    if name == "not_in_hld":
        return not_in_hld(model, d, cfg)
    if name == "order":
        return order_violations(model, d, cfg)
    if name == "row_coherence":
        return row_coherence(model, d, cfg)
    if name == "slice":
        return slice_fallbacks(model, d, cfg)
    if name == "link":
        return link_problems(model, d, cfg, cells)
    if name == "critic":
        return critic_problems(model, d, cfg, cells)
    raise ValueError(name)
