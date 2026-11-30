"""The links, written by code (no model): requirement <-> block/slice, cell -> cell "uses §…", interfaces between columns, tests, history, hashes.

  requirement -> items       ``cites`` of every requirement, each with the content hash of the cited item
  item -> requirements       the reverse index (a block id also lists the requirements citing one of its slices)
  uses                       a block in one cell has a known edge to a block homed in another cell: "uses §R2.C1"
  interfaces                 every known cross-column edge, with the callee's declaration signature, grouped per column pair (hubs left out unless asked)
  tests                      a test block whose call graph (BFS, ``test_depth``) reaches a cell's blocks is linked to the requirements citing them;
                             the requirements nothing tests are reported
  history                    cited block -> the diff hunks overlapping it and the commits that touched it
  staleness                  ``mark_stale``: a requirement citing an item whose hash changed (or that is gone) is "possibly_stale"
"""
from __future__ import annotations

from collections import deque

from .config import RequirementsConfig
from .model import CALL_KINDS, CellDoc, RequirementsInput, content_hash


def item_hashes(docs: dict[str, CellDoc]) -> dict[str, str]:
    """Item id -> hash of its code. An item that only appears as a reference gets the hash of its signature, unless another cell owns its code."""
    out = {i.id: content_hash(i.signature or "") for d in docs.values() for i in d.items if i.kind == "reference"}
    out.update({i.id: content_hash(i.code) for d in docs.values() for i in d.items if i.kind != "reference"})
    return out


# ---- requirement <-> items -------------------------------------------------------------------------------------------------------------
def reverse_index(reqs: list[dict]) -> dict[str, list[str]]:
    """Item id (slice id or block id) and block id -> the requirement ids citing it, sorted."""
    out: dict[str, set[str]] = {}
    for r in reqs:
        for c in r["cites"]:
            out.setdefault(c["id"], set()).add(r["id"])
            out.setdefault(c["block"], set()).add(r["id"])
    return {k: sorted(v) for k, v in sorted(out.items())}


def forward_index(reqs: list[dict]) -> dict[str, list[dict]]:
    return {r["id"]: [{"id": c["id"], "block": c["block"], "lines": c["lines"], "hash": c["hash"]} for c in r["cites"]] for r in reqs}


# ---- cell -> cell ----------------------------------------------------------------------------------------------------------------------
def home_cells(inp: RequirementsInput) -> dict[str, str]:
    return {b: c.id for c in inp.cells for b, home in c.blocks if home}


def uses_links(inp: RequirementsInput, docs: dict[str, CellDoc], reqs: list[dict], cell_req_ids: dict[str, str], cfg: RequirementsConfig) -> list[dict]:
    home = home_cells(inp)
    by_cell: dict[str, list[dict]] = {}
    for r in reqs:
        by_cell.setdefault(r["cell"], []).append(r)
    mine: dict[tuple[str, str], list] = {}                       # (cell, block) -> its items there
    for cid, d in docs.items():
        for i in d.items:
            if i.kind != "reference":
                mine.setdefault((cid, i.block), []).append(i)
    found: dict[tuple[str, str], dict] = {}
    for e in sorted(inp.edges, key=lambda e: (e.source, e.target, e.kind, e.line or 0)):
        if e.kind not in CALL_KINDS or (e.hub and not cfg.interfaces_include_hubs):
            continue
        to_cell = home.get(e.target)
        if to_cell is None:
            continue
        for (cid, bid), items in mine.items():
            if bid != e.source or cid == to_cell:
                continue
            if e.line is not None and not any(i.start <= e.line <= i.end for i in items):
                continue
            rec = found.setdefault((cid, to_cell), {"from_cell": cid, "to_cell": to_cell, "calls": []})
            call = {"source": e.source, "target": e.target, "kind": e.kind, "line": e.line}
            if call not in rec["calls"]:
                rec["calls"].append(call)
    out = []
    for (a, b), rec in sorted(found.items()):
        src_blocks = {c["source"] for c in rec["calls"]}
        dst_blocks = {c["target"] for c in rec["calls"]}
        frm = sorted(r["id"] for r in by_cell.get(a, []) if any(c["block"] in src_blocks for c in r["cites"]))
        to = sorted(r["id"] for r in by_cell.get(b, []) if any(c["block"] in dst_blocks for c in r["cites"]))
        out.append({**rec, "text": f"uses §{cell_req_ids[b]}", "from_requirements": frm, "to_requirements": to, "to_ref": f"§{cell_req_ids[b]}"})
    return out


# ---- interfaces ------------------------------------------------------------------------------------------------------------------------
def interfaces(inp: RequirementsInput, column_ids: dict[str, str], cfg: RequirementsConfig) -> list[dict]:
    """Per column pair, every known cross-column edge between blocks of the doc with the callee's declaration signature."""
    groups: dict[tuple[str, str], dict[tuple[str, str], dict]] = {}
    for e in inp.edges:
        if e.source not in inp.blocks or (e.hub and not cfg.interfaces_include_hubs):
            continue
        a, b = inp.block_column.get(e.source), inp.block_column.get(e.target)
        if not a or not b or a == b or a not in column_ids or b not in column_ids:
            continue
        sig = inp.signatures.get(e.target) or (inp.blocks[e.target].signature if e.target in inp.blocks else None)
        g = groups.setdefault((a, b), {})
        rec = g.setdefault((e.source, e.target), {"caller": e.source, "callee": e.target, "callee_signature": sig, "kinds": [], "lines": []})
        if e.kind not in rec["kinds"]:
            rec["kinds"].append(e.kind)
        if e.line is not None and e.line not in rec["lines"]:
            rec["lines"].append(e.line)
    out = []
    for (a, b), g in sorted(groups.items(), key=lambda kv: (column_ids[kv[0][0]], column_ids[kv[0][1]])):
        entries = [{**r, "kinds": sorted(r["kinds"]), "lines": sorted(r["lines"])} for _, r in sorted(g.items())]
        out.append({"from_column": column_ids[a], "to_column": column_ids[b], "from": a, "to": b, "count": len(entries), "interfaces": entries})
    return out


# ---- tests -----------------------------------------------------------------------------------------------------------------------------
def reached_by_tests(inp: RequirementsInput, cfg: RequirementsConfig) -> dict[str, set[str]]:
    """Test entry block -> the blocks its call graph reaches within ``test_depth`` (it does not walk on from a hub)."""
    adj: dict[str, list[tuple[str, bool]]] = {}
    for e in inp.edges:
        if e.kind in CALL_KINDS:
            adj.setdefault(e.source, []).append((e.target, e.hub))
    out: dict[str, set[str]] = {}
    for t in sorted(inp.tests):
        seen, queue = {t}, deque([(t, 0)])
        while queue:
            b, d = queue.popleft()
            if d >= cfg.test_depth:
                continue
            for nxt, hub in sorted(adj.get(b, ())):
                if nxt not in seen:
                    seen.add(nxt)
                    if not hub:
                        queue.append((nxt, d + 1))
        out[t] = seen - {t}
    return out


def tests_of(inp: RequirementsInput, reqs: list[dict], cfg: RequirementsConfig) -> tuple[dict[str, list[str]], list[str]]:
    """Requirement id -> the test blocks reaching one of its cited blocks, and the requirements with none."""
    reach = reached_by_tests(inp, cfg)
    links: dict[str, list[str]] = {}
    for r in reqs:
        blocks = {c["block"] for c in r["cites"]}
        links[r["id"]] = sorted(t for t, seen in reach.items() if blocks & seen or t in blocks)
    return links, sorted(rid for rid, ts in links.items() if not ts)


# ---- history ---------------------------------------------------------------------------------------------------------------------------
def history(inp: RequirementsInput, reqs: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for bid in sorted({c["block"] for r in reqs for c in r["cites"]}):
        b = inp.blocks.get(bid)
        if b is None:
            continue
        hunks = [h for h in inp.hunks.get(b.file, ()) if h["new_start"] <= b.end and h["new_start"] + max(h["new_lines"], 1) - 1 >= b.start]
        out[bid] = {"file": b.file, "hunks": hunks, "commits": list(inp.commits.get(bid, ()))}
    return out


# ---- staleness -------------------------------------------------------------------------------------------------------------------------
def mark_stale(reqs: list[dict], current: dict[str, str]) -> list[str]:
    """Mark every requirement that cites an item whose current hash differs from the stored one, or that no longer exists, "possibly_stale".
    Returns their ids. ``current``: item id -> hash now."""
    marked = []
    for r in reqs:
        changed = [c["id"] for c in r["cites"] if current.get(c["id"]) != c["hash"]]
        if changed:
            r["status"] = "possibly_stale"
            r["stale_because"] = changed
            marked.append(r["id"])
    return marked
