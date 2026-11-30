"""The three checks of the rendered doc.

    check_anchors(markdown, sidecar)          every link resolves, every anchor is unique, every reference between two things goes both ways
    check_changed_lines(owned, diff)          every changed line of the PR is owned exactly once (and by what)
    check_deterministic(a, b)                 two renderings (or two runs) give the same bytes

Each returns a plain dict with ``ok`` and the numbers or the first examples of what failed.
"""
from __future__ import annotations

import re

_ANCHOR = re.compile(r'<a id="([^"]+)"></a>')
_LINK = re.compile(r"\]\(#([^)\s]+)\)")
_EXAMPLES = 8


def check_anchors(markdown: str, sidecar: dict) -> dict:
    in_code = False
    ids: list[str] = []
    links: list[str] = []
    for line in markdown.splitlines():
        if re.match(r"^\s*(`{3,}|~{3,})", line):
            in_code = not in_code
            continue
        if in_code:                                                  # code lines start with a marker and a line number, never with a fence
            continue
        ids += _ANCHOR.findall(line)
        links += _LINK.findall(line)
    seen: set[str] = set()
    duplicates = sorted({i for i in ids if i in seen or seen.add(i)})
    have = set(ids)
    dangling = sorted({x for x in links if x not in have})
    declared = set(sidecar.get("anchors", {}))
    # anchors the sidecar lists but the Markdown lacks, and the other way round (heading anchors the sidecar does not know are fine only for "interfaces" etc.)
    missing_in_md = sorted(declared - have)
    pairs = {(p["from"], p["to"]) for p in sidecar.get("links", [])}
    one_way = sorted({(a, b) for a, b in pairs if (b, a) not in pairs})
    broken_pair = sorted({(a, b) for a, b in pairs if a not in declared or b not in declared})
    ok = not (duplicates or dangling or missing_in_md or one_way or broken_pair)
    return {"ok": ok, "anchors": len(have), "links": len(links), "pairs": len(pairs), "duplicate_anchors": duplicates[:_EXAMPLES], "dangling_links": dangling[:_EXAMPLES],
            "anchors_missing_in_markdown": missing_in_md[:_EXAMPLES], "one_way_links": [list(x) for x in one_way[:_EXAMPLES]],
            "links_to_unknown_anchor": [list(x) for x in broken_pair[:_EXAMPLES]],
            "counts": {"duplicate_anchors": len(duplicates), "dangling_links": len(dangling), "anchors_missing_in_markdown": len(missing_in_md),
                       "one_way_links": len(one_way), "links_to_unknown_anchor": len(broken_pair)}}


def check_changed_lines(owned: list[dict], diff: dict[str, frozenset[int]]) -> dict:
    """``owned``: [{anchor, file, segments, where}]; ``diff``: file -> changed lines at head. A changed line must be owned by exactly one item."""
    by_line: dict[tuple[str, int], list[str]] = {}
    for o in owned:
        for a, b in o["segments"]:
            for n in range(a, b + 1):
                by_line.setdefault((o["file"], n), []).append(o["anchor"])
    total = once = 0
    missing: list[tuple[str, int]] = []
    multiple: list[tuple[str, int, list[str]]] = []
    where = {"cells": 0, "supporting": 0, "unplaced": 0, "other": 0}
    kind_of = {o["anchor"]: o["where"] for o in owned}
    for f in sorted(diff):
        for n in sorted(diff[f]):
            total += 1
            owners = by_line.get((f, n), [])
            if len(owners) == 1:
                once += 1
                w = kind_of[owners[0]]
                where["cells" if w not in where else w] += 1
            elif not owners:
                missing.append((f, n))
            else:
                multiple.append((f, n, owners))
    miss_files = sorted({f for f, _ in missing})
    return {"ok": not missing and not multiple, "changed_lines": total, "owned_once": once, "owned_by": where, "missing": len(missing), "owned_more_than_once": len(multiple),
            "missing_examples": [f"{f}:{n}" for f, n in missing[:_EXAMPLES]], "missing_files": miss_files[:_EXAMPLES],
            "multiple_examples": [{"line": f"{f}:{n}", "owners": o} for f, n, o in multiple[:_EXAMPLES]]}


def check_deterministic(a, b) -> dict:
    """Two renderings (``Rendered``) or two ``(markdown, json text)`` pairs: the same bytes?"""
    a_md, a_js = (a.markdown, None) if hasattr(a, "markdown") else a
    b_md, b_js = (b.markdown, None) if hasattr(b, "markdown") else b
    same_md = a_md == b_md
    same_js = a_js == b_js
    first = next((i for i, (x, y) in enumerate(zip(a_md.splitlines(), b_md.splitlines())) if x != y), None)
    return {"ok": same_md and same_js, "markdown_equal": same_md, "json_equal": same_js, "first_difference_line": None if first is None else first + 1}
