"""Annotating a block that is not sliced: the whole block stays in its home cell, with one generated note per section that does not run for every
flow of the block ("lines 21-30 run only for the refund flow -> §orders.OrderService"); every other cell the block is in gets a reference carrying
the notes of the sections that concern it. The notes are written by code from the sections' rows, columns and cells; no model is involved."""
from __future__ import annotations

from .build import doc_sorted
from .model import BlockIn, SlicesInput


def _names(inp: SlicesInput, rows: list[str]) -> str:
    by_row = {row: name for row, name in inp.cell_info.values()}
    names = [by_row.get(r, r) for r in rows]
    if len(names) > 3:
        names = names[:3] + ["..."]
    return " and ".join(names) if len(names) <= 2 else ", ".join(names)


def notes_of(b: BlockIn, inp: SlicesInput) -> list[dict]:
    """One note per run of adjacent sections with the same cells and column, leaving out the sections every cell of the block shares."""
    groups: list[dict] = []
    for s in sorted(b.sections, key=lambda s: (s["start"], s["end"])):
        key = (tuple(doc_sorted(s["cells"], inp.cell_order)), s.get("column") or b.column)
        if groups and groups[-1]["key"] == key and groups[-1]["end"] + 1 == s["start"]:
            groups[-1]["end"] = s["end"]
            groups[-1]["rows"] += [r for r in (s.get("rows") or ()) if r not in groups[-1]["rows"]]
        else:
            groups.append({"key": key, "start": s["start"], "end": s["end"], "rows": list(s.get("rows") or ()), "all_rows": bool(s.get("all_rows"))})
    notes = []
    for g in groups:
        cells, column = g["key"]
        if set(cells) == set(b.cells) and column == b.column:
            continue
        target = next((c for c in cells if c != b.home), None)
        link = ""
        if target is not None:
            row = inp.cell_info.get(target, (target.split("/")[0], ""))[0]
            link = f" → §{row}.{b.name}"
        span = f"lines {g['start']}-{g['end']}" if g["start"] != g["end"] else f"line {g['start']}"
        flows = _names(inp, g["rows"]) + (" flow" if len(g["rows"]) == 1 else " flows")
        if column == b.column:
            text = f"{span} run only for the {flows}{link}"
        else:
            col = inp.column_names.get(column, column)
            text = f"{span} belong to the {col} column" + ("" if g["all_rows"] else f" (for the {flows})") + link
        notes.append({"start": g["start"], "end": g["end"], "rows": g["rows"], "column": column, "cells": list(cells), "text": text})
    return notes


def annotate(b: BlockIn, reason: str, inp: SlicesInput) -> dict:
    notes = notes_of(b, inp)
    cells = doc_sorted([c for n in notes for c in n["cells"]] + list(b.cells), inp.cell_order)
    refs = []
    for c in cells:
        if c == b.home:
            continue
        mine = [n["text"] for n in notes if c in n["cells"]]
        refs.append({"cell": c, "notes": mine})
    return {"home": b.home, "reason": reason, "notes": notes, "references": refs}
