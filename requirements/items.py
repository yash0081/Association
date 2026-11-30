"""The documents the writer works from: for every cell, its citable items in order.

Items come from the cell's blocks (phase 22 order) and from phase 24:
  a block that was sliced        its slices revealed in this cell (expanded) are items; the slices an earlier cell revealed are only links
  an annotated block             whole in its home cell (an item, with the notes), a reference with the notes elsewhere
  any other block                whole in its home cell, a reference elsewhere
Only items that own code in the cell and are changed are *required* to be cited (a reference is citable but never required).
A sliced block can also show up in a cell phase 22 never put it in (a section in another column): that cell gets the items too.
"""
from __future__ import annotations

from .config import RequirementsConfig
from .model import BlockDoc, CellDoc, Item, RequirementsInput


def lines_of(text: str | None, start: int, end: int) -> str:
    return "\n".join((text or "").splitlines()[start - 1:end])


def is_changed(b: BlockDoc, start: int, end: int) -> bool:
    if b.status != "changed":
        return False
    return b.changed_lines is None or any(start <= ln <= end for ln in b.changed_lines)


def _whole(inp: RequirementsInput, b: BlockDoc, notes: list[str]) -> Item:
    ch = is_changed(b, b.start, b.end)
    return Item(b.id, "block", b.id, b.file, b.start, b.end, b.name, ch, ch, b.signature, notes, [], lines_of(inp.text(b.file), b.start, b.end))


def _reference(b: BlockDoc, notes: list[str]) -> Item:
    return Item(b.id, "reference", b.id, b.file, b.start, b.end, b.name, is_changed(b, b.start, b.end), False, b.signature, notes)


def build_cell_docs(inp: RequirementsInput, cfg: RequirementsConfig | None = None) -> dict[str, CellDoc]:
    cfg = cfg or RequirementsConfig()
    docs: dict[str, CellDoc] = {c.id: CellDoc(c) for c in inp.cells}
    for c in inp.cells:
        doc = docs[c.id]
        seen: set[str] = set()
        order = [b for b, _ in c.blocks]
        order += sorted(b for b, rec in inp.slices.items() if c.id in rec.get("cells_view", {}) and b not in order)
        for bid in order:
            b = inp.blocks.get(bid)
            if b is None or bid in seen:
                continue
            seen.add(bid)
            home = dict(c.blocks).get(bid, False)
            if bid in inp.slices:
                text = inp.text(b.file)
                for e in inp.slices[bid].get("cells_view", {}).get(c.id, []):
                    if e["kind"] == "link":
                        doc.links.append(e["text"])
                        continue
                    ctx = [{"start": x["start"], "end": x["end"], "names": x["names"], "text": lines_of(text, x["start"], min(x["end"], x["start"] + cfg.context_lines - 1))}
                           for x in e.get("context", [])]
                    ch = is_changed(b, e["start"], e["end"])
                    doc.items.append(Item(e["slice"], "slice", bid, b.file, e["start"], e["end"], b.name, ch, ch, b.signature, [], ctx,
                                          lines_of(text, e["start"], e["end"])))
            elif bid in inp.annotations:
                ann = inp.annotations[bid]
                if ann.get("home") == c.id:
                    doc.items.append(_whole(inp, b, [n["text"] for n in ann.get("notes", [])]))
                else:
                    notes = next((r["notes"] for r in ann.get("references", []) if r["cell"] == c.id), [])
                    doc.items.append(_reference(b, list(notes)))
            elif home:
                doc.items.append(_whole(inp, b, []))
            else:
                doc.items.append(_reference(b, []))
    return docs
