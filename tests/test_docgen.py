"""Phase 27: the rendered design doc and the whole pipeline (docgen/), with the mock client. No network, no real model.

Rendering runs on the phase 26 test doc (``test_docfix.build``: two rows, two columns, a sliced block shared by two cells, a reference, uses and tests); the
pipeline runs every stage for real on the Phase 12 test repository, answered by one mock that tells the stages apart by their system prompts.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import json
import re
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_docfix as tdf  # noqa: E402
import test_harness as th  # noqa: E402
import test_mapper as tm  # noqa: E402
import test_requirements as trq  # noqa: E402
from docfix.prompts import correction_prompt  # noqa: E402
from docgen import (DocConfig, anchor_of, check_anchors, check_changed_lines, check_deterministic, final_input, render, run_doc)  # noqa: E402
from docgen import __main__ as cli  # noqa: E402
from docgen.render import children_of, segments  # noqa: E402
from harness import MockLLM, Reply, json_reply  # noqa: E402
from hld import hld_prompt  # noqa: E402
from requirements.model import BlockDoc  # noqa: E402
from requirements.prompts import ears_top_prompt, ears_writer_prompt  # noqa: E402
from rows import RowConfig  # noqa: E402

CO, VS, SL, SO, RO, DP, BG = trq.CO, trq.VS, trq.SL, trq.SO, trq.RO, tdf.DP, tdf.BG
README = "# Demo\n\nSome words.\n"


def run(coro):
    return asyncio.run(coro)


def diff_of(model) -> dict[str, frozenset[int]]:
    """Every line of every changed block is a changed line."""
    out: dict[str, set[int]] = {}
    for b in model.static.blocks.values():
        if b.status == "changed":
            out.setdefault(b.file, set()).update(range(b.start, b.end + 1))
    return {f: frozenset(v) for f, v in out.items()}


def world(mutate=None, script=None, supporting=(), extra=(), diff=None, files=None, meta=None, issues=False):
    """(RenderInput, model, DocFix result) of the phase 26 test doc after the correction loop. ``issues``: leave problems for the loop (it answers with its final JSON)."""
    model, w = tdf.build()
    if mutate:
        mutate(model)
    if extra or files:
        blocks = {**model.static.blocks, **{b.id: b for b in extra}}
        model.static = dataclasses.replace(model.static, blocks=blocks, text=lambda f, base=model.static.text: (files or {}).get(f) or base(f))
    fix, _ = tdf.loop(model, w, script or (tdf.Script(json_reply(tdf.FINAL)) if issues else tdf.Script()))
    res = run(fix.run())
    d = diff_of(model) if diff is None else diff
    changed = {b for b, x in model.static.blocks.items() if x.status == "changed"}
    ri = final_input(res.out_dir, model.static, changed=changed, diff=d, supporting=supporting, req_cfg=tdf.CFG.requirements,
                     meta=meta or {"title": "Test doc", "commits": [{"sha": "a" * 40, "subject": "add stock check"}], "commits_total": 3, "files_changed": 5, "repo": "demo"})
    return ri, model, res


def lines_of(md: str) -> list[str]:
    return md.splitlines()


def idx(md: str, needle: str) -> int:
    i = md.find(needle)
    assert i >= 0, f"{needle!r} not in the document"
    return i


# ---------------------------------------------------------------------------------------------------------------------------
class Pieces(unittest.TestCase):
    """The nesting of blocks: what an item owns."""

    SP = [(1, 100, "f.py::", "file"), (10, 40, "f.py::C", "class"), (12, 20, "f.py::C.a", "method"), (25, 30, "f.py::C.b", "method"), (50, 60, "f.py::g", "function")]

    def test_children_are_the_largest_nested_blocks(self):
        self.assertEqual(children_of(self.SP, "f.py::", 1, 100), [(10, 40, "f.py::C"), (50, 60, "f.py::g")])
        self.assertEqual(children_of(self.SP, "f.py::C", 10, 40), [(12, 20, "f.py::C.a"), (25, 30, "f.py::C.b")])
        self.assertEqual(children_of(self.SP, "f.py::g", 50, 60), [])

    def test_a_block_with_the_range_of_the_file_is_inside_the_file_block(self):
        sp = [(1, 5, "f.py::", "file"), (1, 5, "f.py::only", "function")]
        self.assertEqual(children_of(sp, "f.py::", 1, 5), [(1, 5, "f.py::only")])
        self.assertEqual(children_of(sp, "f.py::only", 1, 5), [])

    def test_segments_are_the_range_minus_the_nested_blocks(self):
        self.assertEqual(segments(10, 40, [(12, 20, "a"), (25, 30, "b")]), ([[10, 11], [21, 24], [31, 40]], [[12, 20, "a"], [25, 30, "b"]]))
        self.assertEqual(segments(1, 5, [(1, 5, "a")]), ([], [[1, 5, "a"]]))
        self.assertEqual(segments(14, 22, [(12, 20, "a")]), ([[21, 22]], [[14, 20, "a"]]), "a nested block is clipped to the range")
        self.assertEqual(segments(1, 5, []), ([[1, 5]], []))

    def test_anchors_are_fragment_safe_and_distinct(self):
        a, b = anchor_of("src/a.py::f#12345678"), anchor_of("src/a.py::f#12345679")
        self.assertRegex(a, r"^s-[A-Za-z0-9_.-]+$")
        self.assertNotEqual(a, b)
        self.assertEqual(a, anchor_of("src/a.py::f#12345678"))


# ---------------------------------------------------------------------------------------------------------------------------
class Rendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ri, cls.model, cls.res = world()
        cls.out = render(cls.ri)
        cls.md = cls.out.markdown

    def test_the_sections_come_in_the_order_of_the_spec(self):
        md = self.md
        order = [idx(md, "# Test doc"), idx(md, "## Summary"), idx(md, "## High-level design"), idx(md, "## R1 "), idx(md, "## R2 "), idx(md, "## Interfaces"),
                 idx(md, "## Supporting code"), idx(md, "## Open issues")]
        self.assertEqual(order, sorted(order))

    def test_the_summary_says_what_the_change_is(self):
        self.assertIn("3 commits, 5 files, 6 changed blocks", self.md)
        self.assertIn("`aaaaaaa` add stock check", self.md)
        self.assertIn("- ... and 2 more", self.md)

    def test_the_hld_overview_lists_rows_with_overviews_and_columns_with_responsibilities(self):
        hld = self.md[idx(self.md, "## High-level design"):idx(self.md, "## R1 ")]
        self.assertRegex(hld, r"\[R1\]\(#R1\) \*\*Create order\*\* \(capability\): A customer places an order\.")
        self.assertRegex(hld, r"\[R2\]\(#R2\) \*\*Refund order\*\* \(capability\): Support refunds an order\.")
        self.assertLess(idx(hld, "**Create order**"), idx(hld, "**Refund order**"))
        self.assertRegex(hld, r'<a id="C1"></a>\*\*C1\*\* \*\*Orders API\*\* \(normal\): Handles the order requests\.')
        self.assertIn("**C2** **Orders DB** (normal): Stores orders.", hld)

    def test_a_section_per_row_with_the_row_requirement_then_a_subsection_per_column_in_hld_order(self):
        r1 = self.md[idx(self.md, "## R1 "):idx(self.md, "## R2 ")]
        self.assertIn("**R1** When the Create order flow starts, the system shall complete it.", r1)
        heads = re.findall(r"^### (R\d+\.C\d+) (.+)$", r1, re.M)
        self.assertEqual(heads, [("R1.C2", "Orders DB"), ("R1.C1", "Orders API")], "the HLD puts the database first in this row")
        r2 = self.md[idx(self.md, "## R2 "):idx(self.md, "## Interfaces")]
        self.assertEqual(re.findall(r"^### (R\d+\.C\d+)", r2, re.M), ["R2.C2", "R2.C1"])

    def test_requirements_have_ids_anchors_and_cites_that_link_to_their_code(self):
        cell = self.md[idx(self.md, '<a id="R1.C1"></a>'):idx(self.md, "<a id=\"R2\"></a>")]
        self.assertRegex(cell, r'- <a id="R1\.C1\.1"></a>\*\*R1\.C1\.1\*\* When the flow runs, the system shall run `validate_stock`\.')
        m = re.search(r"R1\.C1\.1.*\n  - cites: \[validate_stock L7-10\]\(#(s-[^)]+)\)", cell)
        self.assertIsNotNone(m)
        self.assertIn(f'<a id="{m.group(1)}"></a>', cell, "the cited item is right below")
        self.assertIn("*Required by:* [R1.C1.1](#R1.C1.1)", cell)

    def test_items_come_in_the_order_of_the_cell_with_code_and_changed_markers(self):
        cell = self.md[idx(self.md, '<a id="R1.C1"></a>'):idx(self.md, "<a id=\"R2\"></a>")]
        names = re.findall(r"^#### `([^`]+)`", cell, re.M)
        self.assertEqual(names, ["stock_level", "validate_stock", "dispatch", "dispatch", "big", "big", "big", "create_order"])
        self.assertIn("     1 | def stock_level(sku):", cell, "unchanged code carries no marker")
        self.assertIn("+    8 |     if order.qty > stock_level(order.sku):", cell)

    def test_only_changed_lines_are_marked(self):
        ri, _, _ = world(diff={"src/orders.py": frozenset({2}), "src/db.py": frozenset(), "src/refunds.py": frozenset(), "src/d.py": frozenset(), "src/big.py": frozenset()})
        md = render(ri).markdown
        self.assertIn("+    2 |     order = build_order(cart)", md)
        self.assertIn("     1 | def create_order(cart):", md)
        self.assertIn("     3 |     validate_stock(order)", md)

    def test_earlier_reveals_are_collapsed_to_links_to_where_they_are_shown(self):
        cell = self.md[idx(self.md, '<a id="R2.C1"></a>'):idx(self.md, "## Interfaces")]
        m = re.search(r"^- \[…lines 1-15, see §R1\.dispatch\]\(#(s-[^)]+)\)$", cell, re.M)
        self.assertIsNotNone(m, cell)
        self.assertIn(f'<a id="{m.group(1)}"></a>', self.md[:idx(self.md, '<a id="R2"></a>')], "the target is in R1, before this cell")
        self.assertNotIn("charge_3(ctx)", cell, "the collapsed reveal is not repeated")

    def test_context_lines_are_greyed_and_not_owned(self):
        cell = self.md[idx(self.md, '<a id="R2.C1"></a>'):idx(self.md, "## Interfaces")]
        self.assertIn("*Context, not owned: ctx (lines 2-2)*", cell)
        self.assertIn("~    2 |     ctx = build(payload)", cell)
        for it in self.out.sidecar["rows"][1]["cells"][1]["items"]:
            for c in it["context"]:
                owned = {n for a, b in it["owned"] for n in range(a, b + 1)}
                self.assertFalse(owned & {n for n, _ in c["lines"]} - set(range(it["start"], it["end"] + 1)))

    def test_references_show_the_signature_the_note_and_where_the_code_is(self):
        cell = self.md[idx(self.md, '<a id="R2.C2"></a>'):idx(self.md, '<a id="R2.C1"></a>')]
        self.assertRegex(cell, r"- see `save_order` \(`src/db\.py:1-4`\) - shown in \[R1\.C2\]\(#s-[^)]+\): `def save_order\(order\)`")

    def test_uses_links_go_both_ways(self):
        c1 = self.md[idx(self.md, '<a id="R1.C1"></a>'):idx(self.md, "<a id=\"R2\"></a>")]
        c2 = self.md[idx(self.md, '<a id="R1.C2"></a>'):idx(self.md, '<a id="R1.C1"></a>')]
        self.assertIn("- uses §[R1.C2](#R1.C2): `create_order` -> `save_order`", c1)
        self.assertIn("- used by §[R1.C1](#R1.C1): `create_order` -> `save_order`", c2)
        self.assertIn("- used by §[R2.C1](#R2.C1): `refund_order` -> `save_order`", c2)

    def test_tests_and_history_are_shown(self):
        self.assertIn("  - tests: `tests/test_orders.py::test_create`", self.md)
        self.assertIn("*History:* `aaaaaaa` add stock check", self.md)

    def test_the_interfaces_section_has_one_table_per_column_pair(self):
        sec = self.md[idx(self.md, "## Interfaces"):idx(self.md, "## Supporting code")]
        self.assertEqual(re.findall(r"^### (C\d+ -> C\d+): (.+)$", sec, re.M), [("C1 -> C2", "Orders API -> Orders DB")])
        self.assertRegex(sec, r"\| \[create_order\]\(#s-[^)]+\) \| \[save_order\]\(#s-[^)]+\) \| `def save_order\(order\)` \| call \| 4 \|")

    def test_nothing_supporting_and_no_open_issues_say_none(self):
        self.assertRegex(self.md, r"## Supporting code\n\nNone\.")
        self.assertRegex(self.md, r"## Open issues\n\n.*\n\nNone\.")

    def test_the_sidecar_is_json_with_the_same_structure(self):
        side = json.loads(json.dumps(self.out.sidecar))
        self.assertEqual([r["id"] for r in side["rows"]], ["R1", "R2"])
        self.assertEqual([c["id"] for c in side["rows"][0]["cells"]], ["R1.C2", "R1.C1"])
        c = side["rows"][0]["cells"][1]
        self.assertEqual([r["id"] for r in c["requirements"]][:2], ["R1.C1.1", "R1.C1.2"])
        item = next(i for i in c["items"] if i["name"] == "validate_stock")
        self.assertEqual((item["file"], item["start"], item["end"], item["status"]), ("src/orders.py", 7, 10, "changed"))
        self.assertEqual([ln[0] for ln in item["lines"]], [7, 8, 9, 10])
        self.assertEqual(item["required_by"], ["R1.C1.1"])
        self.assertEqual([x["id"] for x in side["hld"]["columns"]], ["C1", "C2"])
        self.assertTrue(side["interfaces"] and side["anchors"] and side["links"] and side["owned"])

    def test_every_requirement_slice_and_block_item_is_an_anchor(self):
        side = self.out.sidecar
        ids = {r["id"] for row in side["rows"] for c in row["cells"] for r in c["requirements"]}
        self.assertEqual(ids, {r["id"] for c in self.ri.requirements["cells"] for r in c["requirements"]})
        for row in side["rows"]:
            for c in row["cells"]:
                for it in c["items"]:
                    self.assertEqual(it["anchor"], anchor_of(it["id"]))
                    self.assertEqual(side["anchors"][it["anchor"]], "item")
        self.assertTrue(all(side["anchors"][i] == "requirement" for i in ids))


# ---------------------------------------------------------------------------------------------------------------------------
class Anchors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ri, _, _ = world()
        cls.out = render(cls.ri)

    def test_a_clean_doc_resolves_every_anchor_and_every_link_goes_both_ways(self):
        r = check_anchors(self.out.markdown, self.out.sidecar)
        self.assertTrue(r["ok"], r)
        self.assertGreater(r["links"], 20)
        pairs = {(p["from"], p["to"]) for p in self.out.sidecar["links"]}
        self.assertTrue(all((b, a) in pairs for a, b in pairs))

    def test_a_requirement_and_the_item_it_cites_link_to_each_other(self):
        pairs = {(p["from"], p["to"], p["kind"]) for p in self.out.sidecar["links"]}
        a = anchor_of(VS)
        self.assertIn(("R1.C1.1", a, "cites"), pairs)
        self.assertIn((a, "R1.C1.1", "cited_by"), pairs)

    def test_a_dangling_link_is_found(self):
        md = self.out.markdown.replace("](#R1.C2)", "](#R9.C9)", 1)
        r = check_anchors(md, self.out.sidecar)
        self.assertFalse(r["ok"])
        self.assertEqual(r["dangling_links"], ["R9.C9"])

    def test_a_duplicate_anchor_is_found(self):
        md = self.out.markdown.replace('<a id="R2"></a>', '<a id="R1"></a>', 1)
        r = check_anchors(md, self.out.sidecar)
        self.assertEqual(r["duplicate_anchors"], ["R1"])
        self.assertIn("R2", r["anchors_missing_in_markdown"])

    def test_a_link_that_goes_one_way_only_is_found(self):
        side = json.loads(json.dumps(self.out.sidecar))
        side["links"] = [p for p in side["links"] if not (p["from"] == anchor_of(VS) and p["to"] == "R1.C1.1")]
        r = check_anchors(self.out.markdown, side)
        self.assertFalse(r["ok"])
        self.assertEqual(r["one_way_links"], [["R1.C1.1", anchor_of(VS)]])

    def test_text_that_looks_like_an_anchor_inside_code_is_not_one(self):
        md = '<a id="x"></a>\n```\n+    1 | <a id="y"></a> [z](#nowhere)\n```\n[ok](#x)\n'
        r = check_anchors(md, {"anchors": {"x": "item"}, "links": []})
        self.assertTrue(r["ok"], r)

    def test_anchors_stay_unique_when_a_block_is_shown_twice(self):
        def two_homes(model):
            model.members["R2/db"] = [(SO, True)]                     # save_order is the home of two cells: the loop is left with an issue
        ri, _, _ = world(two_homes, issues=True)
        out = render(ri)
        r = check_anchors(out.markdown, out.sidecar)
        self.assertEqual(r["counts"]["duplicate_anchors"], 0)
        c = check_changed_lines(out.owned, ri.diff)
        self.assertGreater(c["owned_more_than_once"], 0, "...and the changed-lines check says the code is shown twice")


# ---------------------------------------------------------------------------------------------------------------------------
class ChangedLines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ri, _, _ = world()
        cls.out = render(cls.ri)

    def test_every_changed_line_is_owned_exactly_once(self):
        r = check_changed_lines(self.out.owned, self.ri.diff)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["changed_lines"], sum(len(v) for v in self.ri.diff.values()))
        self.assertEqual((r["owned_once"], r["missing"], r["owned_more_than_once"]), (r["changed_lines"], 0, 0))
        self.assertEqual(r["owned_by"]["cells"], r["changed_lines"])

    def test_a_slice_shared_by_two_cells_is_owned_once(self):
        owners = [o for o in self.out.owned if o["file"] == "src/d.py"]
        self.assertEqual(sorted(tuple(o["segments"][0]) for o in owners), [(1, 15), (16, 27), (28, 32)])

    def test_a_line_nobody_owns_is_missing(self):
        owned = [o for o in self.out.owned if o["item"] != VS]
        r = check_changed_lines(owned, self.ri.diff)
        self.assertFalse(r["ok"])
        self.assertEqual(r["missing"], 4)
        self.assertEqual(r["missing_examples"][:2], ["src/orders.py:7", "src/orders.py:8"])

    def test_a_line_two_items_own_is_reported_with_its_owners(self):
        extra = {"anchor": "dup", "item": "dup", "block": CO, "file": "src/orders.py", "segments": [[3, 3]], "where": "R1.C1"}
        r = check_changed_lines(self.out.owned + [extra], self.ri.diff)
        self.assertEqual(r["owned_more_than_once"], 1)
        self.assertEqual(r["multiple_examples"][0]["line"], "src/orders.py:3")
        self.assertIn("dup", r["multiple_examples"][0]["owners"])

    def test_a_block_that_nests_others_owns_only_its_own_lines(self):
        file_block = BlockDoc("src/orders.py::", "src/orders.py", 1, 10, "", "file", None, "changed")
        sup = [{"block": "src/orders.py::", "reason": "module glue", "by": "classifier"}]
        ri, _, _ = world(extra=[file_block], supporting=sup, issues=True, diff={**diff_of(self.__class__._model()), "src/orders.py": frozenset(range(1, 11))})
        out = render(ri)
        owned = next(o for o in out.owned if o["item"] == "src/orders.py::")
        self.assertEqual(owned["segments"], [[6, 6]])
        sec = out.markdown[idx(out.markdown, "## Supporting code"):idx(out.markdown, "## Open issues")]
        self.assertRegex(sec, r"\.\.\. create_order \(lines 1-5, shown in \[R1\.C1\]\(#s-[^)]+\)\)")
        self.assertRegex(sec, r"\.\.\. validate_stock \(lines 7-10, shown in \[R1\.C1\]\(#s-[^)]+\)\)")
        self.assertIn("*Why here:* module glue", sec)
        r = check_changed_lines(out.owned, ri.diff)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["owned_by"]["supporting"], 1)

    @staticmethod
    def _model():
        return tdf.build()[0]

    def test_changed_blocks_in_no_cell_are_shown_as_unplaced_and_still_counted(self):
        def drop(model):
            model.members["R2/api"] = [(DP, False), (BG, False)]
        ri, _, _ = world(drop, issues=True)
        out = render(ri)
        sec = out.markdown[idx(out.markdown, "## Supporting code"):idx(out.markdown, "## Open issues")]
        self.assertIn("### Changed blocks not placed in any cell", sec)
        self.assertIn("#### `refund_order`", sec)
        r = check_changed_lines(out.owned, ri.diff)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["owned_by"]["unplaced"], 4)

    def test_changed_lines_in_no_block_are_shown_as_plain_ranges(self):
        diff = {**diff_of(self.__class__._model()), "README.md": frozenset({1, 2, 3})}
        ri, _, _ = world(diff=diff, files={"README.md": README})
        out = render(ri)
        sec = out.markdown[idx(out.markdown, "## Supporting code"):idx(out.markdown, "## Open issues")]
        self.assertIn("### Changed lines in no block", sec)
        self.assertIn("#### `README.md:1-3` - changed", sec)
        self.assertIn("+    3 | Some words.", sec)
        r = check_changed_lines(out.owned, ri.diff)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["owned_by"]["other"], 3)

    def test_a_file_without_text_at_head_is_listed_and_counted_missing(self):
        diff = {**diff_of(self.__class__._model()), "logo.png": frozenset({1})}
        ri, _, _ = world(diff=diff)
        out = render(ri)
        self.assertIn("`logo.png`: 1 changed lines, but the file has no text at head", out.markdown)
        r = check_changed_lines(out.owned, ri.diff)
        self.assertFalse(r["ok"])
        self.assertEqual(r["missing_files"], ["logo.png"])

    def test_supporting_blocks_are_shown_with_their_reason(self):
        helper = BlockDoc("src/util.py::helper", "src/util.py", 1, 2, "helper", "function", "def helper()", "changed")
        sup = [{"block": "src/util.py::helper", "reason": "used everywhere", "by": "classifier"}]
        ri, _, _ = world(extra=[helper], supporting=sup, issues=True, files={"src/util.py": "def helper():\n    return 1\n"}, diff={**diff_of(self.__class__._model()), "src/util.py": frozenset({2})})
        out = render(ri)
        sec = out.markdown[idx(out.markdown, "## Supporting code"):idx(out.markdown, "## Open issues")]
        self.assertIn("### Supporting blocks", sec)
        self.assertIn("#### `helper` - `src/util.py:1-2` - changed", sec)
        self.assertIn("*Why here:* used everywhere", sec)
        self.assertIn("+    2 |     return 1", sec)
        self.assertTrue(check_changed_lines(out.owned, ri.diff)["ok"])


# ---------------------------------------------------------------------------------------------------------------------------
class Issues(unittest.TestCase):
    def test_open_issues_are_listed_and_linked_to_their_cells_both_ways(self):
        def plant(model):
            tdf.swap_columns(model)
            model.members["R2/api"] = [(DP, False), (BG, False)]
        ri, _, res = world(plant, issues=True)
        out = render(ri)
        self.assertTrue(ri.open_issues["issues"])
        sec = out.markdown[idx(out.markdown, "## Open issues"):]
        first = ri.open_issues["issues"][0]
        self.assertRegex(sec, rf'<a id="issue-{re.escape(first["id"])}"></a>\*\*{re.escape(first["id"])}\*\* \(severity')
        self.assertIn("order violations 1", sec)
        r = check_anchors(out.markdown, out.sidecar)
        self.assertTrue(r["ok"], r)
        pairs = {(p["from"], p["to"]) for p in out.sidecar["links"]}
        linked = [(a, b) for a, b in pairs if b.startswith("issue-") and a.startswith("R")]
        self.assertTrue(linked, "a cell points at its issue")
        self.assertTrue(all((b, a) in pairs for a, b in linked), "...and the issue points back")
        self.assertEqual(len(out.sidecar["open_issues"]["issues"]), len(ri.open_issues["issues"]))

    def test_accepted_issues_are_listed_with_their_reasons(self):
        ri, _, _ = world()
        ri.accepted = [{"id": "i-1", "summary": "dispatch is long", "reason": "it is one switch"}]
        md = render(ri).markdown
        self.assertIn("### Accepted (not open)", md)
        self.assertIn("- **i-1** dispatch is long - accepted: it is one switch", md)


# ---------------------------------------------------------------------------------------------------------------------------
class Determinism(unittest.TestCase):
    def test_the_same_files_give_the_same_bytes(self):
        ri, _, _ = world()
        a, b = render(ri), render(ri)
        self.assertEqual(a.markdown, b.markdown)
        ja, jb = (json.dumps(x.sidecar, indent=1, ensure_ascii=False) for x in (a, b))
        self.assertEqual(ja, jb)
        self.assertTrue(check_deterministic((a.markdown, ja), (b.markdown, jb))["ok"])

    def test_two_independent_runs_of_the_correction_loop_render_alike(self):
        a, b = (render(world()[0]) for _ in range(2))
        self.assertEqual(a.markdown, b.markdown)
        self.assertEqual(json.dumps(a.sidecar, sort_keys=True), json.dumps(b.sidecar, sort_keys=True))

    def test_a_difference_is_located(self):
        r = check_deterministic(("a\nb\nc\n", "{}"), ("a\nB\nc\n", "{}"))
        self.assertEqual((r["ok"], r["markdown_equal"], r["first_difference_line"]), (False, False, 2))

    def test_a_code_fence_is_longer_than_any_run_of_backticks_in_the_code(self):
        ri, _, _ = world(diff={}, files={"src/db.py": "def save_order(order):\n    s = '''```'''\n    session.add(row)\n    return row\n"})
        md = render(ri).markdown
        self.assertIn("````\n     1 | def save_order(order):", md)
        self.assertTrue(check_anchors(md, render(ri).sidecar)["ok"])


# ---------------------------------------------------------------------------------------------------------------------------
class Setup(unittest.TestCase):
    """The pipeline's settings."""

    def test_the_default_file_is_read(self):
        cfg = DocConfig.load()
        self.assertEqual((cfg.max_cost, sorted(cfg.stages)), (10.0, ["cells", "correction", "hld", "labels", "requirements"]))
        self.assertEqual(cfg.stages["requirements"], {"cost": 3.0})
        self.assertEqual(cfg.map.max_cost, 4.0)

    def test_unknown_keys_and_stages_are_refused(self):
        for text, msg in (("max_cost: 1\nfoo: 2\n", "unknown keys"), ("stages:\n  nope:\n    cost: 1\n", "unknown stages"), ("stages:\n  hld:\n    dollars: 1\n", "unknown limits")):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "doc.yaml"
                p.write_text(text)
                with self.assertRaisesRegex(ValueError, msg):
                    DocConfig.load(str(p))

    def test_a_null_cap_means_no_cap(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "doc.yaml"
            p.write_text("max_cost: null\nstages:\n  hld:\n    cost: null\n")
            cfg = DocConfig.load(str(p))
        self.assertEqual((cfg.max_cost, cfg.stages["hld"]), (None, {}))


# ---------------------------------------------------------------------------------------------------------------------------
class Pipe:
    """One mock for all stages, told apart by the system prompt: the map loops (test_mapper's scripts), the HLD (derived from grid.json), the writers (test_requirements),
    the correction loop (its final JSON at once)."""

    HLD_COST = 0.25

    def __init__(self, fail_hld: bool = False):
        self.s = th.setup_repo()
        self.root = Path(tempfile.mkdtemp(prefix="docgen-test-"))
        self.world, self.writer, self.fail_hld = tm.World(), trq.Writer(), fail_hld
        self.who: list[str] = []
        self.llm = MockLLM(responder=self.responder, cfg=th.CFG)
        ch = json.loads((self.s["tmp"] / "out" / "changed.json").read_text())
        self.info = {"base": ch["base"], "head": ch["head"]}
        self.changed = {b for cb in ch["blocks"] for b in [cb.get("new_id") or (cb["id"] if cb.get("status") != "deleted" else None)] if b}
        self.map_kw = {"row_cfg": RowConfig(shared_score_threshold=3.0, severity_threshold=3.0), "row_triggers": tm.TRIGS}

    def grid(self) -> dict:
        return json.loads(sorted((self.root / "runs").glob("*/grid.json"))[-1].read_text())

    def hld(self):
        g = self.grid()
        rows = [{"id": r["id"], "position": n, "reason": "order", "overview": f"{r['name']} flow",
                 "columns": [{"id": c, "position": i, "reason": "x"} for i, c in enumerate(sorted(g["cells"].get(r["id"], {})), 1)]} for n, r in enumerate(g["rows"], 1)]
        return dataclasses.replace(json_reply({"rows": rows, "columns": [{"id": c["id"], "responsibility": f"{c['name']} does its part"} for c in g["columns"]]}), cost=self.HLD_COST)

    def responder(self, req):
        system = req.messages[0]["content"]
        if system == hld_prompt():
            self.who.append("hld")
            if self.fail_hld:
                raise RuntimeError("the gateway is down")
            return self.hld()
        if system in (ears_writer_prompt(), ears_top_prompt()):
            self.who.append("requirements")
            return self.writer._respond(req)
        if system.startswith("You review one cell"):                      # the critic of the correction loop: finds nothing
            self.who.append("correction")
            return Reply(content="[]", cost=0.125)
        if correction_prompt().splitlines()[0] in system:
            self.who.append("correction")
            return dataclasses.replace(json_reply(tm.FINAL), cost=0.125)
        self.who.append("map")
        return self.world.responder(req)

    def run(self, cfg=None, cache=True, **kw):
        return run(run_doc(self.llm, self.s["ctx"], self.s["tmp"] / "out", self.root / "runs", cfg or DocConfig(), info=self.info, changed=self.changed,
                           repo_info={"repo": self.s["repo"].path}, cache_dir=self.root / "cache" if cache else None, map_kw=self.map_kw, **kw))


STAGES = ["index", "map", "hld", "cells", "labels", "slices", "requirements", "correction", "render"]


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Pipe()
        cls.res = cls.p.run()

    def test_every_stage_runs_in_order_and_the_doc_is_written(self):
        res = self.res
        self.assertIsNone(res.error, res.error)
        self.assertEqual([s.name for s in res.stages], STAGES)
        self.assertEqual([s.status for s in res.stages if s.name not in ("index",)], ["ok"] * 8)
        for k in ("markdown", "json", "checks"):
            self.assertTrue(Path(res.outputs[k]).exists(), k)
        self.assertTrue(res.ok)

    def test_counts_per_stage(self):
        c = {s.name: s.counts for s in self.res.stages}
        self.assertEqual((c["map"]["rows"], c["map"]["columns"]), (3, 2))
        self.assertEqual((c["hld"]["rows"], c["hld"]["columns"], c["hld"]["status"]), (3, 2, "ok"))
        self.assertEqual(c["cells"]["cells"], 4)
        self.assertGreater(c["cells"]["supporting"], 0)
        self.assertEqual(c["labels"]["multi_cell_blocks"], 0)
        self.assertEqual(c["requirements"]["cells"], 4)
        self.assertEqual(c["correction"]["status"], "complete")
        self.assertEqual((c["render"]["rows"], c["render"]["cells"]), (3, 4))

    def test_cost_calls_and_tokens_are_the_stages_own(self):
        by = {s.name: s for s in self.res.stages}
        self.assertEqual(by["hld"].calls, 1)
        self.assertAlmostEqual(by["hld"].cost, Pipe.HLD_COST)
        self.assertEqual(by["hld"].by_tier["strong"]["calls"], 1)
        self.assertEqual(by["correction"].calls, 2)                              # the critic looks at the two cells that have code, finds nothing, and the loop has nothing to fix
        self.assertAlmostEqual(by["correction"].cost, 2 * 0.125)
        self.assertGreater(by["map"].calls, 3)
        self.assertEqual(sorted(by["map"].by_tier), ["cheap", "strong"])
        self.assertAlmostEqual(by["map"].cost, by["map"].by_tier["cheap"]["cost"] + by["map"].by_tier["strong"]["cost"])
        self.assertEqual(by["cells"].calls, 0)
        self.assertEqual(by["slices"].cost, 0.0)
        self.assertEqual(by["render"].cost, 0.0)
        total = sum(s.cost for s in self.res.stages)
        self.assertAlmostEqual(self.res.cost(), total)
        self.assertAlmostEqual(sum(v["cost"] for v in self.res.by_tier().values()), total)
        self.assertAlmostEqual(self.res.cap["ledger"], total)

    def test_each_model_stage_has_its_own_call_log(self):
        d = self.res.dir / "llm"
        self.assertEqual(sorted(p.stem for p in d.glob("*.jsonl")), ["correction", "hld", "requirements"])
        n = sum(len(p.read_text().splitlines()) for p in d.glob("*.jsonl"))
        self.assertEqual(n, sum(s.calls for s in self.res.stages if s.name in ("hld", "requirements", "correction")))
        self.assertTrue((self.res.dir / "columns" / "llm.jsonl").exists() and (self.res.dir / "rows" / "llm.jsonl").exists(), "the map keeps its two logs")

    def test_the_three_checks_pass(self):
        c = self.res.checks
        self.assertTrue(c["anchors"]["ok"], c["anchors"])
        self.assertTrue(c["changed_lines"]["ok"], c["changed_lines"])
        self.assertTrue(c["deterministic"]["ok"])
        self.assertGreater(c["changed_lines"]["changed_lines"], 0)
        self.assertEqual(json.loads(Path(self.res.outputs["checks"]).read_text())["changed_lines"]["missing"], 0)

    def test_every_changed_line_of_the_repository_change_is_in_the_doc(self):
        sidecar = json.loads(Path(self.res.outputs["json"]).read_text())
        by_file: dict[str, set[int]] = {}
        for o in sidecar["owned"]:
            for a, b in o["segments"]:
                by_file.setdefault(o["file"], set()).update(range(a, b + 1))
        from sections.load import changed_lines_by_file
        ch = json.loads((self.p.s["tmp"] / "out" / "changed.json").read_text())
        diff = changed_lines_by_file(self.p.s["repo"].path, ch["base"], ch["head"])
        self.assertTrue(diff)
        for f, lines in diff.items():
            self.assertTrue(lines <= by_file.get(f, set()), f)

    def test_the_markdown_is_the_doc(self):
        md = Path(self.res.outputs["markdown"]).read_text()
        for needle in ("## Summary", "## High-level design", "## R3 Nightly", "## Unchanged flows", '<a id="R1"></a>**R1** **Orders**',
                       "## Interfaces", "## Supporting code", "## Open issues"):
            self.assertIn(needle, md)
        self.assertNotIn("## R1 Orders", md)
        self.assertIn("`purge_cache`", md)

    def test_the_summary_is_written_as_json(self):
        s = json.loads((self.res.dir / "doc" / "summary.json").read_text())
        self.assertEqual([x["name"] for x in s["stages"]], STAGES)
        self.assertEqual(s["run"], self.res.id)
        self.assertAlmostEqual(s["cost"], self.res.cost())
        self.assertTrue(all(k in s["stages"][1] for k in ("seconds", "cost", "calls", "by_tier", "counts", "cache", "status")))

    def test_the_report_has_counts_cost_per_stage_and_tier_timings_and_cache_hits(self):
        text = self.res.report()
        for needle in ("stages:", "map ", "hld ", "cells ", "labels ", "slices ", "requirements ", "correction ", "render ", "cost per tier:", "cache hits: 0 of 6 model stages",
                       "check anchors: OK", "check changed lines: OK", "check determinism", "open issues: 0", "hld/strong: 1 calls"):
            self.assertIn(needle, text)
        self.assertRegex(text, r"hld\s+ok\s+[\d.]+s\s+\$0\.2500\s+1 calls")

    def test_a_rerun_on_the_cache_calls_no_model_spends_nothing_and_gives_the_same_bytes(self):
        before = len(self.p.llm.calls)
        again = self.p.run()
        self.assertEqual(len(self.p.llm.calls), before, "no model call")
        self.assertEqual([s.status for s in again.stages if s.name in ("map", "hld", "cells", "labels", "requirements", "correction")], ["cached"] * 6)
        self.assertEqual(again.cost(), 0.0)
        self.assertEqual(sum(s.calls for s in again.stages), 0)
        self.assertGreater(again.stage("map").cache["saved_cost"], 0)
        self.assertEqual({s.name: s.counts for s in again.stages if s.name != "index"}, {s.name: s.counts for s in self.res.stages if s.name != "index"})
        self.assertNotEqual(again.id, self.res.id)
        for k in ("markdown", "json", "checks"):
            self.assertEqual(Path(again.outputs[k]).read_bytes(), Path(self.res.outputs[k]).read_bytes(), k)
        self.assertIn("cache hits: 6 of 6 model stages", again.report())
        self.assertTrue(check_deterministic((Path(again.outputs["markdown"]).read_text(), Path(again.outputs["json"]).read_text()),
                                            (Path(self.res.outputs["markdown"]).read_text(), Path(self.res.outputs["json"]).read_text()))["ok"])

    def test_a_changed_setting_runs_that_stage_and_every_one_after_it_again(self):
        cfg = DocConfig()
        cfg.hld = dataclasses.replace(cfg.hld, revision_tokens=cfg.hld.revision_tokens + 1)
        n = len(self.p.who)
        res = self.p.run(cfg)
        self.assertEqual([(s.name, s.status) for s in res.stages if s.name in ("map", "hld", "cells", "labels", "requirements", "correction")],
                         [("map", "cached"), ("hld", "ok"), ("cells", "ok"), ("labels", "ok"), ("requirements", "ok"), ("correction", "ok")])
        self.assertEqual(sorted(set(self.p.who[n:])), ["correction", "hld", "requirements"])
        self.assertEqual(Path(res.outputs["markdown"]).read_bytes(), Path(self.res.outputs["markdown"]).read_bytes(), "the mock answers alike, so does the doc")

    def test_the_map_can_be_taken_from_an_earlier_run(self):
        p = Pipe()
        first = p.run()
        n = len(p.who)
        res = p.run(map_from=first.dir, cache=False)
        self.assertTrue(res.ok, res.error)
        m = res.stage("map")
        self.assertEqual((m.status, m.cost, m.calls), ("reused", 0.0, 0))
        self.assertEqual(m.cache["reused_from"], str(first.dir))
        self.assertAlmostEqual(m.cache["earlier_cost"], first.stage("map").cost)
        self.assertEqual(m.counts, first.stage("map").counts)
        self.assertNotIn("map", p.who[n:], "the map loops did not run")
        self.assertEqual(sorted(set(p.who[n:])), ["correction", "hld", "requirements"])
        self.assertIn("map reused from", res.report())
        self.assertIn("cache hits: 0 of 6 model stages", res.report())
        self.assertEqual(Path(res.outputs["markdown"]).read_bytes(), Path(first.outputs["markdown"]).read_bytes())

    def test_reusing_something_that_is_not_a_map_run_stops_at_once(self):
        p = Pipe()
        with tempfile.TemporaryDirectory() as d:
            res = p.run(map_from=d)
        self.assertFalse(res.ok)
        self.assertEqual([s.name for s in res.stages], ["index", "map"])
        self.assertIn("is not a map run", res.error)

    def test_a_stage_limit_from_the_config_is_the_stages_budget(self):
        cfg = DocConfig()
        cfg.stages = {**cfg.stages, "hld": {"cost": 0.01}}
        p = Pipe()
        res = p.run(cfg)
        self.assertEqual(res.stage("hld").status, "ok")
        self.assertAlmostEqual(res.stage("hld").cost, Pipe.HLD_COST, msg="a call in flight still finishes: the limit stops the next one, not this")
        self.assertEqual(res.cap["reached"], None)


class Failures(unittest.TestCase):
    def test_a_stage_that_fails_ends_the_run_and_says_where(self):
        p = Pipe(fail_hld=True)
        res = p.run()
        self.assertFalse(res.ok)
        self.assertEqual([s.name for s in res.stages], ["index", "map", "hld"])
        self.assertEqual(res.stage("hld").status, "error")
        self.assertIn("stage hld failed", res.error)
        self.assertEqual(res.outputs, {})
        self.assertIn("FAILED: stage hld failed", res.report())

    def test_a_rerun_after_the_failure_resumes_with_the_finished_stages_cached(self):
        p = Pipe(fail_hld=True)
        p.run()
        p.fail_hld = False
        n = len(p.who)
        res = p.run()
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.stage("map").status, "cached")
        self.assertEqual(res.stage("hld").status, "ok")
        self.assertNotIn("map", p.who[n:], "the map is not paid for again")

    def test_a_run_without_a_cache_stores_nothing(self):
        p = Pipe()
        res = p.run(cache=False)
        self.assertTrue(res.ok, res.error)
        self.assertFalse((p.root / "cache").exists())
        self.assertEqual(res.stage("map").cache["hit"], False)


class Cli(unittest.TestCase):
    def run_cli(self, p: Pipe, *args):
        runs = p.root / "runs"
        argv = [p.s["repo"].path, "--base", "main", "--head", "feature", "--runs", str(runs), "--index-out", str(p.s["tmp"] / "out"), *args]
        buf = io.StringIO()
        info = {**p.info, "blocks": 1, "edges": 1, "triggers": 1, "changed_blocks": len(p.changed), "seconds": 0.0, "files_from_cache": 3, "files_reparsed": 0,
                "edges_reused": True, "manifests_reused": True, "previous_run": True}
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(cli, "GatewayClient", lambda cfg: p.llm), mock.patch.object(cli, "index_repo", lambda *a: (p.s["ctx"], p.changed, info)), \
                mock.patch.object(cli.ModelConfig, "load", staticmethod(lambda *a: th.CFG)), \
                mock.patch("docgen.pipeline.run_map", partial(__import__("mapper.run", fromlist=["run_map"]).run_map, **p.map_kw)):
            code = cli.main(argv)
        return code, buf.getvalue()

    def test_the_command_runs_the_pipeline_prints_the_summary_and_copies_the_doc(self):
        p = Pipe()
        out = p.root / "out"
        code, text = self.run_cli(p, "--out", str(out))
        self.assertEqual(code, 0, text)
        self.assertIn("doc run ", text)
        self.assertIn("check changed lines: OK", text)
        self.assertEqual(sorted(x.name for x in out.iterdir()), ["checks.json", "doc.html", "doc.json", "doc.md"])
        self.assertIn("## R3 Nightly", (out / "doc.md").read_text())
        self.assertIn("## Unchanged flows", (out / "doc.md").read_text())

    def test_the_rerun_check_runs_twice_and_compares_the_bytes(self):
        p = Pipe()
        code, text = self.run_cli(p, "--rerun-check")
        self.assertEqual(code, 0, text)
        self.assertIn("--- rerun on the cache ---", text)
        self.assertIn("rerun check: doc.md identical True, doc.json identical True; rerun cost 0.0000, cache hits 6", text)

    def test_a_missing_key_is_reported_and_nothing_runs(self):
        p = Pipe()
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(cli, "GatewayClient", side_effect=cli.LLMError("no key")), \
                mock.patch.object(cli.ModelConfig, "load", staticmethod(lambda *a: th.CFG)):
            code = cli.main([p.s["repo"].path, "--runs", str(p.root / "runs")])
        self.assertEqual(code, 2)
        self.assertIn("no key", err.getvalue())


class HtmlAndServe(unittest.TestCase):
    def test_render_html_embeds_sidecar_and_escapes_script_close(self):
        from docgen import render_html
        ri, _, _ = world(meta={"title": "Demo </script> & Co"})
        side = render(ri).sidecar
        html = render_html(side)
        self.assertIn("<!doctype html>", html)
        self.assertIn("Demo &lt;/script&gt; &amp; Co", html)
        self.assertNotIn("Demo </script>", html)
        self.assertIn("Functional Decompositions", html)

    def test_serve_serves_html_and_json_from_dir_or_file(self):
        import threading
        import urllib.request
        from docgen.serve import make_server, resolve_doc_json
        ri, _, _ = world()
        side = render(ri).sidecar
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "doc.json"
            p.write_text(json.dumps(side), encoding="utf8")
            self.assertEqual(resolve_doc_json(d), p)
            self.assertEqual(resolve_doc_json(p), p)
            srv, _ = make_server(d, "127.0.0.1", 0)
            host, port = srv.server_address
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://{host}:{port}/") as r:
                    self.assertEqual(r.status, 200)
                    body = r.read().decode("utf8")
                    self.assertIn("<!doctype html>", body)
                    self.assertIn("R1.C1.1", body)
                with urllib.request.urlopen(f"http://{host}:{port}/doc.json") as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(json.loads(r.read())["summary"], side["summary"])
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)

    def test_live_empty_and_post_api_run(self):
        import threading
        import time
        import urllib.error
        import urllib.request
        from docgen import render_html
        from docgen.serve import make_server

        html = render_html(None, live=True, defaults={"repo": "/tmp/foo", "base": "HEAD~1", "head": "HEAD"})
        self.assertIn('"live": true', html)
        self.assertIn('"/tmp/foo"', html)

        ri, _, _ = world()
        side = render(ri).sidecar
        with tempfile.TemporaryDirectory() as d:
            out_json = Path(d) / "doc.json"

            def fake_runner(repo, base, head, use_cache, runs_dir, index_out, log):
                log(f"[mock] {repo} {base}..{head} cache={use_cache}")
                out_json.write_text(json.dumps(side), encoding="utf8")
                return out_json, "done in 0.1s · $0.0000"

            srv, initial = make_server(None, "127.0.0.1", 0, defaults={"repo": d}, runner=fake_runner)
            self.assertIsNone(initial)
            host, port = srv.server_address
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Before any run: / works, /api/status shows not ready, /doc.json is 404
                with urllib.request.urlopen(f"http://{host}:{port}/") as r:
                    self.assertEqual(r.status, 200)
                with urllib.request.urlopen(f"http://{host}:{port}/api/status") as r:
                    st = json.loads(r.read())
                    self.assertFalse(st["running"])
                    self.assertFalse(st["doc_ready"])
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://{host}:{port}/doc.json")
                self.assertEqual(ctx.exception.code, 404)

                # Invalid repo -> 400
                bad_req = urllib.request.Request(
                    f"http://{host}:{port}/api/run",
                    data=json.dumps({"repo": "/no/such/path/xyz"}).encode("utf8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)

                # Valid run -> 202, polls to doc_ready, /doc.json serves sidecar
                req = urllib.request.Request(
                    f"http://{host}:{port}/api/run",
                    data=json.dumps({"repo": d, "base": "HEAD~1", "head": "HEAD", "use_cache": True}).encode("utf8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    self.assertEqual(r.status, 202)
                for _ in range(50):
                    with urllib.request.urlopen(f"http://{host}:{port}/api/status") as r:
                        st = json.loads(r.read())
                    if not st["running"] and st["doc_ready"]:
                        break
                    time.sleep(0.05)
                self.assertTrue(st["doc_ready"])
                self.assertTrue(bool(st["doc_version"]))
                self.assertIn("done in 0.1s", st["summary"])
                self.assertTrue(any("[mock]" in line for line in st["log"]))
                with urllib.request.urlopen(f"http://{host}:{port}/doc.json") as r:
                    self.assertEqual(json.loads(r.read())["summary"], side["summary"])
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2)

    def test_default_runner_uses_real_doc_result_fields(self):
        from unittest import mock
        from docgen.pipeline import DocResult, StageRecord
        from docgen.serve import _default_runner

        with tempfile.TemporaryDirectory() as d:
            out_json = Path(d) / "doc.json"
            out_json.write_text("{}", encoding="utf8")
            fake_res = DocResult(
                id="r1", dir=Path(d),
                stages=[StageRecord(name="map", status="ok", seconds=1.0, cost=0.0123)],
                seconds=1.0,
                outputs={"json": str(out_json)},
            )
            logs: list[str] = []

            async def fake_run_doc(*args, **kwargs):
                return fake_res

            with mock.patch("mapper.__main__.index_repo", return_value=(object(), {"b1", "b2"}, {"base": "a", "head": "b", "seconds": 0.2})), \
                 mock.patch("harness.GatewayClient", return_value=object()), \
                 mock.patch("docgen.pipeline.run_doc", side_effect=fake_run_doc):
                p, summary = _default_runner(d, "HEAD~1", "HEAD", True, Path(d), Path(d), logs.append)
            self.assertEqual(p, out_json)
            self.assertIn("$0.0123", summary)
            self.assertTrue(any("2 changed blocks" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
