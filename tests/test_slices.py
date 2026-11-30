"""Phase 24: which blocks to slice and the progressive reveal (slices/). Pure code: no model, no network.

Hand-built world: rows r1 (Orders) r2 (Refunds) r3 (Nightly), columns api and db, doc order r1/api r1/db r2/api r2/db r3/api r3/db.
The block ``dispatch`` (32 lines) is in r1/api (home) and r2/api:

    1-3    shared head            cells r1/api r2/api        4-15   ``if kind == 'card'`` arm   cell r1/api
    16-27  ``else`` arm           cell r2/api                28-32  shared tail                 cells r1/api r2/api
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_harness as th  # noqa: E402
import test_mapper as tm  # noqa: E402
from sections import SectionsConfig  # noqa: E402
from sections import inputs_from_run as sections_inputs  # noqa: E402
from sections import run_sections  # noqa: E402
from sections.syntax import Syntax, Tree, find_function  # noqa: E402
from slices import (BlockIn, Reveal, SlicesConfig, SlicesInput, attach_context, build_reveals, check_slices, inputs_from_run,  # noqa: E402
                    notes_of, run_slices, slice_id, valuation)
from slices.defuse import analyze  # noqa: E402

ORDER = ["r1/api", "r1/db", "r2/api", "r2/db", "r3/api", "r3/db"]
ROW_NAMES = {"r1": "Orders", "r2": "Refunds", "r3": "Nightly"}
CELL_ORDER = {c: i for i, c in enumerate(ORDER)}
CELL_INFO = {c: (c.split("/")[0], ROW_NAMES[c.split("/")[0]]) for c in ORDER}


def stmts(name: str, n: int, indent: str) -> str:
    return "".join(f"{indent}{name}_{i}(ctx)\n" for i in range(n))


DISPATCH = ("def dispatch(kind, payload):\n    ctx = build(payload)\n    check(ctx)\n    if kind == 'card':\n" + stmts("charge", 11, "        ") +
            "    else:\n" + stmts("refund", 11, "        ") + stmts("finish", 5, "    "))


def sec(start: int, end: int, cells, cond: str | None = None, column: str = "api", method: str = "level1", all_rows: bool | None = None) -> dict:
    cells = list(cells)
    rows = list(dict.fromkeys(c.split("/")[0] for c in cells))
    d = {"start": start, "end": end, "rows": rows, "all_rows": (len(rows) == 2) if all_rows is None else all_rows, "column": column, "cells": cells,
         "method": method, "evidence": f"evidence {start}-{end}"}
    if cond:
        d["condition"] = cond
    return d


SHARED = ["r1/api", "r2/api"]
DISPATCH_SECTIONS = [sec(1, 3, SHARED), sec(4, 15, ["r1/api"], "if kind == 'card'"), sec(16, 27, ["r2/api"], "else"), sec(28, 32, SHARED)]


def block(text: str = DISPATCH, sections=None, name: str = "dispatch", file: str = "src/d.py", home: str = "r1/api", cells=tuple(SHARED), status: str = "context",
          changed_lines=None, llm_calls: int = 0, kept_whole=None, column: str = "api") -> BlockIn:
    n = len(text.splitlines())
    return BlockIn(f"{file}::{name}", file, 1, n, home, tuple(cells), column, name, list(DISPATCH_SECTIONS if sections is None else sections), status,
                   changed_lines, llm_calls, kept_whole)


def world(blocks: list[BlockIn], files: dict[str, str] | None = None) -> SlicesInput:
    texts = files if files is not None else {b.file: DISPATCH for b in blocks}
    return SlicesInput({b.id: b for b in blocks}, CELL_ORDER, CELL_INFO, texts.get, {"api": "API", "db": "Database"})


def run(blocks, files=None, **cfg):
    return run_slices(world(blocks, files), SlicesConfig(**cfg))


def only(res):
    return next(iter(res.blocks.values()))


class Dispatcher(unittest.TestCase):
    def setUp(self):
        self.b = block()
        self.res = run([self.b])
        self.o = only(self.res)

    def test_the_dispatcher_is_sliced_into_shared_plus_r1_and_r2(self):
        self.assertEqual(self.o.decision, "sliced")
        self.assertEqual([(r.start, r.end, r.cell) for r in self.o.reveals], [(1, 15, "r1/api"), (16, 27, "r2/api"), (28, 32, "r1/api")])
        self.assertEqual(self.o.lines_outside_home, 12)
        self.assertEqual(self.o.value, 12)
        self.assertEqual(self.o.rank, 1)
        self.assertEqual([r.needed_in for r in self.o.reveals], [("r1/api", "r2/api"), ("r2/api",), ("r1/api", "r2/api")])
        self.assertEqual([r.merged_small for r in self.o.reveals], [False, False, False])
        self.assertEqual(len(self.o.reveals[0].sections), 2)                          # the shared head and the r1 arm became one reveal

    def test_each_cell_shows_its_new_sections_expanded_and_the_earlier_ones_as_links(self):
        v = self.o.views
        self.assertEqual([(e["kind"], e["start"], e["end"]) for e in v["r1/api"]], [("expanded", 1, 15), ("expanded", 28, 32)])
        self.assertEqual([(e["kind"], e["start"], e["end"]) for e in v["r2/api"]], [("link", 1, 15), ("expanded", 16, 27), ("link", 28, 32)])
        self.assertEqual(v["r2/api"][0]["text"], "…lines 1-15 (if kind == 'card'), see §r1.dispatch")
        self.assertEqual(v["r2/api"][2]["text"], "…lines 28-32, see §r1.dispatch")
        self.assertEqual(v["r2/api"][0]["revealed_in"], "r1/api")
        self.assertFalse(any(e["forward"] for e in v["r2/api"] if e["kind"] == "link"))
        self.assertEqual(set(v), {"r1/api", "r2/api"})

    def test_context_lines_are_the_definitions_from_other_cells_and_are_not_owned(self):
        r1, r2, r3 = self.o.reveals
        self.assertEqual(r1.context, [])
        self.assertEqual(r2.context, [{"start": 2, "end": 2, "names": ["ctx"], "from": r1.id, "from_cell": "r1/api"}])   # ctx = build(payload), shown greyed
        self.assertEqual(r3.context, [])                                                  # its definition is in a reveal of the same cell: shown anyway
        self.assertEqual(self.o.views["r2/api"][1]["context"], r2.context)
        self.assertFalse(any(r2.start <= c["start"] <= r2.end for c in r2.context))        # context lines lie outside the reveal: nobody owns them twice

    def test_parameters_are_definitions_too(self):
        text = DISPATCH.replace("refund_0(ctx)", "refund_0(payload)")
        o = only(run([block(text)], {"src/d.py": text}))
        self.assertEqual([(c["start"], c["end"], c["names"]) for c in o.reveals[1].context], [(1, 1, ["payload"]), (2, 2, ["ctx"])])

    def test_ids_are_the_block_plus_a_hash_of_the_line_range_and_stable(self):
        o2 = only(run([block()]))
        self.assertEqual([r.id for r in self.o.reveals], [r.id for r in o2.reveals])
        self.assertEqual(self.o.reveals[0].id, slice_id(self.b.id, 1, 15))
        self.assertTrue(self.o.reveals[0].id.startswith("src/d.py::dispatch#"))
        self.assertEqual(len({r.id for r in self.o.reveals}), 3)
        self.assertNotEqual(slice_id("a::b", 1, 5), slice_id("a::b", 1, 6))
        self.assertNotEqual(slice_id("a::b", 1, 5), slice_id("a::c", 1, 5))

    def test_every_line_is_owned_exactly_once(self):
        owned = sorted(ln for r in self.o.reveals for ln in range(r.start, r.end + 1))
        self.assertEqual(owned, list(range(1, 33)))

    def test_a_third_flow_in_another_column_is_revealed_in_that_cell(self):
        secs = [sec(1, 10, SHARED), sec(11, 20, ["r1/db", "r2/db"], column="db"), sec(21, 30, SHARED)]
        text = "def f(x):\n" + stmts("a", 29, "    ")
        b = block(text, secs)
        o = only(run([b], {b.file: text}))
        self.assertEqual(o.decision, "sliced")
        self.assertEqual([(r.start, r.end, r.cell) for r in o.reveals], [(1, 10, "r1/api"), (11, 20, "r1/db"), (21, 30, "r1/api")])
        self.assertIn("r1/db", o.views)                                                   # the block now also appears in a cell it was not placed in
        self.assertEqual([(e["kind"], e["start"]) for e in o.views["r2/db"]], [("link", 11)])
        self.assertEqual(o.value, 10)


def small_block(arm: int = 6, total: int = 20, **kw) -> BlockIn:
    text = "def f(ctx):\n" + stmts("a", total - 1, "    ")
    secs = [sec(1, total - arm, SHARED), sec(total - arm + 1, total, ["r2/api"], "else")]
    return block(text, secs, name="small", file="src/s.py", **kw)


class Decision(unittest.TestCase):
    small = staticmethod(small_block)

    def test_a_block_with_a_small_value_is_annotated_with_a_note_per_section(self):
        b = self.small()
        o = only(run([b], {b.file: "def f(ctx):\n" + stmts("a", 19, "    ")}))
        self.assertEqual((o.decision, o.reason_code, o.value), ("annotated", "small_value", 6))
        self.assertEqual(o.reveals, [])
        self.assertEqual(o.annotation["home"], "r1/api")
        self.assertEqual([n["text"] for n in o.annotation["notes"]], ["lines 15-20 run only for the Refunds flow → §r2.small"])
        self.assertEqual(o.annotation["references"], [{"cell": "r2/api", "notes": ["lines 15-20 run only for the Refunds flow → §r2.small"]}])

    def test_a_block_whose_value_is_a_small_share_of_it_is_annotated(self):
        text = "def f(ctx):\n" + stmts("a", 99, "    ")
        b = block(text, [sec(1, 88, SHARED), sec(89, 100, ["r2/api"])], name="long", file="src/l.py")
        o = only(run([b], {b.file: text}))
        self.assertEqual((o.decision, o.reason_code, o.lines_outside_home), ("annotated", "small_share", 12))
        self.assertIn("below 20%", o.reason)

    def test_changed_lines_count_twice_and_can_lift_a_block_over_the_threshold(self):
        b = self.small(status="changed", changed_lines=frozenset({16, 17, 18, 5}))      # 3 of the 6 outside lines changed (line 5 is shared)
        self.assertEqual(valuation(b, world([b], {b.file: ""}))[0], 9)
        b = self.small(status="changed", changed_lines=None)                            # unknown: every line of a changed block is a changed line
        self.assertEqual(valuation(b, world([b], {b.file: ""})), (12, 6))
        text = "def f(ctx):\n" + stmts("a", 19, "    ")
        self.assertEqual(only(run([b], {b.file: text})).decision, "sliced")              # 12 >= 10 and >= 20% of 20

    def test_phase_23_keeping_a_block_whole_is_kept(self):
        b = self.small(kept_whole="short block")
        o = only(run([b], {b.file: ""}))
        self.assertEqual((o.decision, o.reason_code), ("annotated", "kept_whole"))
        self.assertIn("short block", o.reason)

    def test_thresholds_are_config(self):
        b = self.small()
        text = "def f(ctx):\n" + stmts("a", 19, "    ")
        o = only(run([b], {b.file: text}, min_value=5))
        self.assertEqual(o.decision, "sliced")

    def test_over_budget_blocks_are_annotated_in_rank_order(self):
        a = block(file="src/a.py", name="a")                                          # value 12, cost 1: 12
        b = block(file="src/b.py", name="b", status="changed")                        # every line changed: value 24, cost 1: 24
        c = block(file="src/c.py", name="c", llm_calls=2)                             # value 12, cost 3: 4
        res = run([a, b, c], budget=2.0)
        out = {o.block.split("::")[1]: o for o in res.blocks.values()}
        self.assertEqual({k: o.rank for k, o in out.items()}, {"b": 1, "a": 2, "c": 3})
        self.assertEqual({k: o.decision for k, o in out.items()}, {"b": "sliced", "a": "sliced", "c": "annotated"})
        self.assertEqual(out["c"].reason_code, "over_budget")
        self.assertEqual(res.stats["cost_spent"], 2.0)
        res = run([a, b, c], budget=1.0)
        out = {o.block.split("::")[1]: o for o in res.blocks.values()}
        self.assertEqual({k: o.decision for k, o in out.items()}, {"b": "sliced", "a": "annotated", "c": "annotated"})
        self.assertEqual({k: o.reason_code for k, o in out.items() if o.decision == "annotated"}, {"a": "over_budget", "c": "over_budget"})
        self.assertIn("(1 of 1 spent)", out["a"].reason)

    def test_the_budget_stops_at_the_first_block_that_does_not_fit(self):
        a = block(file="src/a.py", name="a", status="changed")                        # value 24, cost 3 (two model calls): 8
        b = block(file="src/b.py", name="b", llm_calls=0)                             # value 12, cost 1: 12 -> ranked first
        a.llm_calls = 2
        res = run([a, b], budget=2.0)
        out = {o.block.split("::")[1]: o for o in res.blocks.values()}
        self.assertEqual((out["b"].rank, out["b"].decision), (1, "sliced"))
        self.assertEqual((out["a"].rank, out["a"].reason_code), (2, "over_budget"))

    def test_no_budget_means_every_candidate_is_sliced(self):
        res = run([block(file="src/a.py", name="a"), block(file="src/b.py", name="b", llm_calls=5)])
        self.assertEqual(res.stats["sliced"], 2)
        self.assertEqual(res.stats["cost_spent"], 7.0)

    def test_a_block_that_fails_to_build_costs_nothing(self):
        bad = block(file="src/bad.py", name="bad", home="r1/api", sections=[sec(1, 32, ["r2/api"])])         # one reveal only
        good = block(file="src/g.py", name="good")
        res = run([bad, good], budget=1.0)
        out = {o.block.split("::")[1]: o for o in res.blocks.values()}
        self.assertEqual((out["bad"].reason_code, out["bad"].decision), ("unsliceable", "annotated"))
        self.assertIn("one reveal only", out["bad"].reason)
        self.assertEqual(out["good"].decision, "sliced")                                  # the budget was still there for it


class Building(unittest.TestCase):
    def test_a_reveal_under_five_lines_joins_the_previous_one_and_keeps_its_cell(self):
        text = DISPATCH.replace(stmts("finish", 5, "    "), "    return ctx\n")             # a one-line shared tail
        secs = DISPATCH_SECTIONS[:3] + [sec(28, 28, SHARED)]
        b = block(text, secs)
        o = only(run([b], {b.file: text}))
        self.assertEqual([(r.start, r.end, r.cell, r.merged_small) for r in o.reveals], [(1, 15, "r1/api", False), (16, 28, "r2/api", True)])
        self.assertEqual(o.reveals[1].needed_in, ("r1/api", "r2/api"))
        links = [e for e in o.views["r1/api"] if e["kind"] == "link"]
        self.assertEqual([(e["start"], e["end"], e["forward"]) for e in links], [(16, 28, True)])      # r1 needs it, r2 (later) reveals it: flagged

    def test_a_small_first_reveal_joins_the_next_one(self):
        text = "def f(ctx):\n" + stmts("a", 29, "    ")
        secs = [sec(1, 3, SHARED), sec(4, 15, ["r2/api"]), sec(16, 30, ["r1/api"])]
        b = block(text, secs)
        reveals, why = build_reveals(b, world([b], {b.file: text}), SlicesConfig())
        self.assertEqual([(r.start, r.end, r.cell, r.merged_small) for r in reveals], [(1, 15, "r2/api", True), (16, 30, "r1/api", False)])

    def test_adjacent_sections_with_the_same_first_cell_merge(self):
        text = "def f(ctx):\n" + stmts("a", 29, "    ")
        secs = [sec(1, 10, ["r1/api", "r2/api"]), sec(11, 20, ["r1/api"]), sec(21, 30, ["r2/api"])]
        b = block(text, secs)
        reveals, _ = build_reveals(b, world([b], {b.file: text}), SlicesConfig())
        self.assertEqual([(r.start, r.end, r.cell) for r in reveals], [(1, 20, "r1/api"), (21, 30, "r2/api")])
        self.assertEqual([s["start"] for s in reveals[0].sections], [1, 11])

    def test_more_than_four_reveals_is_annotated_unless_the_limit_is_raised(self):
        text = "def f(ctx):\n" + stmts("a", 35, "    ")
        secs = [sec(1 + 6 * i, 6 + 6 * i, ["r1/api"] if i % 2 == 0 else ["r2/api"]) for i in range(6)]
        b = block(text, secs)
        o = only(run([b], {b.file: text}))
        self.assertEqual((o.decision, o.reason_code), ("annotated", "unsliceable"))
        self.assertIn("6 reveals, more than the limit of 4", o.reason)
        self.assertEqual([n["text"] for n in o.annotation["notes"]][:2], ["lines 1-6 run only for the Orders flow", "lines 7-12 run only for the Refunds flow → §r2.dispatch"])
        self.assertEqual(only(run([b], {b.file: text}, max_reveals=6)).decision, "sliced")

    def test_small_reveals_are_absorbed_before_the_limit_is_applied(self):
        text = "def f(ctx):\n" + stmts("a", 35, "    ")
        secs = [sec(1, 6, ["r1/api"]), sec(7, 12, ["r2/api"]), sec(13, 14, ["r1/api"]), sec(15, 20, ["r2/api"]), sec(21, 26, ["r1/api"]),
                sec(27, 28, ["r2/api"]), sec(29, 36, ["r1/api"])]
        b = block(text, secs)
        reveals, _ = build_reveals(b, world([b], {b.file: text}), SlicesConfig())
        self.assertEqual([(r.start, r.end, r.cell) for r in reveals], [(1, 6, "r1/api"), (7, 20, "r2/api"), (21, 36, "r1/api")])      # 13-14 and 27-28 were absorbed


class Checks(unittest.TestCase):
    def reveal(self, start, end, cell="r1/api") -> Reveal:
        return Reveal(slice_id("b", start, end), start, end, cell, (cell,), [])

    def test_the_lossless_check_catches_overlaps_gaps_and_lines_outside_the_block(self):
        b = block()
        ok = [self.reveal(1, 15), self.reveal(16, 32)]
        self.assertEqual(check_slices(b, ok, [], CELL_ORDER), [])
        overlap = [self.reveal(1, 16), self.reveal(16, 32)]
        self.assertEqual(check_slices(b, overlap, [], CELL_ORDER), ["lines owned more than once: 16"])
        gap = [self.reveal(1, 10), self.reveal(14, 32)]
        self.assertEqual(check_slices(b, gap, [], CELL_ORDER), ["lines owned by no reveal: 11-13"])
        short = [self.reveal(1, 30)]
        self.assertEqual(check_slices(b, short, [], CELL_ORDER), ["lines owned by no reveal: 31-32"])
        beyond = [self.reveal(1, 15), self.reveal(16, 40)]
        self.assertEqual(check_slices(b, beyond, [], CELL_ORDER), ["lines outside the block: 33-40"])

    def test_a_reveal_must_be_in_an_hld_cell(self):
        b = block()
        errs = check_slices(b, [self.reveal(1, 15), self.reveal(16, 32, "r9/api")], [], CELL_ORDER)
        self.assertEqual(errs, ["reveal 16-32 is in r9/api, which is not a cell of the HLD"])
        o = only(run([block(sections=[sec(1, 15, SHARED), sec(16, 32, ["r9/api"])])]))
        self.assertEqual((o.decision, o.reason_code), ("annotated", "unsliceable"))
        self.assertIn("not a cell of the HLD", o.reason)

    def test_the_sections_of_phase_23_not_tiling_the_block_fall_back_to_annotation(self):
        o = only(run([block(sections=[sec(1, 15, SHARED), sec(18, 32, ["r2/api"])])]))
        self.assertEqual(o.decision, "annotated")
        self.assertIn("lines owned by no reveal: 16-17", o.reason)
        o = only(run([block(sections=[sec(1, 20, SHARED), sec(16, 32, ["r2/api"])])]))
        self.assertIn("lines owned more than once: 16-20", o.reason)

    def test_a_reveal_that_depends_on_a_later_one_in_doc_order_falls_back_to_annotation(self):
        text = DISPATCH.replace("refund_0(ctx)", "result = refund_0(ctx)").replace("finish_0(ctx)", "finish_0(result)")
        b = block(text)
        o = only(run([b], {b.file: text}))
        self.assertEqual((o.decision, o.reason_code), ("annotated", "unsliceable"))
        self.assertIn("reveal 28-32 (r1/api) uses 'result' defined in 16-27, which is revealed later in r2/api", o.reason)
        self.assertEqual(o.reveals, [])
        self.assertEqual([n["text"] for n in o.annotation["notes"]], ["lines 4-15 run only for the Orders flow", "lines 16-27 run only for the Refunds flow → §r2.dispatch"])

    def test_a_dependency_on_an_earlier_cell_is_fine_and_the_same_text_with_the_use_moved_passes(self):
        text = DISPATCH.replace("charge_0(ctx)", "result = charge_0(ctx)").replace("refund_0(ctx)", "refund_0(result)")
        b = block(text)
        o = only(run([b], {b.file: text}))
        self.assertEqual(o.decision, "sliced")                                              # r2 uses what r1 defined: r1 comes first
        names = [(c["start"], c["names"]) for c in o.reveals[1].context]
        self.assertEqual(names, [(2, ["ctx"]), (5, ["result"])])

    def test_an_unparsed_file_has_no_def_use_and_the_block_is_annotated(self):
        b = block(file="src/d.rs")
        o = only(run([b], {b.file: DISPATCH}))
        self.assertEqual((o.decision, o.reason_code), ("annotated", "unsliceable"))
        self.assertIn("no def-use analysis", o.reason)


class Annotations(unittest.TestCase):
    def test_a_column_note_and_shared_sections_without_one(self):
        text = "def f(x):\n" + stmts("a", 19, "    ")
        secs = [sec(1, 10, SHARED), sec(11, 14, ["r1/db", "r2/db"], column="db"), sec(15, 20, SHARED)]
        b = block(text, secs, name="svc")
        notes = notes_of(b, world([b], {b.file: text}))
        self.assertEqual([n["text"] for n in notes], ["lines 11-14 belong to the Database column → §r1.svc"])
        o = only(run([b], {b.file: text}))
        self.assertEqual(o.decision, "annotated")                                          # value 4: too small
        self.assertEqual([r["cell"] for r in o.annotation["references"]], ["r1/db", "r2/api", "r2/db"])
        self.assertEqual(o.annotation["references"][1], {"cell": "r2/api", "notes": []})
        self.assertEqual(o.annotation["references"][0]["notes"], ["lines 11-14 belong to the Database column → §r1.svc"])

    def test_a_note_for_a_section_that_runs_only_for_the_home_flow_has_no_link(self):
        text = "def f(x):\n" + stmts("a", 19, "    ")
        b = block(text, [sec(1, 10, SHARED), sec(11, 14, ["r1/api"]), sec(15, 20, SHARED)])
        self.assertEqual([n["text"] for n in notes_of(b, world([b], {b.file: text}))], ["lines 11-14 run only for the Orders flow"])

    def test_several_flows_and_one_line_sections(self):
        cells = ("r1/api", "r2/api", "r3/api")
        text = "def f(x):\n" + stmts("a", 19, "    ")
        secs = [sec(1, 10, cells, all_rows=True), sec(11, 11, ["r2/api", "r3/api"]), sec(12, 20, cells, all_rows=True)]
        b = block(text, secs, cells=cells)
        self.assertEqual([n["text"] for n in notes_of(b, world([b], {b.file: text}))], ["line 11 run only for the Refunds and Nightly flows → §r2.dispatch"])

    def test_adjacent_sections_with_the_same_cells_share_one_note(self):
        text = "def f(x):\n" + stmts("a", 19, "    ")
        b = block(text, [sec(1, 10, SHARED), sec(11, 14, ["r2/api"]), sec(15, 17, ["r2/api"]), sec(18, 20, SHARED)])
        self.assertEqual([(n["start"], n["end"]) for n in notes_of(b, world([b], {b.file: text}))], [(11, 17)])


class Defuse(unittest.TestCase):
    def du(self, src: str, name="a.py"):
        t = Tree(src, name)
        return analyze(t, find_function(t, 1, len(src.splitlines())))

    def test_python_definitions_uses_and_the_reaching_definition(self):
        du = self.du("def f(a, b=2, *args, c=3, **kw):\n    import os\n    total = a + b\n    for i, (j, k) in items:\n        total += i\n"
                     "    with open(p) as fh:\n        data = fh.read()\n    try:\n        pass\n    except E as e:\n        r = e\n    obj.x = total\n    return [q for q in r]\n")
        names = {d.name for d in du.defs}
        self.assertTrue({"a", "b", "args", "c", "kw", "os", "total", "i", "j", "k", "fh", "data", "e", "r", "q"} <= names)
        self.assertEqual(du.reaching("total", 12).line, 5)                                   # total += i
        self.assertEqual(du.reaching("a", 3).line, 1)                                       # the parameter
        self.assertIsNone(du.reaching("items", 4))                                           # not defined in the function
        self.assertNotIn(("x", 12), du.uses)                                                 # an attribute name is not a use
        self.assertIn(("total", 5), du.uses)                                                 # += reads as well
        self.assertIsNone(du.reaching("data", 7))                                            # the definition is on the same line: not "preceding"

    def test_javascript_declarations_patterns_and_catch(self):
        du = self.du("function f(a, {b, c: d}, e = 1, ...rest) {\n  const x = a + b, [y, z] = e;\n  let w; w = x;\n  for (const k of rest) { w += k; }\n"
                     "  try {} catch (err) { w = err; }\n  return d.m(x).p + z;\n}\n", "a.js")
        names = {d.name for d in du.defs}
        self.assertTrue({"a", "b", "d", "e", "rest", "x", "y", "z", "w", "k", "err"} <= names)
        self.assertNotIn("c", names)
        self.assertEqual(du.reaching("x", 6).first, 2)
        self.assertEqual(du.reaching("w", 6).line, 5)
        self.assertNotIn(("m", 6), du.uses)

    def test_a_multi_line_definition_is_one_statement_and_is_cut_in_the_context(self):
        text = "def f(a):\n    ctx = build(\n        a,\n        1,\n        2,\n        3,\n        4,\n        5,\n    )\n" + stmts("x", 20, "    ")
        b = block(text, [sec(1, 12, ["r1/api"]), sec(13, 29, ["r2/api"])], file="src/m.py")
        reveals, _ = build_reveals(b, world([b], {b.file: text}), SlicesConfig())
        deps, why = attach_context(b, reveals, Syntax({b.file: text}.get), SlicesConfig(context_max_lines=3))
        self.assertIsNone(why)
        self.assertEqual([(c["start"], c["end"]) for c in reveals[1].context], [(2, 4)])      # the statement is lines 2-8: cut to 3


class Outputs(unittest.TestCase):
    def test_slices_json_annotations_json_and_the_report_are_written_and_deterministic(self):
        blocks = [block(file="src/a.py", name="a"), small_block()]
        files = {"src/a.py": DISPATCH, "src/s.py": "def f(ctx):\n" + stmts("a", 19, "    ")}
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            r1 = run_slices(world(blocks, files), SlicesConfig(), out_dir=d)
            run_slices(world(blocks, files), SlicesConfig(), out_dir=e)
            for f in ("slices.json", "annotations.json", "slices_report.txt"):
                self.assertEqual((Path(d) / f).read_text(), (Path(e) / f).read_text())
            s = json.loads((Path(d) / "slices.json").read_text())
            self.assertEqual(s["version"], 1)
            self.assertEqual(s["stats"]["sliced"], 1)
            self.assertEqual(s["stats"]["annotated_by"], {"small_value": 1})
            b = s["blocks"][0]
            self.assertEqual(set(b), {"block", "file", "start", "end", "home", "cells", "value", "lines_outside_home", "cost", "rank", "reveals", "cells_view"})
            self.assertEqual(set(b["reveals"][1]), {"id", "start", "end", "lines", "cell", "needed_in", "merged_small", "sections", "context"})
            self.assertEqual(b["reveals"][1]["context"][0]["names"], ["ctx"])
            a = json.loads((Path(d) / "annotations.json").read_text())
            self.assertEqual([x["block"] for x in a["blocks"]], ["src/s.py::small"])
            self.assertEqual(set(a["blocks"][0]), {"block", "file", "start", "end", "home", "cells", "value", "lines_outside_home", "cost", "rank", "reason_code",
                                                   "reason", "home", "notes", "references"})
            self.assertTrue((Path(d) / "slices_report.txt").read_text().startswith("slices: 2 multi-cell blocks: 1 sliced (3 reveals, cost 1), 1 annotated small_value 1"))
            self.assertEqual(r1.stats["lines_revealed_outside_home"], 12)


class Phase20(unittest.TestCase):
    """The loader on a real run: the one changed block is put in two cells by hand, phase 23 runs on it, then phase 24 reads sections.json."""

    @classmethod
    def setUpClass(cls):
        cls.w = tm.World()
        cls.changed = "api/v1/orders.py::get_order"
        cls.res = cls.w.run(changed={cls.changed})
        cls.repo = th.setup_repo()["ctx"]
        cls.tmp = Path(tempfile.mkdtemp(prefix="slices-test-"))
        rows_json = json.loads((cls.res.dir / "rows/final_rows/rows.json").read_text())["rows"]
        traces = json.loads((cls.res.dir / "rows/final_rows/traces.json").read_text())["rows"]
        first = sorted(r for r, bs in traces.items() if cls.changed in bs)[0]
        cls.rows = [first] + [r["id"] for r in rows_json if r["id"] != first][:1]
        cells = [{"id": f"{r}/shop", "row": r, "column": "shop", "row_name": r.title(), "column_name": "Shop", "blocks": [{"block": cls.changed, "home": i == 0}]}
                 for i, r in enumerate(cls.rows)]
        (cls.tmp / "cells.json").write_text(json.dumps({"cells": cells}))
        (cls.tmp / "changed.json").write_text(json.dumps({"blocks": [{"id": cls.changed, "new_id": cls.changed, "status": "modified"}]}))
        import asyncio
        sinp = sections_inputs(cls.res.dir, cls.tmp, cls.repo, SectionsConfig(), cls.tmp / "cells.json")
        asyncio.run(run_sections(None, sinp, SectionsConfig(use_llm=False), out_dir=cls.tmp))

    def test_the_loader_reads_the_cells_and_sections_of_phase_22_and_23(self):
        inp = inputs_from_run(self.tmp, self.tmp, self.repo)
        self.assertEqual(list(inp.blocks), [self.changed])
        b = inp.blocks[self.changed]
        self.assertEqual((b.home, b.cells, b.status, b.column), (f"{self.rows[0]}/shop", tuple(f"{r}/shop" for r in self.rows), "changed", "shop"))
        self.assertEqual(inp.cell_order, {f"{r}/shop": i for i, r in enumerate(self.rows)})
        self.assertEqual(inp.cell_info[f"{self.rows[1]}/shop"], (self.rows[1], self.rows[1].title()))
        self.assertIsNotNone(b.kept_whole)                                                   # phase 23 kept this short block whole
        self.assertTrue(inp.text(b.file))
        self.assertEqual(b.name, "get_order")

    def test_the_whole_phase_on_the_real_inputs(self):
        inp = inputs_from_run(self.tmp, self.tmp, self.repo)
        res = run_slices(inp, SlicesConfig(), out_dir=self.tmp)
        o = res.blocks[self.changed]
        self.assertEqual((o.decision, o.reason_code), ("annotated", "kept_whole"))
        a = json.loads((self.tmp / "annotations.json").read_text())["blocks"][0]
        self.assertEqual(a["notes"], [])
        self.assertEqual([r["cell"] for r in a["references"]], [f"{self.rows[1]}/shop"])


if __name__ == "__main__":
    unittest.main()
