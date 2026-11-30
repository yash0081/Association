"""Phase 23: section labeling of multi-cell blocks (sections/), with the mock client. No network, no real model.

Hand-built blocks: a ``dispatch`` function in ``src/d.py`` called by three row-specific callers in ``src/c.py``, with rows r1 r2 r3 in the column ``api``;
a second column ``db`` whose fingerprint is ``sqlalchemy``. The doc has the cells ``<row>/api`` and ``<row>/db``.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_changes as tch  # noqa: E402
import test_harness as th  # noqa: E402
import test_mapper as tm  # noqa: E402
from harness import Budget, MockLLM, Reply  # noqa: E402
from sections import (BlockCtx, BlockMeta, Caller, Ref, SectionsConfig, SectionsInput, block_facts, column_fingerprints, finalize,  # noqa: E402
                      inputs_from_run, label_block, run_sections, skip_reason)
from sections.cond import TypeVal, const_of, evaluate, to_python  # noqa: E402
from sections.label import line_cuts  # noqa: E402
from sections.llm import ANSWER_SCHEMA, check_answer, value_of  # noqa: E402
from sections.load import changed_lines_by_file, multi_cell_blocks  # noqa: E402
from sections.prompts import section_labeler_prompt  # noqa: E402
from sections.syntax import Syntax  # noqa: E402

ROWS = ("r1", "r2", "r3")
DB_THINGS = ("ext:sqlalchemy.orm.Session.execute", "lib:sqlalchemy")
CFG = SectionsConfig()
CLASSES = {"Card": (frozenset(), True), "Wire": (frozenset(), True), "Visa": (frozenset({"Card"}), True), "Open": (frozenset(), False)}


def pad(n: int, indent: str = "        ") -> str:
    return "".join(f"{indent}step_{i}()\n" for i in range(n))


DISPATCH = (
    "def dispatch(kind, payload):\n"                      # 1
    "    log(payload)\n"                                   # 2
    "    if kind == 'card':\n"                             # 3
    "        charge_card(payload)\n"                       # 4
    + pad(4) +                                             # 5-8
    "    elif kind == 'bank':\n"                           # 9
    "        charge_bank(payload)\n"                       # 10
    + pad(4) +                                             # 11-14
    "    else:\n"                                          # 15
    "        charge_wire(payload)\n"                       # 16
    + pad(4) +                                             # 17-20
    "    return payload\n"                                 # 21
)

CALLERS = (
    "def card_flow(x):\n"                                  # 1
    "    return dispatch('card', x)\n"                     # 2
    "def bank_flow(x):\n"                                  # 3
    "    return dispatch('bank', x)\n"                     # 4
    "def wire_flow(x):\n"                                  # 5
    "    return dispatch(kind='wire', payload=x)\n"        # 6
)


def meta(file: str, name: str, start: int, end: int, kind: str = "function") -> BlockMeta:
    return BlockMeta(f"{file}::{name}", file, name, kind, start, end)


def ctx_for(text: str, name: str = "dispatch", file: str = "src/d.py", rows=ROWS, column: str = "api", refs=(), callers=(), status: str = "changed",
            changed_lines=None, kind: str = "function") -> BlockCtx:
    n = len(text.splitlines())
    bid = f"{file}::{name}"
    return BlockCtx(bid, file, 1, n, name, kind, column, tuple(rows), tuple(f"{r}/{column}" for r in rows), f"{rows[0]}/{column}", status, tuple(refs),
                    tuple(callers), changed_lines)


def world(blocks: list[BlockCtx], files: dict[str, str], row_blocks=None, fingerprints=None, metas=None, **kw) -> SectionsInput:
    cells = frozenset(f"{r}/{c}" for r in ROWS for c in ("api", "db"))
    return SectionsInput({b.id: b for b in blocks}, files.get, row_blocks if row_blocks is not None else {}, fingerprints or {}, cells,
                         {m.id: m for m in (metas or [])}, {r: (f"flow {r}", f"the {r} flow") for r in ROWS}, **kw)


def dispatch_world(**kw) -> SectionsInput:
    callers = (Caller("src/c.py::card_flow", "src/c.py", 2), Caller("src/c.py::bank_flow", "src/c.py", 4), Caller("src/c.py::wire_flow", "src/c.py", 6))
    ctx = ctx_for(DISPATCH, callers=callers, **kw)
    rb = {"r1": {ctx.id, "src/c.py::card_flow"}, "r2": {ctx.id, "src/c.py::bank_flow"}, "r3": {ctx.id, "src/c.py::wire_flow"}}
    return world([ctx], {"src/d.py": DISPATCH, "src/c.py": CALLERS}, rb)


def labels(inp: SectionsInput, bid: str | None = None, cfg: SectionsConfig = CFG):
    ctx = inp.blocks[bid] if bid else next(iter(inp.blocks.values()))
    syn = Syntax(inp.text)
    f = block_facts(ctx, inp, syn)
    secs, n = label_block(f, inp, syn, cfg)
    return f, secs, n


def rows_at(secs, line: int):
    s = next(s for s in secs if s.start <= line <= s.end)
    return None if s.rows is None else sorted(s.rows)


def run(inp: SectionsInput, llm=None, cfg: SectionsConfig | None = None, **kw):
    return asyncio.run(run_sections(llm, inp, cfg or SectionsConfig(use_llm=llm is not None), **kw))


def say(*items) -> Reply:
    return Reply(content=json.dumps([{"range": r, "rows": rows, "reason": why} for r, rows, why in items]))


class Mock:
    """A mock labeler: ``responder(text) -> Reply`` gets the last user / tool message of the conversation."""

    def __init__(self, script):
        self.asked: list[list[dict]] = []
        self.script = list(script)
        self.llm = MockLLM(responder=self._respond, cfg=th.CFG)

    def _respond(self, req):
        self.asked.append(req.messages)
        return self.script.pop(0) if self.script else say()


class Dispatcher(unittest.TestCase):
    """A dispatcher with constant arguments: every arm is labeled with the rows whose callers pass the matching constant."""

    def test_arms_get_the_rows_whose_callers_pass_the_matching_constant(self):
        f, secs, n = labels(dispatch_world())
        self.assertEqual(rows_at(secs, 2), ["r1", "r2", "r3"])                       # before the branch: shared
        self.assertEqual(rows_at(secs, 5), ["r1"])
        self.assertEqual(rows_at(secs, 10), ["r2"])
        self.assertEqual(rows_at(secs, 16), ["r3"])                                  # kind='wire' (keyword) reaches the else arm
        self.assertEqual(rows_at(secs, 21), ["r1", "r2", "r3"])                      # after it: shared again
        self.assertEqual({s.method for s in secs}, {"level1"})
        self.assertEqual([(s.start, s.end) for s in secs], [(1, 2), (3, 8), (9, 14), (15, 20), (21, 21)])
        self.assertIn("true for the arguments the callers of r1 pass", next(s for s in secs if s.start == 3).evidence)

    def test_the_sections_tile_the_block_exactly(self):
        f, secs, n = labels(dispatch_world())
        self.assertEqual(secs[0].start, 1)
        self.assertEqual(secs[-1].end, 21)
        self.assertTrue(all(a.end + 1 == b.start for a, b in zip(secs, secs[1:])))
        self.assertLessEqual(n, CFG.max_chunks)

    def test_a_condition_on_something_the_callers_do_not_pass_is_unknown_and_defaults_to_shared(self):
        text = DISPATCH.replace("kind == 'card'", "payload.fast").replace("kind == 'bank'", "payload.slow")
        inp = dispatch_world()
        inp.blocks[next(iter(inp.blocks))].callers = ()                              # (the same block, callers unknown)
        inp = world(list(inp.blocks.values()), {"src/d.py": text, "src/c.py": CALLERS}, inp.row_blocks)
        f, secs, _ = labels(inp)
        self.assertIsNone(rows_at(secs, 5))
        self.assertIsNone(rows_at(secs, 10))
        self.assertTrue(all(s.method == "unknown" for s in secs if s.rows is None))
        done = finalize(f, secs, inp)
        self.assertEqual({(s.method, tuple(sorted(s.rows))) for s in done if s.start >= 3 and s.end <= 20}, {("default", ROWS)})
        self.assertEqual([(s.start, s.end, s.method) for s in done], [(1, 2, "level1"), (3, 20, "default"), (21, 21, "level1")])

    def test_a_row_that_no_caller_reaches_leaves_the_arm_unknown_not_empty(self):
        inp = dispatch_world()
        inp.row_blocks["r1"] = {next(iter(inp.blocks))}                              # r1 has no caller inside its trace (a trigger)
        f, secs, _ = labels(inp)
        self.assertIsNone(rows_at(secs, 5))                                            # r1 may take any arm (nobody tells which): no arm is decided
        self.assertIsNone(rows_at(secs, 10))
        self.assertIn("not decided for r1", next(s for s in secs if s.start == 9).evidence)

    def test_typed_arguments_and_defaults(self):
        text = ("def pay(method, retries=3):\n    if isinstance(method, Card):\n        take()\n" + pad(8) +
                "    elif retries > 5:\n        loop()\n" + pad(8) + "    else:\n        other()\n" + pad(3))
        callers = (Caller("c.py::a", "c.py", 2), Caller("c.py::b", "c.py", 4))
        ctx = ctx_for(text, "pay", "p.py", rows=("r1", "r2"), callers=callers)
        files = {"p.py": text, "c.py": "def a():\n    pay(Card(1))\ndef b():\n    pay(Wire(1), retries=9)\n"}
        inp = world([ctx], files, {"r1": {ctx.id, "c.py::a"}, "r2": {ctx.id, "c.py::b"}}, classes=CLASSES)
        f, secs, _ = labels(inp)
        self.assertEqual(rows_at(secs, 3), ["r1"])                                     # Card(...) is a Card; Wire is not (its whole chain is known)
        self.assertEqual(rows_at(secs, 14), ["r2"])                                    # r1 took the first arm; for r2: retries=9 > 5
        self.assertEqual(rows_at(secs, 24), None)                                      # else: r1 -> no (first arm), r2 -> no (second arm): nobody reaches it

    def test_javascript_switch_with_fallthrough_and_a_default(self):
        text = ("function route(kind) {\n  switch (kind) {\n    case 'a':\n    case 'b':\n      one();\n" + pad(6, "      ") +
                "      break;\n    case 'c':\n      two();\n      break;\n    default:\n      three();\n  }\n}\n")
        callers = (Caller("c.js::x", "c.js", 1), Caller("c.js::y", "c.js", 2), Caller("c.js::z", "c.js", 3))
        ctx = ctx_for(text, "route", "r.js", callers=callers)
        files = {"r.js": text, "c.js": "function x() { route('b'); }\nfunction y() { route('c'); }\nfunction z() { route('q'); }\n"}
        inp = world([ctx], files, {"r1": {ctx.id, "c.js::x"}, "r2": {ctx.id, "c.js::y"}, "r3": {ctx.id, "c.js::z"}})
        f, secs, _ = labels(inp)
        self.assertEqual(rows_at(secs, 5), ["r1"])                                     # case 'a': / case 'b': share one arm
        self.assertEqual(rows_at(secs, 15), ["r2"])
        self.assertEqual(rows_at(secs, 18), ["r3"])                                    # default

    def test_a_one_line_if_else_is_not_split_into_arms(self):
        text = "function f(k) {\n  if (k) { a(); } else { b(); }\n" + pad(20, "  ") + "}\n"
        inp = world([ctx_for(text, "f", "f.js", rows=("r1", "r2"))], {"f.js": text})
        f, secs, _ = labels(inp)
        self.assertEqual({s.method for s in secs}, {"level1"})
        self.assertEqual(rows_at(secs, 2), ["r1", "r2"])


class ExclusiveCallees(unittest.TestCase):
    def build(self, rows_of_callees):
        text = ("def run(x):\n    setup()\n    if x.kind == 1:\n        only_r1(x)\n" + pad(8) + "    elif x.kind == 2:\n        only_r2(x)\n" + pad(8) +
                "    else:\n        generic(x)\n" + pad(6))
        refs = (Ref(4, "call", "src/k.py::only_r1", None, "only_r1"), Ref(14, "call", "src/k.py::only_r2", None, "only_r2"),
                Ref(24, "call", "src/k.py::generic", None, "generic"))
        ctx = ctx_for(text, "run", "src/r.py", refs=refs)
        rb = {"r1": {ctx.id, *rows_of_callees["only_r1"]}, "r2": {ctx.id}, "r3": {ctx.id}}
        rb["r1"] |= {"src/k.py::only_r1", "src/k.py::generic"}
        rb["r2"] |= {"src/k.py::only_r2", "src/k.py::generic"}
        rb["r3"] |= {"src/k.py::generic"}
        return world([ctx], {"src/r.py": text}, rb), text

    def test_an_arm_calling_an_exclusive_callee_gets_that_callees_rows(self):
        inp, _ = self.build({"only_r1": ()})
        f, secs, _ = labels(inp)
        self.assertEqual(rows_at(secs, 5), ["r1"])
        self.assertEqual(rows_at(secs, 15), ["r2"])
        self.assertEqual(f.exclusive[4][0], frozenset({"r1"}))
        self.assertIn("exclusive to r1", next(s for s in secs if s.start <= 4 <= s.end).evidence)

    def test_a_callee_every_row_reaches_is_not_exclusive(self):
        inp, _ = self.build({"only_r1": ()})
        f, secs, _ = labels(inp)
        self.assertNotIn(24, f.exclusive)                                              # generic: rows r1 r2 r3 = the block's rows (not a strict subset)
        self.assertIsNone(rows_at(secs, 25))                                           # so the else arm is undecided (no callers either)

    def test_a_callee_outside_the_blocks_rows_is_not_exclusive_either(self):
        inp, _ = self.build({"only_r1": ()})
        inp.row_blocks["r9"] = {"src/k.py::only_r1"}
        inp._rows_of = None
        f, _, _ = labels(inp)
        self.assertNotIn(4, f.exclusive)                                               # its rows {r1, r9} are not a subset of the block's rows

    def test_exclusive_evidence_wins_over_a_condition_that_cannot_be_evaluated(self):
        inp, _ = self.build({"only_r1": ()})
        f, secs, _ = labels(inp)
        self.assertEqual({s.method for s in secs if s.start <= 14}, {"level1"})


class Columns(unittest.TestCase):
    def build(self):
        lines = ["def save(order):"] + [f"    step_{i}()" for i in range(1, 29)]
        lines[4] = "    session.execute(order)"                                         # line 5: direct use of the db library
        lines[9] = "    db_save(order)"                                                 # line 10: a call to a db function
        text = "\n".join(lines) + "\n"
        refs = (Ref(5, "call", None, "sqlalchemy.orm.Session.execute", "execute", DB_THINGS),
                Ref(10, "call", "src/db.py::db_save", None, "db_save", ()), Ref(12, "call", "src/h.py::helper", None, "helper", ()))
        ctx = ctx_for(text, "save", "src/s.py", refs=refs)
        return world([ctx], {"src/s.py": text}, {r: {ctx.id} for r in ROWS}, {"db": frozenset(DB_THINGS)}), text

    def test_a_line_using_the_db_library_directly_moves_to_the_db_column_and_a_call_to_a_db_function_does_not(self):
        inp, _ = self.build()
        f, secs, _ = labels(inp)
        self.assertEqual(sorted(f.foreign), [5])
        self.assertNotIn(10, f.foreign)
        done = finalize(f, secs, inp)
        self.assertEqual([(s.start, s.end, s.column) for s in done], [(1, 4, None), (5, 5, "db"), (6, 29, None)])
        self.assertIn("uses ext:sqlalchemy.orm.Session.execute, lib:sqlalchemy (fingerprint of column db)", done[1].evidence)

    def test_the_cells_of_a_section_are_rows_x_column(self):
        inp, _ = self.build()
        r = run(inp)
        b = r.blocks[next(iter(inp.blocks))]
        self.assertEqual([(s["start"], s["end"], s["column"], s["cells"]) for s in b.sections],
                         [(1, 4, "api", ["r1/api", "r2/api", "r3/api"]), (5, 5, "db", ["r1/db", "r2/db", "r3/db"]),
                          (6, 29, "api", ["r1/api", "r2/api", "r3/api"])])
        self.assertTrue(all(s["all_rows"] for s in b.sections))

    def test_a_row_without_a_cell_in_the_other_column_stays_in_the_blocks_own_column(self):
        inp, _ = self.build()
        inp.doc_cells = frozenset({"r1/api", "r2/api", "r3/api", "r1/db"})
        b = run(inp).blocks[next(iter(inp.blocks))]
        self.assertEqual(b.sections[1]["cells"], ["r1/db", "r2/api", "r3/api"])

    def test_a_line_using_the_blocks_own_columns_fingerprint_stays(self):
        inp, _ = self.build()
        ctx = next(iter(inp.blocks.values()))
        ctx.column = "db"                                                              # the same block, now living in the db column
        f, _, _ = labels(inp)
        self.assertEqual(f.foreign, {})

    def test_blank_lines_between_two_foreign_lines_go_with_them(self):
        lines = ["def f():"] + [f"    s{i}()" for i in range(1, 25)]
        lines[4], lines[5], lines[6] = "    session.execute(1)", "", "    session.execute(2)"
        text = "\n".join(lines) + "\n"
        refs = (Ref(5, "call", None, "sqlalchemy.X", "x", DB_THINGS), Ref(7, "call", None, "sqlalchemy.X", "x", DB_THINGS))
        ctx = ctx_for(text, "f", "f.py", refs=refs)
        inp = world([ctx], {"f.py": text}, {r: {ctx.id} for r in ROWS}, {"db": frozenset(DB_THINGS)})
        f, secs, _ = labels(inp)
        self.assertEqual([(s.start, s.end, s.column) for s in finalize(f, secs, inp)], [(1, 4, None), (5, 7, "db"), (8, 25, None)])

    def test_fingerprints_are_what_one_column_mostly_uses(self):
        uses = [("db", "d1", "lib:sqlalchemy"), ("db", "d2", "lib:sqlalchemy"), ("db", "d2", "lib:sqlalchemy"), ("api", "a1", "lib:sqlalchemy"),
                ("api", "a1", "lib:fastapi"), ("api", "a2", "lib:fastapi"), ("db", "d1", "lib:fastapi"),
                ("db", "d1", "cls:Model"), ("api", "a1", "lib:requests"), ("pay", "p1", "lib:requests"), ("api", "a2", "lib:requests")]
        fp = column_fingerprints(uses, min_blocks=2, share=0.5)
        self.assertEqual(fp["api"], frozenset({"lib:fastapi", "lib:requests"}))
        self.assertEqual(fp["db"], frozenset({"lib:sqlalchemy"}))                         # 2 of 3 blocks >= 0.5; cls:Model has one block only
        self.assertNotIn("db", column_fingerprints(uses, 2, 0.8))            # 0.8: sqlalchemy is not clear enough


class Level0(unittest.TestCase):
    def facts(self, inp):
        syn = Syntax(inp.text)
        return block_facts(next(iter(inp.blocks.values())), inp, syn)

    def test_a_short_block_is_kept_whole(self):
        text = "def f():\n    session.execute(1)\n"
        refs = (Ref(2, "call", None, "sqlalchemy.X", "x", DB_THINGS),)
        inp = world([ctx_for(text, "f", "f.py", refs=refs)], {"f.py": text}, {}, {"db": frozenset(DB_THINGS)})
        self.assertIn("short block (2 < 20 lines)", skip_reason(self.facts(inp), CFG))

    def test_a_long_block_without_exclusive_callees_or_foreign_lines_is_kept_whole(self):
        inp = dispatch_world()
        self.assertIn("no row-exclusive callee", skip_reason(self.facts(inp), CFG))

    def test_an_exclusive_callee_or_a_foreign_line_lets_it_through(self):
        inp, _ = Columns().build()
        self.assertIsNone(skip_reason(self.facts(inp), CFG))
        inp, _ = ExclusiveCallees().build({"only_r1": ()})
        self.assertIsNone(skip_reason(self.facts(inp), CFG))

    def test_a_kept_block_is_one_section_with_every_cell_and_the_reason(self):
        r = run(dispatch_world())
        b = r.blocks[next(iter(r.blocks))]
        self.assertIn("no row-exclusive callee", b.skipped)
        self.assertEqual(len(b.sections), 1)
        self.assertEqual((b.sections[0]["start"], b.sections[0]["end"], b.sections[0]["method"], b.sections[0]["all_rows"]), (1, 21, "default", True))
        self.assertEqual(b.sections[0]["cells"], ["r1/api", "r2/api", "r3/api"])
        self.assertEqual((r.stats["skipped"], r.stats["labeled"], b.examined), (1, 0, 0))


class Bounds(unittest.TestCase):
    def big(self, every: int | None):
        lines = ["def big():"] + [f"    step_{i}()" for i in range(1, 2000)]
        text = "\n".join(lines) + "\n"
        refs = tuple(Ref(i, "call", "src/k.py::only_r1", None, "only_r1") for i in range(2, 2001, every)) if every else ()
        ctx = ctx_for(text, "big", "src/big.py", refs=refs)
        rb = {"r1": {ctx.id, "src/k.py::only_r1"}, "r2": {ctx.id}, "r3": {ctx.id}}
        return world([ctx], {"src/big.py": text}, rb)

    def test_a_2000_line_block_examines_at_most_30_chunks(self):
        inp = self.big(7)
        f, secs, n = labels(inp)
        self.assertEqual(n, 30)
        self.assertEqual((secs[0].start, secs[-1].end), (1, 2000))
        self.assertTrue(all(a.end + 1 == b.start for a, b in zip(secs, secs[1:])))
        self.assertIn("default", {s.method for s in secs})                              # what the limit left over keeps its enclosing rows
        self.assertEqual(set(inp.blocks), {f.ctx.id})

    def test_the_limit_is_configurable_and_breadth_first(self):
        _, secs, n = labels(self.big(7), cfg=SectionsConfig(max_chunks=11))
        self.assertEqual(n, 11)                                                          # the root and its 10 chunks were examined (all of them mixed)
        self.assertEqual(len(secs), 100)                                                 # their 100 subchunks were never looked at: the enclosing rows
        self.assertEqual({s.method for s in secs}, {"default"})
        self.assertEqual({s.end - s.start + 1 for s in secs}, {20})

    def test_without_any_evidence_a_big_block_is_cut_once_and_stops(self):
        inp = self.big(None)
        f, secs, n = labels(inp)
        self.assertEqual(n, 11)
        self.assertEqual({tuple(sorted(s.rows)) for s in secs}, {ROWS})
        self.assertEqual([(s.start, s.end) for s in finalize(f, secs, inp)], [(1, 2000)])        # all alike: merged

    def test_depth_is_bounded(self):
        _, secs, n = labels(self.big(2), cfg=SectionsConfig(max_chunks=10 ** 6))
        self.assertEqual(n, 1 + 10 + 100 + 200)                                           # 2000 -> 10 x 200 -> 100 x 20 -> 200 x 10 lines; depth 3 stops
        self.assertEqual({s.end - s.start + 1 for s in secs}, {10})
        self.assertEqual(len(secs), 200)

    def test_line_cuts_snap_to_blank_and_comment_lines(self):
        lines = [f"x{i}" for i in range(1, 101)]
        lines[44] = ""                                                                    # line 45 blank: a cut after it starts line 46
        lines[69] = "# next part"                                                         # line 70: a cut before it
        cuts = line_cuts(lines, 1, 100, 4)
        self.assertEqual([c[0] for c in cuts], [1, 26, 46, 70])                              # 26: nothing near it; 51 -> 46; 76 -> 70
        self.assertEqual(cuts[-1][1], 100)
        self.assertTrue(all(a[1] + 1 == b[0] for a, b in zip(cuts, cuts[1:])))
        self.assertEqual(line_cuts(None, 1, 20, 4), [(1, 5), (6, 10), (11, 15), (16, 20)])


class Conditions(unittest.TestCase):
    def test_python_conditions(self):
        env = {"kind": "card", "n": 3, "flag": None, "t": TypeVal("Card"), "c": TypeVal("Card", frozenset(), True), "v": TypeVal("Visa", frozenset({"Card"}), True),
               "o": TypeVal("Open", frozenset(), False)}
        for expr, want in [("kind == 'card'", True), ("kind == 'bank'", False), ("kind in ('a', 'card')", True), ("kind not in ('a', 'b')", True),
                           ("n > 2 and kind == 'card'", True), ("n > 5 or kind == 'x'", False), ("not flag", True), ("flag is None", True),
                           ("unknown_name == 1", None), ("unknown_name == 1 or kind == 'card'", True), ("unknown_name == 1 and kind == 'x'", False),
                           ("isinstance(t, Card)", True), ("isinstance(t, Wire)", None), ("isinstance(c, Wire)", False), ("isinstance(v, Card)", True),
                           ("isinstance(c, (Wire, Card))", True), ("isinstance(o, Card)", None), ("isinstance(c, int)", None), ("isinstance(n, int)", True), ("isinstance(n, str)", False),
                           ("f(kind)", None), ("kind.upper() == 'CARD'", None), ("2 < n < 5", True), ("kind", True), ("(", None)]:
            self.assertIs(evaluate(expr, env), want, expr)

    def test_javascript_conditions(self):
        env = {"kind": "card", "n": 3, "on": True}
        for expr, want in [("kind === 'card'", True), ("kind !== 'card'", False), ("!on", False), ("on && n > 2", True), ("kind === 'a' || kind === 'card'", True),
                           ("typeof n === 'number'", True), ("typeof kind === 'number'", False), ("x === null", None), ("kind === \"a && b\"", False)]:
            self.assertIs(evaluate(expr, env, "javascript"), want, expr)
        self.assertEqual(" ".join(to_python("a === 'x && y' && !b", "javascript").split()), "a == 'x && y' and not b")

    def test_constants_from_call_sites(self):
        self.assertEqual(const_of("'x'", "python"), "x")
        self.assertEqual(const_of("-3", "python"), -3)
        self.assertIs(const_of("None", "python"), None)
        self.assertIs(const_of("null", "javascript"), None)
        self.assertEqual(const_of("`a`", "javascript"), "a")
        self.assertEqual(const_of("Card(1)", "python", CLASSES), TypeVal("Card", frozenset(), True))
        self.assertEqual(const_of("new Visa(1)", "javascript", CLASSES), TypeVal("Visa", frozenset({"Card"}), True))
        self.assertEqual(repr(const_of("Nope(1)", "python", CLASSES)), "UNDEF")
        self.assertEqual(repr(const_of("x", "python")), "UNDEF")
        self.assertEqual(repr(const_of("f()", "python")), "UNDEF")


class Level2(unittest.TestCase):
    """Three unknown arms in a block whose callers cannot be read. Line 2 uses the db library (so the block is not kept whole at level 0)."""

    def build(self, n_blocks: int = 1, changed=None):
        text = DISPATCH.replace("kind == 'card'", "payload.fast").replace("kind == 'bank'", "payload.slow")
        blocks, rb, files = [], {r: set() for r in ROWS}, {}
        for i in range(n_blocks):
            file = f"src/d{i}.py"
            ref = Ref(2, "call", None, "sqlalchemy.X", "x", DB_THINGS)
            ctx = ctx_for(text, "dispatch", file, refs=(ref,), changed_lines=(changed if i == 0 else frozenset()) if changed is not None else None)
            blocks.append(ctx)
            files[file] = text
            for r in ROWS:
                rb[r].add(ctx.id)
        return world(blocks, files, rb, {"db": frozenset(DB_THINGS)})

    def test_the_model_decides_unknown_sections_and_the_answer_is_checked_against_the_outline(self):
        inp = self.build()
        m = Mock([say(("3-8", ["r1"], "the fast path is card"), ("9-14", ["r2", "r3"], "slow"), ("1-2", ["r1"], "not unknown"), ("15-20", "all", "no idea"))])
        r = run(inp, m.llm, SectionsConfig(use_llm=True))
        b = r.blocks[next(iter(r.blocks))]
        self.assertEqual([(s["start"], s["end"], s["rows"], s["method"]) for s in b.sections],
                         [(1, 1, ["r1", "r2", "r3"], "level1"), (2, 2, ["r1", "r2", "r3"], "level1"), (3, 8, ["r1"], "llm"), (9, 14, ["r2", "r3"], "llm"),
                          (15, 20, ["r1", "r2", "r3"], "default"), (21, 21, ["r1", "r2", "r3"], "level1")])
        self.assertEqual([s["column"] for s in b.sections], ["api", "db", "api", "api", "api", "api"])         # line 2: the db library, directly
        self.assertEqual(b.llm["resolved"], 2)
        self.assertEqual(len(b.llm["rejected"]), 1)                                      # the range 1-2 is not an UNKNOWN range of the outline
        self.assertEqual(len(m.asked), 1)
        self.assertEqual(m.llm.calls[0].tier, "cheap")
        self.assertIsNone(m.llm.calls[0].schema)                                          # no response_format: the answer is checked here

    def test_the_outline_shows_rows_callers_and_the_labeled_sections(self):
        inp = self.build()
        m = Mock([say()])
        run(inp, m.llm, SectionsConfig(use_llm=True))
        sys_msg, user = m.asked[0][0]["content"], m.asked[0][1]["content"]
        self.assertEqual(sys_msg, section_labeler_prompt())
        self.assertIn("- r1: flow r1 - the r1 flow", user)
        self.assertIn("called from: (no known call site in this row)", user)
        self.assertIn("3-8  UNKNOWN  if payload.fast", user)
        self.assertIn("1-2  rows: r1, r2, r3 [level1]", user)
        self.assertIn("Decide the UNKNOWN sections: 3-8, 9-14, 15-20.", user)

    def test_tools_are_run_by_code_and_counted(self):
        inp = self.build()
        m = Mock([Reply(tool_calls=(("view", {"lines": "3-5"}), ("view_caller", {"row": "r1"}), ("view_callee", {"name": "nothing"}), ("nonsense", {}))),
                  say(("3-8", ["r1"], "ok"))])
        r = run(inp, m.llm, SectionsConfig(use_llm=True, tool_calls=3))
        tool_msgs = [x["content"] for x in m.asked[1] if x["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 4)
        self.assertIn("    3|     if payload.fast:", tool_msgs[0])
        self.assertIn("no known call site", tool_msgs[1])
        self.assertTrue(tool_msgs[2].startswith("error: no callee 'nothing'"))
        self.assertIn("the tool budget for this block is used up", tool_msgs[3])
        self.assertEqual(r.stats["llm"]["tool_calls"], 3)

    def test_the_tool_budget_is_per_block_from_config(self):
        inp = self.build()
        m = Mock([Reply(tool_calls=(("view", {"lines": "1-2"}),)) for _ in range(10)])
        r = run(inp, m.llm, SectionsConfig(use_llm=True, tool_calls=2))
        self.assertEqual(r.stats["llm"]["tool_calls"], 2)
        b = next(iter(r.blocks.values()))
        self.assertIn("never answered", b.llm["note"])
        self.assertEqual(b.unknown, 3)
        self.assertEqual({s["method"] for s in b.sections}, {"level1", "default"})

    def test_an_unusable_answer_is_the_default_and_nothing_is_retried(self):
        for bad in (Reply(content="I think r1"), say(("3-8", ["zz"], "unknown row")), say(("3-8", ["r1"], "a"), ("3-8", ["r2"], "b")), say(("3-8", [], "none"))):
            m = Mock([bad])
            r = run(self.build(), m.llm, SectionsConfig(use_llm=True))
            b = next(iter(r.blocks.values()))
            self.assertEqual(len(m.asked), 1)
            self.assertTrue(all(s["method"] != "llm" for s in b.sections))
            self.assertTrue(all(s["rows"] == list(ROWS) for s in b.sections))

    def test_blocks_are_processed_in_rank_order_until_the_budget_is_gone(self):
        inp = self.build(3, changed=frozenset({4, 5, 6}))                                   # block 0: changed lines inside the unknown arm (x2)
        ranks = {b: value_of(*self.facts(inp, b)) for b in inp.blocks}
        self.assertEqual(sorted(ranks.values(), reverse=True), [ranks["src/d0.py::dispatch"]] + [ranks["src/d1.py::dispatch"]] * 2)
        self.assertGreater(ranks["src/d0.py::dispatch"], ranks["src/d1.py::dispatch"])
        budget = Budget(steps=1)

        class Counting(Mock):
            def _respond(self, req):
                budget.charge(steps=1)
                return super()._respond(req)
        m = Counting([say(("3-8", ["r1"], "first"))])
        r = run(inp, m.llm, SectionsConfig(use_llm=True), budget=budget)
        self.assertEqual(r.stats["llm"]["blocks_asked"], 1)
        self.assertEqual(r.stats["llm"]["not_reached_by_budget"], 2)
        self.assertIn("src/d0.py::dispatch", user_block(m))
        self.assertEqual({x["start"]: x["method"] for x in r.blocks["src/d0.py::dispatch"].sections}[3], "llm")
        self.assertEqual(r.blocks["src/d1.py::dispatch"].llm, None)

    def facts(self, inp, bid):
        syn = Syntax(inp.text)
        f = block_facts(inp.blocks[bid], inp, syn)
        secs, _ = label_block(f, inp, syn, CFG)
        return f, secs

    def test_value_is_unknown_lines_with_changed_lines_double_times_the_later_cells(self):
        inp = self.build(1, changed=frozenset({4, 5}))
        f, secs = self.facts(inp, "src/d0.py::dispatch")
        unknown = [s for s in secs if s.rows is None]
        lines = sum(s.end - s.start + 1 for s in unknown)
        self.assertEqual(value_of(f, secs), (lines + 2) * 2)                                # two changed lines count twice; 3 cells: 2 later ones
        f.ctx.changed_lines = None
        self.assertEqual(value_of(f, secs), lines * 2 * 2)                                 # not known: every line of a changed block counts double
        f.ctx.status = "context"
        self.assertEqual(value_of(f, secs), lines * 2)

    def test_a_failing_call_is_the_default(self):
        from harness.llm import LLMError

        def boom(req):
            raise LLMError("down")
        m = MockLLM(responder=boom, cfg=th.CFG)
        r = run(self.build(), m, SectionsConfig(use_llm=True))
        b = next(iter(r.blocks.values()))
        self.assertIn("failed", b.llm["note"])
        self.assertEqual(r.stats["llm"]["failed"], 1)
        self.assertTrue(all(s["method"] != "llm" for s in b.sections))

    def test_no_model_means_every_unknown_is_shared(self):
        r = run(self.build())
        b = next(iter(r.blocks.values()))
        self.assertEqual(r.stats["llm"]["blocks_asked"], 0)
        self.assertEqual({s["method"] for s in b.sections}, {"level1", "default"})
        self.assertTrue(all(s["all_rows"] for s in b.sections))

    def test_check_answer_unit(self):
        inp = self.build()
        f, secs = self.facts(inp, "src/d0.py::dispatch")
        ok, rej = check_answer(json.dumps([{"range": "L3-8", "rows": ["r1"], "reason": "x"}]), f, secs)
        self.assertEqual(ok[(3, 8)].rows, frozenset({"r1"}))
        self.assertEqual(rej, [])
        ok, rej = check_answer("[]", f, secs)
        self.assertEqual((ok, rej), ({}, []))
        self.assertIn("not a valid JSON", check_answer("nope", f, secs)[1][0])
        self.assertEqual(ANSWER_SCHEMA["type"], "array")


def user_block(m: Mock) -> str:
    return m.asked[0][1]["content"]


class Outputs(unittest.TestCase):
    def test_sections_json_and_report_are_written_and_deterministic(self):
        inp, _ = Columns().build()
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            run(inp, out_dir=d)
            run(inp, out_dir=e)
            a = (Path(d) / "sections.json").read_text()
            self.assertEqual(a, (Path(e) / "sections.json").read_text())
            j = json.loads(a)
            self.assertEqual(j["version"], 1)
            self.assertEqual(j["stats"]["blocks"], 1)
            b = j["blocks"][0]
            self.assertEqual({k for k in b}, {"block", "file", "start", "end", "column", "rows", "home", "skipped", "chunks_examined", "unknown_after_level1", "sections"})
            self.assertEqual(set(b["sections"][0]), {"start", "end", "rows", "all_rows", "column", "cells", "method", "evidence"})
            self.assertEqual({s["method"] for s in b["sections"]}, {"level1"})
            self.assertTrue((Path(d) / "sections_report.txt").read_text().startswith("sections: 1 multi-cell blocks: 0 kept whole, 1 labeled"))

    def test_the_prompt_is_the_one_in_the_repo(self):
        p = section_labeler_prompt()
        self.assertTrue(p.startswith("You label sections of a code block with which product flows (rows) execute them."))
        self.assertIn('If you cannot decide, return "all".', p)
        self.assertIn("view(lines)", p)


class Loader(unittest.TestCase):
    def test_multi_cell_blocks_and_changed_lines(self):
        cj = {"cells": [{"id": "a/x", "row": "a", "column": "x", "blocks": [{"block": "b1", "home": True}, {"block": "b2", "home": True}]},
                        {"id": "b/x", "row": "b", "column": "x", "blocks": [{"block": "b1", "home": False}]}]}
        m = multi_cell_blocks(cj)
        self.assertEqual(list(m), ["b1"])
        self.assertEqual([c["id"] for c in m["b1"]], ["a/x", "b/x"])                         # home first
        repo = tch.Repo()
        try:
            repo.commit("one", {"a.py": "a\nb\nc\nd\n", "b.py": "x\ny\n"})
            repo.commit("two", {"a.py": "a\nB\nc\nd\ne\nf\n"})
            repo.commit("three", {"a.py": "a\nB\nd\ne\nf\n"})
            self.assertEqual(changed_lines_by_file(repo.path, "HEAD~2", "HEAD~1"), {"a.py": frozenset({2, 5, 6})})
            self.assertEqual(changed_lines_by_file(repo.path, "HEAD~1", "HEAD"), {"a.py": frozenset()})              # a deletion adds no line
            self.assertEqual(changed_lines_by_file(repo.path, "HEAD~2", "HEAD"), {"a.py": frozenset({2, 4, 5})})
        finally:
            repo.cleanup()


class Phase20(unittest.TestCase):
    """The loader on a real (mock-model) Phase 20 run: the one changed block is put in two cells by hand."""

    @classmethod
    def setUpClass(cls):
        cls.w = tm.World()
        cls.changed = "api/v1/orders.py::get_order"
        cls.res = cls.w.run(changed={cls.changed})
        cls.repo = th.setup_repo()["ctx"]
        cls.tmp = Path(tempfile.mkdtemp(prefix="sections-test-"))
        traces = json.loads((cls.res.dir / "rows/final_rows/traces.json").read_text())["rows"]
        rows_json = json.loads((cls.res.dir / "rows/final_rows/rows.json").read_text())["rows"]
        first = sorted(r for r, bs in traces.items() if cls.changed in bs)[0]
        cls.rows = [first] + [r["id"] for r in rows_json if r["id"] != first][:1]
        cells = [{"id": f"{r}/shop", "row": r, "column": "shop", "blocks": [{"block": cls.changed, "home": i == 0}]} for i, r in enumerate(cls.rows)]
        (cls.tmp / "cells.json").write_text(json.dumps({"cells": cells}))
        (cls.tmp / "changed.json").write_text(json.dumps({"blocks": [{"id": cls.changed, "new_id": cls.changed, "status": "modified"}]}))

    def test_the_loader_builds_the_block_with_its_edges_callers_and_rows(self):
        inp = inputs_from_run(self.res.dir, self.tmp, self.repo, SectionsConfig(), self.tmp / "cells.json")
        self.assertEqual(list(inp.blocks), [self.changed])
        ctx = inp.blocks[self.changed]
        self.assertEqual((ctx.status, ctx.column, ctx.rows, ctx.home), ("changed", "shop", tuple(self.rows), f"{self.rows[0]}/shop"))
        self.assertEqual(ctx.cells, tuple(f"{r}/shop" for r in self.rows))
        self.assertTrue(all(ctx.start <= r.line <= ctx.end for r in ctx.refs))
        self.assertIsNone(ctx.changed_lines)                                                   # no base / head in this hand-written changed.json
        self.assertIn(self.changed, inp.row_blocks[self.rows[0]])
        self.assertIsInstance(inp.fingerprints, dict)
        self.assertIn(f"{self.rows[0]}/shop", inp.doc_cells)
        self.assertTrue(inp.text(ctx.file))
        syn = Syntax(inp.text)
        f = block_facts(ctx, inp, syn)
        self.assertIsNotNone(f.fn)                                                              # the function node is found in the real file
        self.assertIsNotNone(skip_reason(f, SectionsConfig()))                                  # short, and nothing else to split on

    def test_the_whole_phase_runs_on_the_real_inputs_and_writes_its_outputs(self):
        inp = inputs_from_run(self.res.dir, self.tmp, self.repo, SectionsConfig(), self.tmp / "cells.json")
        r = run(inp, out_dir=self.tmp)
        self.assertEqual(list(r.blocks), [self.changed])
        self.assertIsNotNone(r.blocks[self.changed].skipped)
        j = json.loads((self.tmp / "sections.json").read_text())
        self.assertEqual(j["blocks"][0]["sections"][0]["cells"], [f"{x}/shop" for x in self.rows])


class MultiColumnSingleRowSlicing(unittest.TestCase):
    def test_block_spanning_two_columns_in_one_row_splits_by_column_callees_and_slices(self):
        from slices import BlockIn, SlicesConfig, SlicesInput, run_slices

        src = (
            "def checkout(order):\n"
            "    row = load_order(order)\n"
            "    save_draft(row)\n"
            "    charge_card(row)\n"
            "    record_receipt(row)\n"
            "    return row\n"
        )
        bid = "src/checkout.py::checkout"
        refs = (
            Ref(2, "call", "src/db.py::load_order", None, "load_order"),
            Ref(3, "call", "src/db.py::save_draft", None, "save_draft"),
            Ref(4, "call", "src/pay.py::charge_card", None, "charge_card"),
            Ref(5, "call", "src/pay.py::record_receipt", None, "record_receipt"),
        )
        ctx = BlockCtx(
            bid, "src/checkout.py", 1, 6, "checkout", "function",
            column="db", rows=("R1",), cells=("R1/db", "R1/pay"), home="R1/db",
            refs=refs, columns=("db", "pay"),
        )
        inp = SectionsInput(
            blocks={bid: ctx},
            text=lambda p: src if p == "src/checkout.py" else None,
            row_blocks={"R1": {bid, "src/db.py::load_order", "src/db.py::save_draft", "src/pay.py::charge_card", "src/pay.py::record_receipt"}},
            fingerprints={},
            doc_cells=frozenset({"R1/db", "R1/pay"}),
            block_columns={
                "src/db.py::load_order": "db",
                "src/db.py::save_draft": "db",
                "src/pay.py::charge_card": "pay",
                "src/pay.py::record_receipt": "pay",
            },
        )
        sres = run(inp, cfg=SectionsConfig(min_lines=4, use_llm=False))
        brec = sres.blocks[bid]
        self.assertIsNone(brec.skipped)
        cols_seen = {s["column"] for s in brec.sections}
        self.assertEqual(cols_seen, {"db", "pay"})
        pay_secs = [s for s in brec.sections if s["column"] == "pay"]
        self.assertTrue(all(s["cells"] == ["R1/pay"] for s in pay_secs))

        # Feeds directly into slices.run_slices with the standard value/cost budget gate
        sl_inp = SlicesInput(
            blocks={bid: BlockIn(bid, "src/checkout.py", 1, 6, "R1/db", ("R1/db", "R1/pay"), "db", "checkout", brec.sections, "changed", frozenset(range(1, 7)))},
            cell_order={"R1/db": 0, "R1/pay": 1},
            cell_info={"R1/db": ("R1", "Checkout"), "R1/pay": ("R1", "Checkout")},
            text=lambda p: src if p == "src/checkout.py" else None,
            column_names={"db": "Database", "pay": "Payments"},
        )
        sl_res = run_slices(sl_inp, SlicesConfig(min_value=2, min_share=0.1, min_reveal_lines=1))
        self.assertEqual(sl_res.blocks[bid].decision, "sliced")
        self.assertEqual({r.cell for r in sl_res.blocks[bid].reveals}, {"R1/db", "R1/pay"})


if __name__ == "__main__":
    unittest.main()
