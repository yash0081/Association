"""Phase 21: the HLD call, its checks and its revision (hld/), with the mock client. No network, no real model.

Hand-built world (every number below can be worked out on paper):

    columns   db  pay  api            expected mappings: api -> pay, pay -> db
    blocks    d1 d2 q1 -> db;  p1 -> pay;  a1 u1 -> api
    rows      orders (capability)  a1 p1 d2        triggers: 2 x http_route /orders, 1 scheduled jobs
              users  (capability)  u1 q1           trigger : 1 http_route /users
              foundation (foundation)  d1
    edges     a1->p1  p1->d2  a1->d1  u1->q1  q1->d1  u1->p1

    row dependencies    orders -> foundation 1 (a1->d1)    users -> foundation 1 (q1->d1)    users -> orders 1 (u1->p1)
    column dependencies orders: api -> pay 1, pay -> db 1      users: api -> db 1
    replay order        rows  foundation, orders, users      columns  orders: db, pay, api   users: db, api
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

import test_harness as th  # noqa: E402
import test_mapper as tm  # noqa: E402
import test_rows as tr  # noqa: E402
from harness import Budget, MockLLM, Reply  # noqa: E402
from hld import (HLD_SCHEMA, ColIn, Dep, DocIn, HldConfig, HldInputs, Report, RowIn, Violation, build_inputs, check, column_dependencies,  # noqa: E402
                 count_violations, feedback, hld_prompt, inputs_from_run, known_edges, render_inputs, row_dependencies, run_hld)
from mapper import build_grid  # noqa: E402
from rows import TriggerInfo  # noqa: E402

PROMPT = """You are writing the high-level design (HLD) skeleton for a code change: the order
in which a reader should learn it. The doc is in REPLAY ORDER: the order a person
would rebuild the change from scratch, so everything used is introduced before
what uses it.

You get rows (product flows), columns (components), a grid of block counts, and
dependency counts between rows and between columns within each row.

Produce:
1. Row order, with a one-line reason per row.
2. For each row, the order of its columns (only columns with blocks in that
   row), with a one-line reason where it isn't obvious from dependencies.
3. For each row: a 2-4 sentence overview (what the flow does, start to finish).
4. For each column: a 1-2 sentence responsibility statement.

Rules:
- Foundation rows first; rows others depend on before their dependents;
  cross-cutting rows right after their first user.
- Within a row, dependencies before dependents. If there is a cycle, put first
  the column the rest of the cycle depends on most, and say so.
- Follow the dependency counts given; when you go against them, state why.
- Output only JSON matching the schema.
"""

BM = {"d1": "db", "d2": "db", "q1": "db", "p1": "pay", "a1": "api", "u1": "api"}
ROW_BLOCKS = {"orders": {"a1", "p1", "d2"}, "users": {"u1", "q1"}, "foundation": {"d1"}}
EDGES = [("a1", "p1"), ("p1", "d2"), ("a1", "d1"), ("u1", "q1"), ("q1", "d1"), ("u1", "p1")]
TRIG = {"o1": TriggerInfo("o1", "http_route", 1.0, "/orders"), "o2": TriggerInfo("o2", "http_route", 1.0, "/orders"),
        "o3": TriggerInfo("o3", "scheduled", 1.0, "jobs"), "u0": TriggerInfo("u0", "http_route", 1.0, "/users")}
CHANGED = {"a1", "p1", "q1"}


def grid():
    rows = [{"id": "orders", "name": "Place orders", "type": "capability", "description": "orders flow", "triggers": ["o1", "o2", "o3"],
             "blocks": ROW_BLOCKS["orders"]},
            {"id": "users", "name": "Users", "type": "capability", "description": "users flow", "triggers": ["u0"], "blocks": ROW_BLOCKS["users"]},
            {"id": "foundation", "name": "Foundation", "type": "foundation", "description": "", "triggers": [], "blocks": ROW_BLOCKS["foundation"]}]
    comps = [{"id": "db", "name": "Database", "kind": "normal", "description": "storage"}, {"id": "pay", "name": "Payments", "kind": "normal", "description": "money"},
             {"id": "api", "name": "API", "kind": "normal", "description": "http layer"}]
    return build_grid(rows, comps, BM, CHANGED)


def inputs(docs=None, edges=None) -> HldInputs:
    return build_inputs(grid(), ROW_BLOCKS, BM, [("api", "pay"), ("pay", "db")], known_edges(tr.graph(*EDGES)) if edges is None else edges, TRIG, docs)


def answer(rows=("foundation", "orders", "users"), cols=None, inp=None, drop_row=None, extra_cols=None, responsibility=True):
    """An HLD JSON answer. ``cols``: row -> column ids in order (default: the replay order above)."""
    cols = cols or {"orders": ["db", "pay", "api"], "users": ["db", "api"], "foundation": ["db"]}
    cols = {**cols, **(extra_cols or {})}
    out_rows = [{"id": r, "position": i + 1, "reason": f"{r} goes here", "overview": f"{r} does things.",
                 "columns": [{"id": c, "position": j + 1, "reason": ""} for j, c in enumerate(cols.get(r, []))]} for i, r in enumerate(rows) if r != drop_row]
    return {"rows": out_rows, "columns": [{"id": c, "responsibility": f"{c} does its part."} for c in ("db", "pay", "api")] if responsibility else []}


GOOD = answer()
WORST = answer(rows=("users", "orders", "foundation"), cols={"orders": ["api", "pay", "db"], "users": ["api", "db"], "foundation": ["db"]})


def codes(report):
    return sorted(e["code"] for e in report.errors)


# ---------------------------------------------------------------------------------------------------------------------------
class Prompt(unittest.TestCase):
    def test_the_prompt_file_has_exactly_the_given_content(self):
        self.assertEqual((ROOT / "prompts" / "hld.md").read_text(), PROMPT)
        self.assertEqual(hld_prompt(), PROMPT)
        self.assertEqual(len(PROMPT.splitlines()), 22)


class Dependencies(unittest.TestCase):
    def test_known_edges_keep_what_a_trigger_walk_follows(self):
        g = tr.graph(("a", "b"), ("a", "c"), ("c", "c"), ("a", "hub"), extra=[tr.edge("a", "u", status="unknown"), tr.edge("b", "d", kind="call")])
        self.assertEqual([(u, v) for u, v, _ in known_edges(g, is_hub=lambda b: b == "hub")], [("a", "b"), ("a", "c"), ("b", "d")])
        self.assertEqual([(u, v) for u, v, _ in known_edges(g)], [("a", "b"), ("a", "c"), ("a", "hub"), ("b", "d")])
        self.assertTrue(all(w > 0 for _, _, w in known_edges(g)))

    def test_two_edge_kinds_between_the_same_blocks_are_one_edge_with_summed_weight(self):
        g = tr.graph(("a", "b"), extra=[tr.edge("a", "b", kind="import")])
        (one,) = known_edges(g)
        self.assertEqual(one[:2], ("a", "b"))
        self.assertGreater(one[2], known_edges(tr.graph(("a", "b")))[0][2])

    def test_row_dependencies_count_edges_into_blocks_first_owned_by_another_row(self):
        edges = known_edges(tr.graph(*EDGES))
        d = row_dependencies(ROW_BLOCKS, edges)
        self.assertEqual({k: v.edges for k, v in d.items()}, {("orders", "foundation"): 1, ("users", "foundation"): 1, ("users", "orders"): 1})
        self.assertTrue(all(v.weight > 0 for v in d.values()))

    def test_a_block_in_two_traces_belongs_to_the_first_row_so_the_later_row_depends_on_it(self):
        rows = {"first": {"a", "s"}, "second": {"b", "s"}}
        d = row_dependencies(rows, [("a", "s", 1.0), ("b", "s", 1.0), ("s", "a", 1.0)])
        self.assertEqual({k: v.edges for k, v in d.items()}, {("second", "first"): 2})          # b->s, and s->a (s is in "second" too, a is first's)
        flipped = row_dependencies({"second": rows["second"], "first": rows["first"]}, [("a", "s", 1.0), ("b", "s", 1.0)])
        self.assertEqual({k: v.edges for k, v in flipped.items()}, {("first", "second"): 1})     # the other order, the other owner

    def test_edges_into_unowned_blocks_and_inside_a_row_are_not_row_dependencies(self):
        self.assertEqual(row_dependencies({"r": {"a", "b"}}, [("a", "b", 1.0), ("a", "zzz", 1.0)]), {})

    def test_column_dependencies_are_inside_a_row_and_between_columns_only(self):
        d = column_dependencies(ROW_BLOCKS, BM, known_edges(tr.graph(*EDGES)))
        self.assertEqual({r: {k: v.edges for k, v in x.items()} for r, x in d.items()},
                         {"orders": {("api", "pay"): 1, ("pay", "db"): 1}, "users": {("api", "db"): 1}})
        d = column_dependencies({"r": {"a", "b", "c"}}, {"a": "x", "b": "x", "c": "unmapped", "z": "y"}, [("a", "b", 1.0), ("a", "c", 1.0), ("a", "z", 1.0)])
        self.assertEqual(d, {})                                                                    # same column / unmapped / outside the row


class Inputs(unittest.TestCase):
    def test_rows_columns_cells_and_the_ranking(self):
        inp = inputs()
        self.assertEqual([r.id for r in inp.rows], ["orders", "users", "foundation"])             # the row model's order
        self.assertEqual([r.id for r in inp.ranked_rows()], ["orders", "users", "foundation"])
        orders = inp.row("orders")
        self.assertEqual((orders.trace_blocks, orders.changed_blocks, round(orders.changed_share, 4)), (3, 2, 0.6667))
        self.assertAlmostEqual(orders.rank, 2.0)                                                   # changed share x trace size
        self.assertEqual(orders.trigger_summary, "http_route /orders x2, scheduled jobs")
        self.assertEqual(inp.row("foundation").rank, 0.0)
        self.assertEqual(inp.cells["orders"], {"db": (1, 0), "pay": (1, 1), "api": (1, 1)})
        self.assertEqual(inp.cells["users"], {"db": (1, 1), "api": (1, 0)})
        self.assertEqual(inp.columns_of("orders"), ["api", "db", "pay"])
        self.assertEqual(inp.column("api").expected, ("pay",))
        self.assertEqual(inp.used_columns(), {"db", "pay", "api"})
        self.assertEqual(inp.total_edges(), (3, 3))

    def test_ranking_is_changed_share_times_size_then_size_then_id(self):
        rows = [RowIn("a", "a", "capability", trace_blocks=10, changed_blocks=2), RowIn("b", "b", "capability", trace_blocks=4, changed_blocks=4),
                RowIn("c", "c", "capability", trace_blocks=20, changed_blocks=0), RowIn("d", "d", "capability", trace_blocks=5, changed_blocks=0),
                RowIn("e", "e", "capability", trace_blocks=10, changed_blocks=2)]
        inp = HldInputs(rows, [], {})
        self.assertEqual([r.id for r in inp.ranked_rows()], ["b", "a", "e", "c", "d"])


class Rendering(unittest.TestCase):
    def test_sections_and_content(self):
        text = render_inputs(inputs(), HldConfig()).text
        for needle in ("# Rows (3; every one must be placed), ranked by changed share x trace size",
                       "orders | Place orders | capability | 3 triggers (http_route /orders x2, scheduled jobs) | trace 3 blocks | changed 67% | orders flow",
                       "foundation | Foundation | foundation | marked blocks, no triggers | trace 1 blocks | changed 0% | -",
                       "api | API | normal | http layer | expected to use: pay",
                       "orders: api=1 (1), db=1 (0), pay=1 (1)",
                       "users -> orders: 1 edges", "orders -> foundation: 1 edges",
                       "orders: api -> pay 1, pay -> db 1", "users: api -> db 1", "# Repo docs (READMEs first)\n(no docs)"):
            self.assertIn(needle, text)
        self.assertLess(text.index("# Rows"), text.index("# Columns"))
        self.assertLess(text.index("# Columns"), text.index("# Grid"))
        self.assertLess(text.index("# Grid"), text.index("# Dependencies between rows"))
        self.assertLess(text.index("# Dependencies between columns"), text.index("# Repo docs"))

    def test_rows_are_listed_by_rank(self):
        rows = [RowIn(i, i, "capability", trace_blocks=n, changed_blocks=c) for i, n, c in (("low", 9, 0), ("high", 5, 5), ("mid", 8, 2))]
        text = render_inputs(HldInputs(rows, [], {r.id: {} for r in rows})).text
        self.assertLess(text.index("high |"), text.index("mid |"))
        self.assertLess(text.index("mid |"), text.index("low |"))

    def test_a_small_budget_shortens_the_low_ranked_rows_but_never_drops_a_row_or_a_grid_cell(self):
        rows = [RowIn(f"r{i:02d}", f"Row {i}", "capability", "x" * 200, 3, "http_route /p", 100 - i, 50 - i) for i in range(30)]
        cells = {r.id: {"c1": (r.trace_blocks, r.changed_blocks)} for r in rows}
        inp = HldInputs(rows, [ColIn("c1", "C1", "d")], cells)
        big = render_inputs(inp, HldConfig(input_tokens=100_000))
        small = render_inputs(inp, HldConfig(input_tokens=1_000))
        self.assertEqual(big.omitted["rows_short"], 0)
        self.assertGreater(small.omitted["rows_short"], 10)
        for r in rows:
            self.assertIn(f"{r.id} | {r.name} |", small.text)
            self.assertIn(f"{r.id}: c1={r.trace_blocks} ({r.changed_blocks})", small.text)             # the grid is complete at any budget
        self.assertIn(f"(the last {small.omitted['rows_short']} rows are shortened to fit the budget)", small.text)
        top = small.text.index("r00 | Row 0 | capability | 3 triggers")
        self.assertGreater(top, 0)                                                                    # the best-ranked row kept its full line
        self.assertLess(small.tokens, big.tokens)

    def test_dependencies_are_ranked_and_cut_with_a_note(self):
        deps = {(f"r{i}", f"r{i + 1}"): Dep(i + 1, float(i)) for i in range(40)}
        inp = HldInputs([RowIn(f"r{i}", f"r{i}", "capability") for i in range(41)], [], {}, deps)
        text = render_inputs(inp, HldConfig(input_tokens=1_200)).text
        self.assertIn("r39 -> r40: 40 edges", text)                                                    # the heaviest first
        self.assertNotIn("r0 -> r1: 1 edges", text)
        self.assertRegex(text, r"\(\+\d+ pairs with fewer edges left out\)")
        lines = [ln for ln in text.splitlines() if " -> " in ln and "edges (weight" in ln]
        self.assertEqual(lines, sorted(lines, key=lambda ln: -int(ln.split(": ")[1].split(" ")[0])))

    def test_column_dependencies_are_cut_per_row_by_edges(self):
        cd = {"r": {(f"a{i}", f"b{i}"): Dep(i + 1, 1.0) for i in range(60)}}
        inp = HldInputs([RowIn("r", "r", "capability")], [], {"r": {}}, {}, cd)
        text = render_inputs(inp, HldConfig(input_tokens=600)).text
        self.assertIn("r: a59 -> b59 60", text)
        self.assertRegex(text, r"\+\d+ more")
        self.assertRegex(text, r"\(\d+ column pairs with fewer edges left out\)")

    def test_docs_readmes_first_short_ones_in_full_long_ones_as_outline_within_budget(self):
        docs = [DocIn("docs/guide.md", 900, False, None, ((1, "Guide"), (2, "Install"), (3, "Deep"))),
                DocIn("README.md", 40, True, "# Shop\nSells things.", ((1, "Shop"),)),
                DocIn("pkg/README.md", 5000, True, None, ((1, "Pkg"), (2, "Use")))]
        text = render_inputs(inputs(docs), HldConfig()).text
        self.assertLess(text.index("README.md (~40 tokens) [full text]"), text.index("pkg/README.md"))
        self.assertLess(text.index("pkg/README.md"), text.index("docs/guide.md"))
        self.assertIn("    # Shop\n    Sells things.", text)
        self.assertIn("pkg/README.md (~5000 tokens)\n    Pkg\n      Use", text)
        self.assertIn("docs/guide.md (~900 tokens)\n    Guide\n      Install", text)
        self.assertNotIn("Deep", text)                                                                # depth 2 at most
        many = [DocIn(f"d{i}.md", 100, False, None, ((1, f"Title {i}"),)) for i in range(200)]
        r = render_inputs(inputs(many), HldConfig(input_tokens=2_000))
        self.assertGreater(r.omitted["docs"], 100)
        self.assertIn(f"(+{r.omitted['docs']} more docs not shown)", r.text)

    def test_rendering_is_deterministic(self):
        self.assertEqual(render_inputs(inputs()).text, render_inputs(inputs()).text)


# ---------------------------------------------------------------------------------------------------------------------------
class Checks(unittest.TestCase):
    def setUp(self):
        self.inp = inputs()

    def test_the_replay_order_has_no_errors_and_no_violations(self):
        r = check(GOOD, self.inp)
        self.assertEqual((r.errors, r.violations, r.edges_total, r.edges_violated, r.share), ([], [], 6, 0, 0.0))
        self.assertEqual((r.rows_edges, r.columns_edges), ((0, 3), (0, 3)))
        self.assertEqual(r.score, (0, 0, 0.0))
        self.assertFalse(r.needs_revision(0.05))

    def test_a_missing_row_is_caught(self):
        r = check(answer(drop_row="users"), self.inp)
        self.assertEqual(codes(r), ["missing_row"])
        self.assertEqual(next(e for e in r.errors if e["code"] == "missing_row")["row"], "users")
        self.assertTrue(r.needs_revision(0.99))

    def test_a_duplicate_and_an_unknown_row_are_caught(self):
        a = answer()
        a["rows"].append({**a["rows"][0], "position": 4})
        a["rows"].append({**a["rows"][0], "id": "ghost", "position": 5})
        self.assertEqual(codes(check(a, self.inp)), ["duplicate_row", "unknown_row"])

    def test_a_column_with_no_blocks_in_the_row_is_caught(self):
        r = check(answer(extra_cols={"users": ["db", "pay", "api"]}), self.inp)                  # pay has no block in users
        self.assertEqual(codes(r), ["column_without_blocks"])
        self.assertEqual((r.errors[0]["row"], r.errors[0]["column"]), ("users", "pay"))
        r = check(answer(extra_cols={"foundation": ["db", "nosuch"]}), self.inp)
        self.assertIn("unknown_column", codes(r))
        a = answer()
        a["rows"][1]["columns"][2]["position"] = 7                                                      # positions must be exactly 1..n
        self.assertEqual(codes(check(a, self.inp)), ["bad_column_positions"])

    def test_a_column_with_blocks_that_is_missing_from_the_row_is_caught(self):
        r = check(answer(extra_cols={"orders": ["db", "api"]}), self.inp)
        self.assertEqual(codes(r), ["missing_column"])
        e = r.errors[0]
        self.assertEqual((e["row"], e["column"]), ("orders", "pay"))
        self.assertIn("pay has 1 blocks in this row", e["message"])

    def test_duplicate_column_positions_and_texts(self):
        a = answer()
        a["rows"][1]["columns"].append({"id": "db", "position": 4, "reason": ""})
        self.assertEqual(codes(check(a, self.inp)), ["duplicate_column"])
        a = answer()
        a["rows"][1]["position"] = 1
        self.assertEqual(codes(check(a, self.inp)), ["bad_row_positions"])
        a = answer()
        a["rows"][1]["overview"] = "  "
        a["rows"][2]["reason"] = ""
        self.assertEqual(codes(check(a, self.inp)), ["empty_text", "empty_text"])

    def test_every_column_used_by_some_row_needs_a_responsibility(self):
        self.assertEqual(codes(check(answer(responsibility=False), self.inp)), ["missing_responsibility"] * 3)
        a = answer()
        a["columns"].append({"id": "ghost", "responsibility": "x"})
        self.assertEqual(codes(check(a, self.inp)), ["unknown_responsibility"])
        inp = inputs()
        inp.columns.append(ColIn("lonely", "Lonely"))                                                # no row has blocks in it: no statement needed
        self.assertEqual(check(GOOD, inp).errors, [])

    def test_violations_on_the_hand_built_graph(self):
        r = check(WORST, self.inp)
        self.assertEqual(r.errors, [])
        got = sorted((v.scope, v.row, v.source, v.target, v.edges) for v in r.violations)
        self.assertEqual(got, [("columns", "orders", "api", "pay", 1), ("columns", "orders", "pay", "db", 1), ("columns", "users", "api", "db", 1),
                               ("rows", None, "orders", "foundation", 1), ("rows", None, "users", "foundation", 1), ("rows", None, "users", "orders", 1)])
        self.assertEqual((r.edges_violated, r.edges_total, r.share), (6, 6, 1.0))
        self.assertEqual((r.rows_edges, r.columns_edges), ((3, 3), (3, 3)))
        self.assertAlmostEqual(r.weight_violated, sum(d.weight for d in self.inp.row_deps.values()) + sum(d.weight for x in self.inp.col_deps.values() for d in x.values()))
        v = next(v for v in r.violations if (v.source, v.target) == ("users", "orders"))
        self.assertEqual((v.source_pos, v.target_pos), (1, 2))

    def test_only_the_wrong_part_counts(self):
        # rows right, orders' columns reversed: only the two column edges of orders
        r = check(answer(cols={"orders": ["api", "pay", "db"], "users": ["db", "api"], "foundation": ["db"]}), self.inp)
        self.assertEqual((r.rows_edges, r.columns_edges, r.edges_violated), ((0, 3), (2, 3), 2))
        # one row moved: users before orders only
        r = check(answer(rows=("foundation", "users", "orders")), self.inp)
        self.assertEqual([(v.source, v.target) for v in r.violations], [("users", "orders")])
        self.assertAlmostEqual(r.share, 1 / 6)
        self.assertTrue(r.needs_revision(0.05))
        self.assertFalse(r.needs_revision(0.2))

    def test_position_values_not_array_order_decide_and_gaps_do_not_matter(self):
        a = answer(rows=("users", "orders", "foundation"))
        for r, p in zip(a["rows"], (3, 2, 1)):
            r["position"] = p                                                                         # array order reversed, positions say replay order
        r = check(a, self.inp)
        self.assertEqual(r.rows_edges, (0, 3))
        self.assertEqual(r.errors, [])

    def test_a_cycle_costs_at_least_one_edge_whatever_the_order(self):
        rows = [RowIn("a", "a", "capability"), RowIn("b", "b", "capability")]
        inp = HldInputs(rows, [], {"a": {}, "b": {}}, {("a", "b"): Dep(2, 1.0), ("b", "a"): Dep(1, 0.5)})
        for order in (["a", "b"], ["b", "a"]):
            v, (bad, tot), _ = count_violations(order, {}, inp)
            self.assertEqual(tot, 3)
            self.assertGreaterEqual(bad, 1)
        self.assertEqual(count_violations(["b", "a"], {}, inp)[1][0], 1)                              # the lighter side is the cheaper mistake

    def test_unplaced_ends_are_not_counted(self):
        v, rows, cols = count_violations(["users"], {}, self.inp)
        self.assertEqual((v, rows, cols), ([], (0, 0), (0, 0)))


# ---------------------------------------------------------------------------------------------------------------------------
class Harness:
    """A mock strong tier that answers the scripted JSONs in order and keeps the requests."""

    def __init__(self, *answers, cost=0.0, cfg=None):
        self.queue = list(answers)
        self.llm = MockLLM(responder=self.reply, cfg=th.CFG)
        self.cost = cost

    def reply(self, req):
        item = self.queue.pop(0)
        if isinstance(item, Reply):
            return item
        return Reply(content=item if isinstance(item, str) else json.dumps(item), cost=self.cost)

    def run(self, cfg=None, out=None, budget=None, inp=None):
        return asyncio.run(run_hld(self.llm, inp or inputs(), cfg or HldConfig(), out, budget))


class Run(unittest.TestCase):
    def test_one_strong_call_with_the_prompt_the_inputs_and_the_schema(self):
        h = Harness(GOOD)
        res = h.run()
        (req,) = h.llm.calls
        self.assertEqual(req.tier, "strong")
        self.assertEqual(req.schema_name, "hld")
        self.assertEqual(req.schema, HLD_SCHEMA)
        self.assertEqual(req.messages[0], {"role": "system", "content": PROMPT})
        self.assertEqual(req.messages[1], {"role": "user", "content": render_inputs(inputs()).text})
        self.assertEqual(req.tools, None)
        self.assertEqual((res.status, res.kept, len(res.versions)), ("ok", "initial", 1))
        self.assertEqual(h.llm.log.records[0]["agent"], "hld")

    def test_the_schema_is_strict_and_matches_the_requested_shape(self):
        self.assertEqual(set(HLD_SCHEMA["required"]), {"rows", "columns"})
        row = HLD_SCHEMA["properties"]["rows"]["items"]
        self.assertEqual(set(row["required"]), {"id", "position", "reason", "overview", "columns"})
        self.assertEqual(set(row["properties"]["columns"]["items"]["required"]), {"id", "position", "reason"})
        self.assertEqual(set(HLD_SCHEMA["properties"]["columns"]["items"]["required"]), {"id", "responsibility"})
        self.assertFalse(HLD_SCHEMA["additionalProperties"] or row["additionalProperties"])

    def test_a_good_answer_is_not_sent_back_and_a_small_violation_share_under_the_threshold_neither(self):
        res = Harness(GOOD).run()
        self.assertEqual(res.status, "ok")
        h = Harness(answer(rows=("foundation", "users", "orders")))                                  # 1 of 6 edges the wrong way
        res = h.run(HldConfig(violation_threshold=0.2))
        self.assertEqual((len(h.llm.calls), res.status), (1, "ok"))
        h = Harness(answer(rows=("foundation", "users", "orders")), GOOD)
        res = h.run(HldConfig(violation_threshold=0.1))
        self.assertEqual((len(h.llm.calls), res.kept), (2, "revised"))

    def test_too_many_violations_send_the_violations_back_and_the_better_version_is_kept(self):
        h = Harness(WORST, GOOD)
        res = h.run(HldConfig(violation_threshold=0.05))
        self.assertEqual(len(h.llm.calls), 2)
        first, second = h.llm.calls
        self.assertEqual(second.messages[:2], first.messages[:2])                                    # same system + inputs; the conversation continues
        self.assertEqual(second.messages[2]["role"], "assistant")
        self.assertEqual(json.loads(second.messages[2]["content"]), WORST)
        fb = second.messages[3]["content"]
        self.assertTrue(fb.startswith("Your answer has problems."))
        self.assertIn("6 of 6 dependency edges go from an earlier position to a later one", fb)
        self.assertIn("rows: users (position 1) uses orders (position 2), which comes later: 1 edge", fb)
        self.assertIn("columns of row orders: api (position 1) uses pay (position 2)", fb)
        self.assertEqual(second.tier, "strong")
        self.assertEqual(h.llm.log.records[1]["agent"], "hld_revision")
        self.assertEqual((res.status, res.kept), ("ok", "revised"))
        self.assertEqual(res.hld, GOOD)
        self.assertEqual([(v["label"], v["edges_violated"], v.get("kept")) for v in res.versions], [("initial", 6, None), ("revised", 0, True)])

    def test_the_revision_is_kept_only_if_it_reduces_the_violations(self):
        half = answer(rows=("foundation", "users", "orders"))                                         # 1 violated edge
        # better: 6 -> 1
        res = Harness(WORST, half).run()
        self.assertEqual((res.kept, res.report.edges_violated), ("revised", 1))
        # worse: 1 -> 6
        res = Harness(half, WORST).run(HldConfig(violation_threshold=0.05))
        self.assertEqual((res.kept, res.report.edges_violated, res.hld), ("initial", 1, half))
        self.assertFalse(res.versions[1]["kept"])
        # same: 1 -> 1 (a different answer with equally many violations): the first is kept
        other = answer(rows=("foundation", "users", "orders"), cols={"orders": ["db", "pay", "api"], "users": ["db", "api"], "foundation": ["db"]})
        other["rows"][0]["reason"] = "changed text only"
        res = Harness(half, other).run(HldConfig(violation_threshold=0.05))
        self.assertEqual((res.kept, res.hld), ("initial", half))
        self.assertFalse(res.versions[1]["kept"])
        self.assertEqual(res.status, "violations")                                                     # still over the threshold, and says so

    def test_check_errors_trigger_a_revision_even_with_no_violations(self):
        bad = answer(drop_row="users")
        h = Harness(bad, GOOD)
        res = h.run()
        self.assertEqual((len(h.llm.calls), res.kept, res.status), (2, "revised", "ok"))
        fb = h.llm.calls[1].messages[3]["content"]
        self.assertIn("Structure errors (1):", fb)
        self.assertIn("- row users is not in the order", fb)

    def test_fewer_errors_beat_fewer_violations(self):
        bad = answer(drop_row="users")                                                                # 1 error, 0 order violations among placed
        worse_order_but_valid = WORST                                                                 # 0 errors, 6 violated
        res = Harness(bad, worse_order_but_valid).run()
        self.assertEqual(res.kept, "revised")
        invalid_but_tidy = answer(drop_row="users")
        res = Harness(WORST, invalid_but_tidy).run()
        self.assertEqual((res.kept, res.status), ("initial", "violations"))                          # a valid answer with bad order beats an invalid one

    def test_a_revision_that_cannot_be_parsed_keeps_the_first_version(self):
        res = Harness(WORST, "nope", "still not json").run()
        self.assertEqual((res.kept, res.status), ("initial", "violations"))
        self.assertIn("InvalidJSON", res.versions[1]["error"])

    def test_revision_can_be_switched_off(self):
        h = Harness(WORST)
        res = h.run(HldConfig(revision=False))
        self.assertEqual((len(h.llm.calls), res.status, res.kept), (1, "violations", "initial"))

    def test_the_revision_is_skipped_when_the_budget_is_gone(self):
        h = Harness(WORST, GOOD, cost=1.0)
        b = Budget(cost=0.5)
        res = h.run(budget=b)
        self.assertEqual(len(h.llm.calls), 1)
        self.assertIn("budget exhausted (cost)", res.versions[1]["skipped"])
        self.assertEqual(res.kept, "initial")
        self.assertAlmostEqual(b.used["cost"], 1.0)

    def test_the_budget_is_charged_for_both_calls(self):
        h = Harness(WORST, GOOD, cost=0.25)
        b = Budget(cost=10.0)
        Harness.run(h, budget=b)
        self.assertAlmostEqual(b.used["cost"], 0.5)

    def test_no_valid_answer_at_all_is_an_error_result_with_files(self):
        with tempfile.TemporaryDirectory() as d:
            h = Harness("not json", "not json", "not json", "not json")
            res = h.run(out=d)
            self.assertEqual((res.status, res.hld, res.report), ("error", None, None))
            self.assertIn("InvalidJSON", res.error)
            self.assertEqual(json.loads((Path(d) / "hld.json").read_text())["rows"], [])
            self.assertIn("no answer", (Path(d) / "hld_report.txt").read_text())


class Feedback(unittest.TestCase):
    def report(self, n, errors=0):
        vs = [Violation("rows", None, f"a{i}", f"b{i}", i + 1, float(i + 1), 1, 2) for i in range(n)]
        return Report([{"code": "missing_row", "message": f"row r{i} is not in the order"} for i in range(errors)], vs, 100, sum(v.edges for v in vs),
                      sum(v.weight for v in vs))

    def test_violations_are_heaviest_first_and_budgeted(self):
        fb = feedback(self.report(200), HldConfig(revision_tokens=300))
        lines = [ln for ln in fb.splitlines() if ln.startswith("- rows:")]
        self.assertTrue(0 < len(lines) < 200)
        self.assertIn("a199 (position 1) uses b199", lines[0])                                       # the heaviest
        weights = [float(ln.rsplit("weight ", 1)[1]) for ln in lines]
        self.assertEqual(weights, sorted(weights, reverse=True))
        self.assertRegex(fb, rf"\(\+{200 - len(lines)} lighter violations, \d+ edges, not shown\)")
        self.assertLess(len(fb) // 4, 300 + 200)

    def test_errors_come_first_and_get_at_most_half_the_budget(self):
        fb = feedback(self.report(5, errors=100), HldConfig(revision_tokens=400))
        self.assertLess(fb.index("Structure errors (100):"), fb.index("Order violations"))
        self.assertRegex(fb, r"\(\+\d+ more errors not shown\)")

    def test_nothing_to_report_is_just_the_request(self):
        self.assertEqual(feedback(Report(), HldConfig()), "Your answer has problems. Fix them and answer again with the complete JSON (same schema).\n")


class Outputs(unittest.TestCase):
    def test_hld_json_and_the_violation_report(self):
        with tempfile.TemporaryDirectory() as d:
            h = Harness(WORST, answer(rows=("foundation", "users", "orders")))
            res = h.run(HldConfig(violation_threshold=0.05), out=d)
            out = Path(d)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["hld.json", "hld_input.txt", "hld_report.json", "hld_report.txt"])
            hld = json.loads((out / "hld.json").read_text())
            self.assertEqual((hld["status"], hld["kept"]), ("violations", "revised"))
            self.assertEqual([r["id"] for r in hld["rows"]], ["foundation", "users", "orders"])      # in position order, with names and sizes
            self.assertEqual(hld["rows"][2]["name"], "Place orders")
            self.assertEqual(hld["rows"][2]["trace_blocks"], 3)
            self.assertEqual(hld["rows"][2]["columns"][0], {"id": "db", "name": "Database", "position": 1, "reason": "", "blocks": 1, "changed_blocks": 0})
            self.assertEqual([c["id"] for c in hld["columns"]], ["db", "pay", "api"])
            self.assertEqual(hld["columns"][2]["kind"], "normal")
            self.assertEqual(hld["checks"]["edges_violated"], 1)
            rep = json.loads((out / "hld_report.json").read_text())
            self.assertEqual([v["label"] for v in rep["versions"]], ["initial", "revised"])
            self.assertEqual(rep["versions"][0]["edges_violated"], 6)
            self.assertEqual([(v["source"], v["target"]) for v in rep["final"]["violations"]], [("users", "orders")])
            self.assertEqual(rep["input"]["rows"], 3)
            self.assertEqual(rep["threshold"], 0.05)
            txt = (out / "hld_report.txt").read_text()
            self.assertIn("HLD violations (kept the revised version)", txt)
            self.assertIn("violation: rows: users (position 2) uses orders (position 3)", txt)
            self.assertEqual((out / "hld_input.txt").read_text(), res.rendered.text)


# ---------------------------------------------------------------------------------------------------------------------------
def replay(inp: HldInputs) -> dict:
    """A correct answer for any inputs: dependencies first (DFS post-order), ties by rank / id. Only for the integration test."""
    def order(nodes, deps):
        out, seen = [], set()

        def visit(n, stack=()):
            if n in seen or n in stack:
                return
            for (a, b) in sorted(deps):
                if a == n and b in nodes:
                    visit(b, stack + (n,))
            seen.add(n)
            out.append(n)
        for n in nodes:
            visit(n)
        return out
    rows = order([r.id for r in inp.ranked_rows()], inp.row_deps)
    return {"rows": [{"id": r, "position": i + 1, "reason": "dependencies first", "overview": "It does things.",
                      "columns": [{"id": c, "position": j + 1, "reason": ""}
                                  for j, c in enumerate(order(inp.columns_of(r), inp.col_deps.get(r, {})))]} for i, r in enumerate(rows)],
            "columns": [{"id": c, "responsibility": "Does its part."} for c in sorted(inp.used_columns())]}


class Phase20(unittest.TestCase):
    """The HLD phase on a real (mock-model) Phase 20 run of the test repository."""

    @classmethod
    def setUpClass(cls):
        cls.w = tm.World()
        cls.res = cls.w.run(changed={"api/v1/orders.py::get_order"})
        cls.repo = th.setup_repo()["ctx"]

    def test_inputs_come_from_the_run_directory_and_the_index(self):
        inp = inputs_from_run(self.res.dir, self.repo)
        self.assertEqual([r.id for r in inp.rows], ["orders", "users", "nightly"])
        self.assertEqual([c.id for c in inp.columns], ["shop", "tools"])
        self.assertEqual(inp.column("shop").expected, ("tools",))
        grid = self.res.grid
        self.assertEqual({r: {c: n for c, (n, _) in cs.items()} for r, cs in inp.cells.items()}, grid["cells"])
        self.assertEqual(inp.row("orders").changed_blocks, 1)
        self.assertEqual(inp.row("orders").trigger_summary, "2 untyped")                                # the test repo has no typed triggers
        self.assertEqual(inp.row("orders").triggers, 2)

    def test_end_to_end_with_a_mock_model(self):
        inp = inputs_from_run(self.res.dir, self.repo)
        good = replay(inp)
        self.assertEqual(check(good, inp).errors, [])
        with tempfile.TemporaryDirectory() as d:
            res = Harness(good).run(out=d, inp=inp)
            self.assertIn(res.status, ("ok", "violations"))
            self.assertEqual(res.report.errors, [])
            hld = json.loads((Path(d) / "hld.json").read_text())
            self.assertEqual({r["id"] for r in hld["rows"]}, {"orders", "users", "nightly"})
            for r in hld["rows"]:
                self.assertEqual({c["id"] for c in r["columns"]}, set(inp.columns_of(r["id"])))
            self.assertIn("# Grid", (Path(d) / "hld_input.txt").read_text())


if __name__ == "__main__":
    unittest.main()
