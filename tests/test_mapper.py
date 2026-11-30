"""Phase 20: both loops side by side (mapper/), with the mock client. No network, no real model.

The repository is the Phase 12 test repo (git branches main/feature; the loops read its index). The row loop gets four hand-picked triggers
(its own repo has none the detector would accept), the column loop the usual folder survey; the mock client answers whichever loop asks
(told apart by the first line of the system prompt).
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_harness as th  # noqa: E402
import test_survey as ts  # noqa: E402
from harness import CallLog, MockLLM, ScopedLLM, json_reply  # noqa: E402
from mapper import MapConfig, build_grid, run_map  # noqa: E402
from mapper import __main__ as cli  # noqa: E402
from rows import RowConfig, TriggerInfo, row_base  # noqa: E402

FINAL = {"summary": "done", "open_risks": []}
ORDERS = [("api/v1/orders.py::get_order", "http_route", 0.5, "/orders"), ("api/v1/orders.py::create_order", "http_route", 0.5, "/orders"),
          ("api/v1/users.py::list_users", "http_route", 0.9, "/users"), ("scripts/nightly.py::main", "scheduled", 0.9, "jobs")]
TRIGS = {b: TriggerInfo(b, k, c, p) for b, k, c, p in ORDERS}
G_ORDERS, G_USERS, G_JOBS = "http_route:/orders", "http_route:/users", "scheduled:jobs"
tc = ts.tc


def rows_script():
    return [tc(("create_row", {"name": "Orders", "type": "capability", "description": "place and read orders"}),
               ("create_row", {"name": "Users", "type": "capability", "description": "list users"}),
               ("create_row", {"name": "Nightly", "type": "system", "description": "cron"})),
            tc(("assign", {"target": G_ORDERS, "row": "orders", "reason": "orders routes"}),
               ("assign", {"target": G_USERS, "row": "users", "reason": "users route"}),
               ("assign", {"target": G_JOBS, "row": "nightly", "reason": "cron job"}))]


def columns_script():
    return [*ts.all_hyps(), ts.write()]


def with_cost(reply, cost):
    return dataclasses.replace(reply, cost=cost)


class World:
    """The two scripts, a responder that tells the loops apart, and a run."""

    def __init__(self, columns=None, rows=None, strong_cost=0.5, cheap_cost=0.1, llm_cls=MockLLM, **llm_kw):
        self.queues = {"columns": list(columns_script() if columns is None else columns), "rows": list(rows_script() if rows is None else rows)}
        self.who: list[tuple[str, str]] = []                    # (loop, tier) in call order
        self.strong_cost, self.cheap_cost = strong_cost, cheap_cost
        self.llm = llm_cls(responder=self.responder, cfg=th.CFG, **llm_kw)

    def responder(self, req):
        loop = "rows" if req.messages[0]["content"].startswith(row_base().strip().split("\n")[0]) else "columns"
        self.who.append((loop, req.tier))
        if req.tier == "cheap":
            reply = json_reply({"proposals": []}) if req.schema_name == "first_pass" else json_reply(ts.EXPLORE)
            return with_cost(reply, self.cheap_cost)
        q = self.queues[loop]
        reply = q.pop(0) if q else json_reply(FINAL)
        return with_cost(reply, self.strong_cost)

    def run(self, cfg=None, changed=(), triggers=TRIGS, root=None, **kw):
        root = root or Path(tempfile.mkdtemp(prefix="mapper-test-"))
        self.root = root
        res = asyncio.run(run_map(self.llm, th.setup_repo()["ctx"], root, cfg or MapConfig(max_cost=100.0, columns={}, rows={}), changed=changed,
                                  row_cfg=RowConfig(shared_score_threshold=3.0, severity_threshold=3.0), row_triggers=triggers, **kw))
        return res

    def calls(self, loop, tier=None):
        return [w for w in self.who if w[0] == loop and (tier is None or w[1] == tier)]


def tree_hash(path: Path) -> str:
    h = hashlib.sha1()
    for p in sorted(path.rglob("*")):
        h.update(str(p.relative_to(path)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------
class Grid(unittest.TestCase):
    """build_grid on a hand-made world.  Components A (normal), B (shared); block map: a1 a2 a3 a4 -> A, b1 b2 z -> B, c1 unmapped,
    x1 in a conflict.  Rows: R1 (capability) covers a1 a2 b1 x1, R2 (system) b1 b2 c1, R3 (foundation) a3.  Changed: a1 b2 and zz (not a block)."""

    BM = {"a1": "A", "a2": "A", "a3": "A", "a4": "A", "b1": "B", "b2": "B", "z": "B", "c1": "unmapped", "x1": "conflict(A|B)"}
    COMPS = [{"id": "A", "name": "Alpha", "kind": "normal", "description": "a"}, {"id": "B", "name": "Beta", "kind": "shared", "description": "b"}]
    ROWS = [{"id": "r1", "name": "R1", "type": "capability", "triggers": ["t1", "t2"], "blocks": {"a1", "a2", "b1", "x1"}},
            {"id": "r2", "name": "R2", "type": "system", "triggers": ["t3"], "blocks": {"b1", "b2", "c1"}},
            {"id": "foundation", "name": "Foundation", "type": "foundation", "triggers": [], "blocks": {"a3"}}]

    def grid(self, **kw):
        return build_grid(self.ROWS, self.COMPS, self.BM, {"a1", "b2", "zz"}, **kw)

    def test_cells_are_block_counts_per_row_and_column(self):
        g = self.grid()
        self.assertEqual(g["cells"], {"r1": {"A": 2, "B": 1}, "r2": {"B": 2}, "foundation": {"A": 1}})
        self.assertEqual([(r["id"], r["blocks"], r["unmapped"], r["triggers"]) for r in g["rows"]], [("r1", 4, 1, 2), ("r2", 3, 1, 1), ("foundation", 1, 0, 0)])
        self.assertEqual(g["rows"][0]["trigger_ids"], ["t1", "t2"])
        self.assertEqual([(c["id"], c["blocks"], c["reached_by_rows"], c["unreached"]) for c in g["columns"]], [("A", 4, 3, 1), ("B", 3, 2, 1)])

    def test_totals_count_each_block_once(self):
        t = self.grid()["totals"]
        self.assertEqual((t["blocks"], t["mapped"], t["unmapped"], t["conflict"]), (9, 7, 1, 1))
        self.assertEqual((t["in_a_row"], t["in_no_row"], t["in_several_rows"]), (7, 2, 1))            # b1 is in R1 and R2
        self.assertEqual(t["cells_nonzero"], 4)

    def test_changed_blocks_per_cell_row_and_column(self):
        g = self.grid()
        self.assertEqual(g["changed_cells"], {"r1": {"A": 1}, "r2": {"B": 1}})
        self.assertEqual([r["changed_blocks"] for r in g["rows"]], [1, 1, 0])
        self.assertEqual([c["changed_blocks"] for c in g["columns"]], [1, 1])
        self.assertNotIn("changed_cells", build_grid(self.ROWS, self.COMPS, self.BM))

    def test_no_components_or_no_rows_still_gives_a_grid(self):
        g = build_grid(self.ROWS, [], {})
        self.assertEqual(g["columns"], [])
        self.assertEqual(g["cells"], {"r1": {}, "r2": {}, "foundation": {}})
        self.assertEqual([r["unmapped"] for r in g["rows"]], [4, 3, 1])
        g = build_grid([], self.COMPS, self.BM)
        self.assertEqual((g["rows"], g["cells"]), ([], {}))
        self.assertEqual([c["unreached"] for c in g["columns"]], [4, 3])
        json.dumps(g)

    def test_the_meta_is_passed_through_and_the_grid_is_plain_json(self):
        g = self.grid(meta={"run": "x"})
        self.assertEqual(g["meta"], {"run": "x"})
        self.assertEqual(json.loads(json.dumps(g)), g)
        self.assertEqual(g["version"], 1)


class Config(unittest.TestCase):
    def test_the_shipped_file(self):
        c = MapConfig.load()
        self.assertEqual((c.max_cost, c.max_tokens, c.columns, c.rows), (4.0, None, {"cost": 2.5}, {"cost": 2.5}))

    def test_a_file_overrides_and_unknown_keys_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.yaml"
            p.write_text("max_cost: 1.5\nmax_tokens: 1000\ncolumns:\n  cost: 0.5\n  steps: 20\nrows:\n  tokens: 5000\n")
            c = MapConfig.load(p)
            self.assertEqual((c.max_cost, c.max_tokens, c.columns, c.rows), (1.5, 1000, {"cost": 0.5, "steps": 20}, {"tokens": 5000}))
            p.write_text("max_cost: null\n")
            self.assertEqual((MapConfig.load(p).max_cost, MapConfig.load(p).columns), (None, {}))
            p.write_text("max_cash: 3\n")
            with self.assertRaisesRegex(ValueError, "unknown keys"):
                MapConfig.load(p)
            p.write_text("rows:\n  money: 3\n")
            with self.assertRaisesRegex(ValueError, "unknown limits"):
                MapConfig.load(p)


class Scoped(unittest.TestCase):
    def test_a_view_logs_to_its_own_log_but_shares_the_client_and_the_concurrency_cap(self):
        base = MockLLM([json_reply({"a": 1}), json_reply({"a": 2})], cfg=th.CFG, max_parallel=3)
        with tempfile.TemporaryDirectory() as d:
            la, lb = CallLog(Path(d) / "a.jsonl", "a"), CallLog(Path(d) / "b.jsonl", "b")
            va, vb = ScopedLLM(base, la), ScopedLLM(base, lb)
            self.assertIs(va._sem, base._sem)
            asyncio.run(va.chat([{"role": "user", "content": "x"}], tier="cheap", agent="loop-a"))
            asyncio.run(vb.chat([{"role": "user", "content": "y"}], tier="strong", agent="loop-b"))
            self.assertEqual([r["agent"] for r in la.records], ["loop-a"])
            self.assertEqual([r["agent"] for r in lb.records], ["loop-b"])
            self.assertEqual(len(base.log.records), 0)
            self.assertEqual(len(base.calls), 2)
            self.assertEqual(len((Path(d) / "a.jsonl").read_text().splitlines()), 1)
            self.assertEqual((la.records[0]["run"], lb.records[0]["run"]), ("a", "b"))


# ---------------------------------------------------------------------------------------------------------------------------
class Orchestration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World()
        cls.index_dir = th.setup_repo()["tmp"]
        cls.before = {n: tree_hash(cls.index_dir / n) for n in ("out", "cache")}
        cls.res = cls.w.run(changed={"api/v1/orders.py::get_order"})

    def test_each_loop_writes_only_under_its_own_directory(self):
        d = self.res.dir
        self.assertEqual(d.parent, self.w.root)
        self.assertEqual(sorted(p.name for p in d.iterdir()), ["columns", "grid.json", "map.json", "rows", "summary.txt"])
        cols, rows = {p.name for p in (d / "columns").iterdir()}, {p.name for p in (d / "rows").iterdir()}
        self.assertTrue({"final", "components", "llm.jsonl", "notes.md"} <= cols, cols)
        self.assertTrue({"final_rows", "rows", "row_actions.jsonl", "llm.jsonl", "notes.md"} <= rows, rows)
        self.assertEqual(cols & rows, {"llm.jsonl", "notes.md"})                                  # only the per-run bookkeeping has the same names
        self.assertFalse(cols & {"final_rows", "rows", "row_actions.jsonl", "row_accepted.json"})
        self.assertFalse(rows & {"final", "components", "actions.jsonl", "accepted.json", "survey.json"})
        self.assertEqual(self.res.columns.survey_obj.run_record.dir, d / "columns")
        self.assertEqual(self.res.rows.out_dir, d / "rows" / "final_rows")
        self.assertEqual(self.res.columns.fix.out_dir, d / "columns" / "final")

    def test_the_index_is_only_read(self):
        self.assertEqual({n: tree_hash(self.index_dir / n) for n in ("out", "cache")}, self.before)

    def test_each_loops_call_log_holds_only_its_own_calls(self):
        for loop in ("columns", "rows"):
            lines = [json.loads(x) for x in (self.res.dir / loop / "llm.jsonl").read_text().splitlines()]
            self.assertEqual(len(lines), len(self.w.calls(loop)))
            self.assertEqual({r["run"] for r in lines}, {f"{self.res.id}/{loop}"})
        self.assertGreater(len(self.w.calls("columns")), 3)
        self.assertGreater(len(self.w.calls("rows")), 1)
        self.assertEqual({t for _, t in self.w.calls("columns")}, {"strong"})                          # the first pass is the rows' only cheap use here
        self.assertEqual({t for _, t in self.w.calls("rows")}, {"strong", "cheap"})

    def test_both_loops_ran_and_finished(self):
        s = self.res.summary
        self.assertEqual({k: s["loops"][k]["status"] for k in s["loops"]}, {"columns": "final", "rows": "complete"})
        self.assertTrue(s["loops"]["rows"]["complete"])
        self.assertEqual(self.res.errors, {})
        self.assertEqual({c["id"] for c in s["components"]}, {"shop", "tools"})
        self.assertEqual({(r["id"], r["type"], r["triggers"]) for r in s["rows"]},
                         {("orders", "capability", 2), ("users", "capability", 1), ("nightly", "system", 1)})

    def test_the_grid_is_the_two_models_crossed(self):
        g = json.loads((self.res.dir / "grid.json").read_text())
        self.assertEqual(g, self.res.grid)
        self.assertEqual([r["id"] for r in g["rows"]], ["orders", "users", "nightly"])
        self.assertEqual([c["id"] for c in g["columns"]], ["shop", "tools"])
        bm = self.res.columns.survey_obj.session.block_map()
        sess = self.res.rows.session
        for r in sess.model.traced:
            trace = sess.index.row(r)
            for c in ("shop", "tools"):
                self.assertEqual(g["cells"][r.id].get(c, 0), sum(1 for b in trace if bm.get(b) == c), (r.id, c))
            self.assertEqual(sum(g["cells"][r.id].values()) + next(x["unmapped"] for x in g["rows"] if x["id"] == r.id), len(trace))
        self.assertGreaterEqual(g["cells"]["orders"]["shop"], 2)                                      # get_order and create_order are under api/ (dir rule -> shop)
        self.assertEqual(g["cells"]["nightly"].get("tools", 0), sum(1 for b in sess.index.row(sess.row_ref("nightly")) if bm.get(b) == "tools"))
        self.assertIn("scripts/nightly.py::main", sess.index.row(sess.row_ref("nightly")))
        self.assertEqual(bm["scripts/nightly.py::main"], "tools")
        self.assertEqual(g["meta"]["columns_status"], "final")
        self.assertEqual(g["meta"]["rows_status"], "complete")
        self.assertEqual(g["meta"]["complete"], {"columns": False, "rows": True})       # the column loop ended on its final JSON with issues left

    def test_changed_blocks_reach_the_grid_and_the_row_loop(self):
        g = self.res.grid
        self.assertEqual(g["totals"]["changed_blocks"], 1)
        self.assertEqual(g["changed_cells"]["orders"], {"shop": 1})
        self.assertEqual({r["id"]: r["changed_blocks"] for r in g["rows"]}, {"orders": 1, "users": 0, "nightly": 0})
        self.assertEqual(self.res.row_loop.session.changed, {"api/v1/orders.py::get_order"})

    def test_budgets_are_separate_children_of_one_root_and_the_ledger_matches_the_call_log(self):
        r = self.res
        self.assertIs(r.budgets["columns"].parent, r.root)
        self.assertIs(r.budgets["rows"].parent, r.root)
        c, rw = r.budgets["columns"].used["cost"], r.budgets["rows"].used["cost"]
        self.assertAlmostEqual(c, 0.5 * len(self.w.calls("columns")))
        self.assertAlmostEqual(rw, 0.5 * len(self.w.calls("rows", "strong")) + 0.1 * len(self.w.calls("rows", "cheap")))
        self.assertAlmostEqual(r.root.used["cost"], c + rw)
        s = r.summary
        self.assertTrue(s["cap"]["ledger_matches_log"])
        self.assertAlmostEqual(s["cap"]["spent_cost"], c + rw)
        self.assertAlmostEqual(s["loops"]["columns"]["cost"], c)
        self.assertAlmostEqual(s["loops"]["rows"]["cost"], rw)

    def test_cost_per_tier_and_per_loop(self):
        s = self.res.summary
        n_strong, n_cheap = sum(1 for _, t in self.w.who if t == "strong"), sum(1 for _, t in self.w.who if t == "cheap")
        self.assertEqual((s["by_tier"]["strong"]["calls"], s["by_tier"]["cheap"]["calls"]), (n_strong, n_cheap))
        self.assertAlmostEqual(s["by_tier"]["strong"]["cost"], 0.5 * n_strong)
        self.assertAlmostEqual(s["by_tier"]["cheap"]["cost"], 0.1 * n_cheap)
        self.assertEqual(set(s["loops"]["columns"]["by_tier"]), {"strong"})
        self.assertEqual(set(s["loops"]["rows"]["by_tier"]), {"strong", "cheap"})
        self.assertEqual(s["loops"]["rows"]["by_tier"]["cheap"]["calls"], n_cheap)
        self.assertGreater(s["by_tier"]["strong"]["tokens_in"], 0)

    def test_the_summary_and_files(self):
        text = (self.res.dir / "summary.txt").read_text()
        self.assertEqual(text.strip(), self.res.report())
        for needle in ("map run " + self.res.id, "of the combined cap $100.00", "columns: final", "rows: complete", "cost per tier (both loops): ",
                       "components (2):", "  shop (normal,", "rows (3):", "  orders (capability, 2 triggers,", "remaining issues, columns:",
                       "remaining issues, rows: 1 open (total severity 2.0)", "grid: 3 rows x 2 columns"):
            self.assertIn(needle, text)
        m = json.loads((self.res.dir / "map.json").read_text())
        self.assertEqual(m["run"], self.res.id)
        self.assertEqual(set(m), {"run", "dir", "index", "cap", "loops", "by_tier", "components", "column_blocks", "rows", "remaining_issues",
                                  "grid", "errors", "seconds"})
        self.assertIsNotNone(m["remaining_issues"]["columns"]["open"])
        self.assertEqual(m["remaining_issues"]["rows"]["open"], 1)                                      # below the row loop's severity threshold (3 here)
        self.assertEqual(m["remaining_issues"]["rows"]["total_severity"], 2.0)
        self.assertIn("low_cohesion", m["remaining_issues"]["rows"]["top"][0])


class Concurrency(unittest.TestCase):
    def test_the_loops_run_at_the_same_time(self):
        w = World(llm_cls=th.SlowMock, max_parallel=4)
        th.SlowMock.in_flight = th.SlowMock.peak = 0
        res = w.run()
        self.assertGreaterEqual(th.SlowMock.peak, 2)                                                  # a column call and a row call were in flight together
        both = res.seconds["both"]
        self.assertLess(both, res.seconds["columns"] + res.seconds["rows"] - 0.05)                      # less than running one after the other
        first = next(i for i, (loop, _) in enumerate(w.who) if loop == "rows")
        last_columns = max(i for i, (loop, _) in enumerate(w.who) if loop == "columns")
        self.assertLess(first, last_columns)                                                            # the calls interleave

    def test_one_concurrency_cap_covers_both_loops(self):
        w = World(llm_cls=th.SlowMock, max_parallel=1)
        th.SlowMock.in_flight = th.SlowMock.peak = 0
        w.run()
        self.assertEqual(th.SlowMock.peak, 1)


def never_ending(n=60):
    return [tc(("note", {"text": f"note {i}"})) for i in range(n)]


class Caps(unittest.TestCase):
    def test_the_combined_cap_stops_both_loops(self):
        w = World(columns=never_ending(), rows=never_ending(), strong_cost=1.0, cheap_cost=0.0)
        res = w.run(MapConfig(max_cost=3.0, columns={}, rows={}), triggers=TRIGS)
        s = res.summary
        self.assertEqual(s["loops"]["columns"]["status"], "budget:cost")
        self.assertEqual(s["loops"]["rows"]["status"], "budget:cost")
        self.assertEqual((s["loops"]["columns"]["stopped_by"], s["loops"]["rows"]["stopped_by"]), ("combined cap", "combined cap"))
        self.assertEqual(s["cap"]["reached"], "cost")
        self.assertGreaterEqual(s["cap"]["spent_cost"], 3.0)
        self.assertLessEqual(s["cap"]["spent_cost"], 3.0 + 2.0)                    # a call in flight when the cap was hit still finishes: at most one per loop
        self.assertLess(len(w.calls("columns")) + len(w.calls("rows")), 10)         # not the 120 notes that were scripted
        self.assertGreaterEqual(len(w.calls("columns")), 1)
        self.assertGreaterEqual(len(w.calls("rows", "strong")), 1)                  # neither loop was starved
        self.assertIn("CAP REACHED (cost)", res.report())
        self.assertTrue((res.dir / "grid.json").exists())                          # the grid is written from whatever the loops had

    def test_the_token_cap_works_the_same_way(self):
        w = World(columns=never_ending(), rows=never_ending())
        res = w.run(MapConfig(max_cost=None, max_tokens=3000, columns={}, rows={}))
        self.assertEqual(res.summary["cap"]["reached"], "tokens")
        self.assertEqual({res.summary["loops"][k]["status"] for k in ("columns", "rows")}, {"budget:tokens"})

    def test_a_loops_own_limit_stops_only_that_loop(self):
        w = World(columns=never_ending(), strong_cost=1.0, cheap_cost=0.0)
        res = w.run(MapConfig(max_cost=50.0, columns={"cost": 2.0}, rows={}))
        s = res.summary["loops"]
        self.assertEqual((s["columns"]["status"], s["columns"]["stopped_by"]), ("budget:cost", "own budget"))
        self.assertEqual((s["rows"]["status"], s["rows"]["stopped_by"]), ("complete", None))
        self.assertIsNone(res.summary["cap"]["reached"])
        self.assertLessEqual(len(w.calls("columns")), 3)
        self.assertEqual(res.budgets["columns"].limit["cost"], 2.0)
        self.assertEqual(res.budgets["rows"].limit["cost"], 50.0)                    # a child is clipped to the root's remainder, not given its own cap

    def test_the_summary_says_when_the_ledger_and_the_log_disagree(self):
        w = World()
        res = w.run()
        res.root.charge(cost=1.0)
        res.summary = {}
        self.assertIn("NOTE: the budget ledger", res.report())


class Failure(unittest.TestCase):
    def test_one_loop_failing_does_not_take_the_other_down(self):
        w = World()
        orig = w.responder

        def boom(req):
            if req.messages[0]["content"].startswith(row_base().strip().split("\n")[0]) and req.tier == "strong":
                raise RuntimeError("the rows exploded")
            return orig(req)
        w.llm.responder = boom
        res = w.run()
        self.assertEqual(set(res.errors), {"rows"})
        self.assertIn("RuntimeError: the rows exploded", res.errors["rows"]["error"])
        self.assertIn("Traceback", res.errors["rows"]["traceback"])
        self.assertEqual(res.summary["loops"]["rows"]["status"], "error")
        self.assertEqual(res.summary["loops"]["columns"]["status"], "final")
        self.assertIsNotNone(res.columns)
        self.assertTrue((res.dir / "grid.json").exists())
        g = res.grid
        self.assertEqual([c["id"] for c in g["columns"]], ["shop", "tools"])
        self.assertEqual((g["meta"]["rows_status"], g["meta"]["complete"]["rows"]), ("error", False))
        self.assertIn("ERROR in rows: RuntimeError", res.report())

    def test_a_loop_that_cannot_even_be_built_is_an_error_too(self):
        w = World()
        with mock.patch("mapper.run.RowLoop", side_effect=ValueError("no rows today")):
            res = w.run()
        self.assertEqual(set(res.errors), {"rows"})
        self.assertEqual(res.summary["loops"]["columns"]["status"], "final")
        self.assertEqual(res.grid["rows"], [])


class LoopError(unittest.TestCase):
    def test_a_failed_model_call_is_reported_with_its_reason(self):
        from harness.llm import LLMError
        w = World()
        orig = w.responder

        def fail(req):
            if req.messages[0]["content"].startswith(row_base().strip().split("\n")[0]) and req.tier == "strong":
                return LLMError("HTTP 402: credits")
            return orig(req)
        w.llm.responder = fail
        res = w.run()
        l = res.summary["loops"]["rows"]
        self.assertEqual(l["status"], "error")
        self.assertIn("HTTP 402: credits", l["error"])
        self.assertEqual(l["call_errors"], ["LLMError: HTTP 402: credits"])
        self.assertEqual(l["errors"], 1)
        self.assertIn("ERROR in rows: ", res.report())
        self.assertIn("failed call in rows: LLMError: HTTP 402: credits", res.report())
        self.assertEqual(res.summary["loops"]["columns"]["status"], "final")


class Warm(unittest.TestCase):
    def test_the_lazy_tables_of_the_index_are_filled_before_the_loops_start(self):
        ctx = th.setup_repo()["ctx"]
        ctx._blocks = ctx._folders = ctx._entries = ctx._paths = None
        seen = {}

        class Spy(MockLLM):
            async def _complete(self, req):
                seen.setdefault("tables", (ctx._blocks is not None, ctx._folders is not None, ctx._entries is not None, ctx._paths is not None))
                return await super()._complete(req)
        World(llm_cls=Spy).run()
        self.assertEqual(seen["tables"], (True, True, True, True))


# ---------------------------------------------------------------------------------------------------------------------------
class Cli(unittest.TestCase):
    """``map <repo> --base --head`` end to end on the test repo (really indexed, really diffed), twice: the second run reuses the cache."""

    def run_cli(self, out, runs, *extra):
        llm = MockLLM(responder=self.reply, cfg=th.CFG)
        buf = io.StringIO()
        with mock.patch.object(cli, "GatewayClient", lambda cfg: llm), contextlib.redirect_stdout(buf):
            code = cli.main([th.setup_repo()["repo"].path, "--base", "main", "--head", "feature", "--index-out", str(out), "--runs", str(runs), *extra])
        return code, buf.getvalue(), llm

    def reply(self, req):
        if req.tier == "cheap":
            return json_reply({"proposals": []} if req.schema_name == "first_pass" else ts.EXPLORE)
        return json_reply(FINAL)

    def test_index_then_both_loops_then_the_summary(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            code, out, llm = self.run_cli(d / "ix", d / "runs", "--max-cost", "1.5")
            self.assertEqual(code, 0)
            self.assertIn("index: ", out)
            self.assertIn("reparsed", out)
            self.assertIn("combined cap $1.50", out)
            (run,) = (d / "runs").iterdir()
            self.assertTrue((run / "grid.json").exists())
            info = json.loads((run / "map.json").read_text())["index"]
            self.assertFalse(info["previous_run"])
            self.assertGreater(info["changed_blocks"], 0)                                   # main..feature: the diff reaches the loops
            self.assertEqual(info["files_from_cache"], 0)
            grid = json.loads((run / "grid.json").read_text())
            self.assertEqual(grid["meta"]["repo"], th.setup_repo()["repo"].path)
            self.assertEqual(grid["totals"]["changed_blocks"], info["changed_blocks"])
            code, out2, _ = self.run_cli(d / "ix", d / "runs")                                  # again: nothing changed, the index is reused
            self.assertEqual(code, 0)
            self.assertEqual(len(list((d / "runs").iterdir())), 2)
            self.assertIn("0 reparsed", out2)
            self.assertIn("edges reused", out2)

    def test_the_default_caps_are_the_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _, out, _ = self.run_cli(d / "ix", d / "runs")
            self.assertIn("combined cap $4.00", out)

    def test_no_api_key_is_exit_code_2(self):
        with tempfile.TemporaryDirectory() as d:
            from harness.llm import LLMError
            buf = io.StringIO()
            with mock.patch.object(cli, "GatewayClient", side_effect=LLMError("no API key")), contextlib.redirect_stderr(buf):
                self.assertEqual(cli.main([th.setup_repo()["repo"].path, "--runs", d, "--index-out", d + "/ix"]), 2)
            self.assertIn("no API key", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
