"""Phase 22: blocks into the cells of hld.json (cells/), with the mock client. No network, no real model.

Hand-built world (every number can be worked out on paper):

    columns      db  pay  api  (tools: a column the HLD does not have)
    HLD (doc order)   foundation[db]   orders[db, pay, api]   users[db, pay, api]
    row covers   foundation {d1}   orders {a1 a2 a3 a4 p1 d2 m1}   users {u1 u2 q1 p1 n1}
    column map   d1 d2 q1 -> db   p1 z1 -> pay   a1 a2 a3 a4 u1 u2 -> api   m1 -> conflict(db|pay)   n1 -> tools
    scope        changed a1 a2 a3 a4 u1 u2 d2 z1 m1 n1       context p1 q1 d1
    edges        a1->a2 (3)  a2->a3 (3)  a1->p1  p1->d2  a1->d1  u1->u2 (2)  u2->u1 (.5)  u1->q1  q1->d1
                 m1->d2 (2)  m1->p1 (1)  z1->p1 (1.5)  z1->d1 (.5)

    natural      d1 foundation/db   p1 orders/pay (+ reference users/pay)   a* orders/api   u* users/api   d2 orders/db   q1 users/db
                 n1 users/tools: not in the HLD       z1: in no row (unreached)       m1: column conflict (ambiguous)
    classifier   m1 candidates orders/db (2), orders/pay (1);  z1 candidates orders/pay (1.5), foundation/db (.5)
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
import test_hld as thld  # noqa: E402
import test_mapper as tm  # noqa: E402
from cells import (ANSWER_SCHEMA, BlockInfo, CellsConfig, CellsInput, Doc, build_items, cell_classifier_prompt, check_answers, inputs_from_run,  # noqa: E402
                   natural_assignment, order_cell, run_cells)
from harness import Budget, MockLLM, Reply  # noqa: E402
from harness.llm import LLMError  # noqa: E402
import hld as hld_pkg  # noqa: E402

PROMPT = """You place code blocks into cells of a design doc grid (row = product flow,
column = component). For each block you get its signature, file, facts, and
the cells of its strongest neighbors. Choose the best cell from the candidates, or
"supporting" if it belongs to no flow (helpers, dead code), or "unsure".
Return JSON: [{block_id, cell | "supporting" | "unsure", reason, also_cells?}]. One-line reasons.
Do not invent cells not in the candidate list.
If a block genuinely implements distinct work for more than one column in the same row (e.g. a column conflict), you may include those extra candidate cell IDs in optional `also_cells` (same row as `cell`, only when worthy of slicing across columns).
"""

BM = {"d1": "db", "d2": "db", "q1": "db", "p1": "pay", "z1": "pay", "a1": "api", "a2": "api", "a3": "api", "a4": "api", "u1": "api", "u2": "api",
      "m1": "conflict(db|pay)", "n1": "tools"}
ROW_BLOCKS = {"foundation": {"d1"}, "orders": {"a1", "a2", "a3", "a4", "p1", "d2", "m1"}, "users": {"u1", "u2", "q1", "p1", "n1"}}
CHANGED = ["a1", "a2", "a3", "a4", "u1", "u2", "d2", "z1", "m1", "n1"]
CONTEXT = ["p1", "q1", "d1"]
EDGES = [("a1", "a2", 3.0), ("a2", "a3", 3.0), ("a1", "p1", 1.0), ("p1", "d2", 1.0), ("a1", "d1", 1.0), ("u1", "u2", 2.0), ("u2", "u1", 0.5),
         ("u1", "q1", 1.0), ("q1", "d1", 1.0), ("m1", "d2", 2.0), ("m1", "p1", 1.0), ("z1", "p1", 1.5), ("z1", "d1", 0.5)]
DIST = {"orders": {"a1": 0, "a2": 1, "a3": 2, "a4": 1, "p1": 1, "d2": 2, "m1": 1}, "users": {"u1": 0, "u2": 1, "q1": 1, "p1": 2, "n1": 1}}


def hld(users_cols=("db", "pay", "api"), rows=("foundation", "orders", "users")):
    cols = {"foundation": ["db"], "orders": ["db", "pay", "api"], "users": list(users_cols)}
    return {"rows": [{"id": r, "name": r.title(), "position": i, "columns": [{"id": c, "name": c.upper(), "position": j} for j, c in enumerate(cols[r], 1)]}
                     for i, r in enumerate(rows, 1)], "columns": []}


def blocks(changed=CHANGED, context=CONTEXT):
    out = {}
    for status, ids in (("changed", changed), ("context", context)):
        for i, b in enumerate(ids):
            out[b] = BlockInfo(b, f"src/{b[0]}.py", b, "function", 10 * i, f"def {b}()", (), False, 0, False, status)
    return out


def world(**kw) -> CellsInput:
    args = dict(hld=hld(), row_blocks={r: set(b) for r, b in ROW_BLOCKS.items()}, block_map=dict(BM), blocks=blocks(), edges=list(EDGES),
                distance={r: dict(d) for r, d in DIST.items()})
    args.update(kw)
    return CellsInput(**args)


def say(*pairs):
    """A classifier reply: [(block, cell, reason)] as the model's JSON array."""
    return Reply(content=json.dumps([{"block_id": b, "cell": c, "reason": r} for b, c, r in pairs]))


class Mock:
    """Answers each request from ``fn(tier, block_ids) -> Reply`` and keeps the requests."""

    def __init__(self, fn, cost=0.0):
        self.fn, self.cost, self.asked = fn, cost, []
        self.llm = MockLLM(responder=self.reply, cfg=th.CFG)

    def reply(self, req):
        text = req.messages[1]["content"]
        ids = [ln[4:] for ln in text.splitlines() if ln.startswith("### ")]
        self.asked.append((req.tier, ids))
        out = self.fn(req.tier, ids)
        if isinstance(out, Reply):
            out.cost = self.cost
        return out


GOOD_MZ = lambda tier, ids: say(*[({"m1": "m1", "z1": "z1"}[b], {"m1": "orders/db", "z1": "orders/pay"}[b], "because") for b in ids])  # noqa: E731


def run(inp=None, llm=None, cfg=None, **kw):
    llm = llm or Mock(GOOD_MZ)
    return asyncio.run(run_cells(llm.llm, inp or world(), cfg, **kw))


def ids(res, cell):
    return [e.block for e in res.cells[cell]]


# ---------------------------------------------------------------------------------------------------------------------------
class Prompt(unittest.TestCase):
    def test_the_prompt_file_has_exactly_the_given_content(self):
        self.assertEqual((ROOT / "prompts" / "cell_classifier.md").read_text(), PROMPT)
        self.assertEqual(cell_classifier_prompt(), PROMPT)


class Natural(unittest.TestCase):
    def setUp(self):
        self.inp = world()
        self.doc = Doc(self.inp.hld)
        self.nat = natural_assignment(self.inp, self.doc)

    def test_doc_order_is_row_position_then_column_position(self):
        self.assertEqual([c.id for c in self.doc.cells], ["foundation/db", "orders/db", "orders/pay", "orders/api", "users/db", "users/pay", "users/api"])
        shuffled = hld()
        shuffled["rows"].reverse()
        shuffled["rows"][1]["columns"].reverse()                                       # the positions decide, not the order in the list
        self.assertEqual([c.id for c in Doc(shuffled).cells], [c.id for c in self.doc.cells])

    def test_a_multi_row_block_has_its_home_in_the_earliest_cell_and_references_elsewhere(self):
        n = self.nat["p1"]
        self.assertEqual(n.rows, ("orders", "users"))
        self.assertEqual([c.id for c in n.cells], ["orders/pay", "users/pay"])
        res = run()
        self.assertEqual(res.home["p1"], "orders/pay")
        home, ref = res.cells["orders/pay"], res.cells["users/pay"]
        self.assertEqual([(e.block, e.home) for e in home if e.block == "p1"], [("p1", True)])
        (r,) = [e for e in ref if e.block == "p1"]
        self.assertEqual((r.home, r.home_cell), (False, "orders/pay"))
        self.assertTrue(r.to_json()["reference"])

    def test_a_row_listed_later_in_the_model_but_earlier_in_the_doc_wins(self):
        inp = world(hld=hld(rows=("foundation", "users", "orders")))                    # doc order is the HLD's, not the row model's
        self.assertEqual(run(inp).home["p1"], "users/pay")

    def test_a_foundation_marked_block_goes_to_the_foundation_row(self):
        self.assertEqual(self.nat["d1"].rows, ("foundation",))
        res = run()
        self.assertEqual(res.home["d1"], "foundation/db")
        self.assertEqual(ids(res, "foundation/db"), ["d1"])
        self.assertTrue(res.cells["foundation/db"][0].context)                          # d1 is a context block, placed but marked
        self.assertNotIn("d1", ids(res, "orders/db"))

    def test_a_marked_block_that_is_also_a_trigger_keeps_the_foundation_home_and_a_reference(self):
        rb = {r: set(b) for r, b in ROW_BLOCKS.items()}
        rb["orders"].add("d1")                                                          # a marked trigger is in its own trace
        res = run(world(row_blocks=rb))
        self.assertEqual(res.home["d1"], "foundation/db")
        self.assertEqual([(e.block, e.home) for e in res.cells["orders/db"] if e.block == "d1"], [("d1", False)])

    def test_a_block_whose_cell_is_not_in_the_hld_is_flagged_and_not_forced_elsewhere(self):
        n = self.nat["n1"]
        self.assertEqual((n.status, n.missing, n.cells), ("not_in_hld", ("users/tools",), ()))
        res = run()
        self.assertNotIn("n1", res.home)
        self.assertTrue(all("n1" not in ids(res, c.id) for c in res.doc.cells))
        self.assertNotIn("n1", [s["block"] for s in res.supporting])
        (p,) = [p for p in res.problems if p["kind"] == "not_in_hld"]
        self.assertEqual((p["block"], p["missing"], p["placed"], p["status"]), ("n1", ["users/tools"], False, "changed"))
        self.assertIn("users/tools", p["reason"])

    def test_a_block_with_only_some_of_its_cells_missing_is_placed_and_the_gap_is_reported(self):
        res = run(world(hld=hld(users_cols=("db", "api"))))                             # users has no pay column: (users, pay) is not in the HLD
        self.assertEqual(res.home["p1"], "orders/pay")
        self.assertNotIn("p1", [e.block for c in res.doc.cells if c.row == "users" for e in res.cells[c.id]])
        (p,) = [p for p in res.problems if p["kind"] == "not_in_hld" and p["block"] == "p1"]
        self.assertEqual((p["missing"], p["placed"]), (["users/pay"], True))

    def test_a_block_whose_row_is_not_in_the_hld_at_all_is_not_placed(self):
        res = run(world(hld=hld(rows=("foundation", "orders"))))
        self.assertTrue({"u1", "u2", "q1", "n1"}.isdisjoint(res.home))
        self.assertEqual({p["block"]: p["placed"] for p in res.problems if p["kind"] == "not_in_hld"},
                         {"u1": False, "u2": False, "q1": False, "n1": False, "p1": True})      # p1 still has orders/pay

    def test_unreached_and_ambiguous_column_blocks_are_left_to_the_classifier(self):
        self.assertEqual((self.nat["z1"].status, self.nat["z1"].flags), ("ambiguous", ("unreached",)))
        self.assertEqual((self.nat["m1"].status, self.nat["m1"].flags), ("ambiguous", ("ambiguous_column",)))
        for b in ("a1", "p1", "d1", "n1"):
            self.assertNotEqual(self.nat[b].status, "ambiguous")

    def test_unmapped_and_a_block_missing_from_the_column_map_are_ambiguous_too(self):
        bm = dict(BM, a4="unmapped")
        del bm["u2"]
        nat = natural_assignment(world(block_map=bm), self.doc)
        self.assertEqual((nat["a4"].flags, nat["u2"].flags), (("ambiguous_column",), ("ambiguous_column",)))


class Ordering(unittest.TestCase):
    def test_dependencies_come_first_inside_a_cell(self):
        res = run()
        order = ids(res, "orders/api")
        self.assertEqual(set(order), {"a1", "a2", "a3", "a4"})
        self.assertLess(order.index("a3"), order.index("a2"))                           # a2 uses a3
        self.assertLess(order.index("a2"), order.index("a1"))                           # a1 uses a2

    def test_ties_go_by_distance_from_the_trigger_then_file_and_line(self):
        res = run()
        self.assertEqual(ids(res, "orders/api"), ["a4", "a3", "a2", "a1"])              # a4 (distance 1) before a3 (2); a3 unlocks a2, then a1
        out, cut = order_cell(["x", "y", "z"], {}, key=lambda b: {"x": (1, "b.py", 5, "x"), "y": (1, "a.py", 9, "y"), "z": (1, "a.py", 2, "z")}[b])
        self.assertEqual((out, cut), (["z", "y", "x"], []))

    def test_edges_to_blocks_outside_the_cell_do_not_matter(self):
        out, cut = order_cell(["a", "b"], {"a": {"outside": 1.0}, "outside": {"b": 1.0}}, key=lambda b: b)
        self.assertEqual((out, cut), (["a", "b"], []))

    def test_a_cycle_is_broken_at_its_weakest_edge_and_recorded(self):
        res = run()
        self.assertEqual(ids(res, "users/api"), ["u2", "u1"])                           # u2->u1 (0.5) is dropped: u1 uses u2 (2.0) is kept
        (p,) = [p for p in res.problems if p["kind"] == "cycle"]
        self.assertEqual((p["cell"], p["source"], p["target"], p["weight"]), ("users/api", "u2", "u1", 0.5))

    def test_a_longer_cycle_loses_only_its_weakest_edge_and_what_hangs_off_it_stays_ordered(self):
        uses = {"a": {"b": 3.0}, "b": {"c": 2.0}, "c": {"a": 1.0, "tail": 9.0}}         # a -> b -> c -> a, and c uses tail (not on the cycle)
        out, cut = order_cell(["a", "b", "c", "tail"], uses, key=lambda b: b)
        self.assertEqual(cut, [("c", "a", 1.0)])
        self.assertEqual(out, ["tail", "c", "b", "a"])                                  # c no longer waits for a; b uses c, a uses b

    def test_references_are_ordered_with_the_cell_s_own_blocks(self):
        res = run()
        self.assertEqual(ids(res, "orders/pay"), ["p1", "z1"])                          # z1 (placed by the classifier) uses p1: p1 first
        self.assertEqual(ids(res, "users/pay"), ["p1"])                                 # the reference is ordered in its own cell


class Classifier(unittest.TestCase):
    def test_candidates_are_the_home_cells_of_the_neighbors_strongest_first(self):
        inp = world()
        doc = Doc(inp.hld)
        nat = natural_assignment(inp, doc)
        home = {b: n.cells[0] for b, n in nat.items() if n.cells}
        items, bare = build_items(inp, doc, {b: n for b, n in nat.items() if n.status == "ambiguous"}, home)
        self.assertEqual(bare, [])
        by = {i.block.id: i for i in items}
        self.assertEqual([(c.cell.id, c.weight) for c in by["m1"].candidates], [("orders/db", 2.0), ("orders/pay", 1.0)])
        self.assertEqual([(c.cell.id, c.weight) for c in by["z1"].candidates], [("orders/pay", 1.5), ("foundation/db", 0.5)])
        self.assertEqual([i.block.id for i in items], ["m1", "z1"])                     # rank (changed 2 x edges 2) is equal: by id

    def test_the_call_is_cheap_tier_with_the_prompt_the_blocks_and_their_candidates(self):
        m = Mock(GOOD_MZ)
        run(llm=m)
        (req,) = m.llm.calls
        self.assertEqual((req.tier, req.schema, req.tools), ("cheap", None, None))
        self.assertEqual(req.messages[0], {"role": "system", "content": PROMPT})
        body = req.messages[1]["content"]
        for needle in ("### m1", "### z1", "signature: def m1()", "file: src/m.py", "changed", "column: ambiguous (conflict(db|pay))",
                       "reached by rows: none", "- orders/db  [Orders / DB]  weight 2", "- orders/pay  [Orders / PAY]  weight 1.5", "via p1 1.5", "via d1 0.5"):
            self.assertIn(needle, body)
        self.assertNotIn("### a1", body)                                                # blocks the rows and columns placed are not asked about
        self.assertEqual(m.llm.log.records[0]["agent"], "cell_classifier")

    def test_a_valid_answer_makes_the_block_a_home_entry_of_that_cell(self):
        res = run()
        self.assertEqual((res.home["m1"], res.home["z1"]), ("orders/db", "orders/pay"))
        e = [e for e in res.cells["orders/db"] if e.block == "m1"][0]
        self.assertEqual((e.home, e.source, e.context), (True, "classifier", False))
        self.assertEqual(res.classifier["calls"], 1)
        self.assertNotIn("m1", ids(res, "orders/api"))

    def test_supporting_and_unsure_answers(self):
        m = Mock(lambda t, ids: say(("m1", "supporting", "a helper"), ("z1", "unsure", "could be either")))
        res = run(llm=m)
        self.assertNotIn("m1", res.home)
        self.assertEqual([(s["block"], s["reason"], s["by"]) for s in res.supporting], [("m1", "a helper", "model")])
        (p,) = [p for p in res.problems if p["kind"] == "unsure"]
        self.assertEqual((p["block"], p["reason"], p["by"]), ("z1", "could be either", "model"))
        self.assertEqual(len(m.asked), 1)                                               # an honest "unsure" is not retried

    def test_an_answer_outside_the_candidates_is_rejected_asked_again_then_escalated(self):
        def fn(tier, ids):
            if tier == "cheap":
                return say(*[(b, "orders/api" if b == "m1" else "orders/pay", "x") for b in ids])         # m1: a real cell, but not a candidate
            return say(("m1", "orders/db", "strong picks"))
        m = Mock(fn)
        res = run(llm=m)
        self.assertEqual(m.asked, [("cheap", ["m1", "z1"]), ("cheap", ["m1"]), ("strong", ["m1"])])        # only the rejected block goes again
        self.assertEqual((res.home["m1"], res.home["z1"]), ("orders/db", "orders/pay"))
        retry = m.llm.calls[1].messages[1]["content"]
        self.assertIn("rejected", retry)
        self.assertIn("'orders/api' is not in the candidate list (orders/db, orders/pay)", retry)
        self.assertNotIn("### z1", retry)
        self.assertEqual([r["purpose"] for r in m.llm.log.records], ["initial", "retry_invalid", "escalated"])
        self.assertEqual((res.classifier["retried"], res.classifier["escalated"]), (1, 1))
        self.assertNotIn("m1", ids(res, "orders/api"))                                  # m1 never went to orders/api

    def test_an_invented_cell_after_the_strong_tier_too_leaves_the_block_unsure_and_unplaced(self):
        m = Mock(lambda t, ids: say(*[(b, "nowhere/at-all", "x") for b in ids]))
        res = run(llm=m)
        self.assertEqual([t for t, _ in m.asked], ["cheap", "cheap", "strong"])
        self.assertEqual(res.home.get("m1"), None)
        self.assertEqual(sorted(p["block"] for p in res.problems if p["kind"] == "unsure"), ["m1", "z1"])
        self.assertTrue(all(p["by"] == "invalid_answer" for p in res.problems if p["kind"] == "unsure"))
        self.assertTrue(all("not in the candidate list" in p["reason"] for p in res.problems if p["kind"] == "unsure"))
        self.assertEqual(res.supporting, [])

    def test_a_missing_block_and_bad_json_are_rejected_too(self):
        ok, bad = check_answers(json.dumps([{"block_id": "m1", "cell": "orders/db", "reason": "r"}]), {"m1": ["orders/db"], "z1": ["orders/pay"]})
        self.assertEqual((ok, bad), ({"m1": ("orders/db", "r")}, {"z1": "no answer for this block"}))
        ok, bad = check_answers("sorry, here you go: nothing", {"m1": ["a/b"]})
        self.assertEqual(ok, {})
        self.assertIn("not a valid JSON array", bad["m1"])
        ok, bad = check_answers("```json\n" + json.dumps([{"block_id": "m1", "cell": " a/b ", "reason": "r"}]) + "\n```", {"m1": ["a/b"]})
        self.assertEqual((ok, bad), ({"m1": ("a/b", "r")}, {}))
        two = json.dumps([{"block_id": "m1", "cell": "a/b", "reason": "r"}, {"block_id": "m1", "cell": "a/c", "reason": "r"}])
        self.assertEqual(check_answers(two, {"m1": ["a/b", "a/c"]})[1], {"m1": "answered with different cells"})
        self.assertEqual(check_answers(json.dumps([{"block_id": "m1", "cell": "a/b", "reason": "r"}, {"block_id": "ghost", "cell": "x", "reason": "r"}]),
                                       {"m1": ["a/b"]})[0], {"m1": ("a/b", "r")})
        self.assertEqual(ANSWER_SCHEMA["type"], "array")

    def test_invalid_json_is_asked_again_on_the_same_tier_then_the_strong_tier(self):
        seq = iter([Reply(content="not json"), Reply(content="[1, 2]"), None])

        def fn(tier, ids):
            r = next(seq)
            return r if r is not None else GOOD_MZ(tier, ids)
        m = Mock(fn)
        res = run(llm=m)
        self.assertEqual([t for t, _ in m.asked], ["cheap", "cheap", "strong"])
        self.assertEqual(res.home["m1"], "orders/db")

    def test_no_retry_when_switched_off(self):
        m = Mock(lambda t, ids: say(*[(b, "nowhere/x", "x") for b in ids]))
        res = run(llm=m, cfg=CellsConfig(retry=False))
        self.assertEqual(len(m.asked), 1)
        self.assertEqual(len([p for p in res.problems if p["kind"] == "unsure"]), 2)

    def test_a_block_with_no_placed_neighbor_is_supporting_without_a_call(self):
        inp = world(blocks={**blocks(), "y1": BlockInfo("y1", "src/y.py", "y1", "function", 0, "def y1()", status="changed")},
                    edges=EDGES + [("y1", "y2", 1.0)])                                  # y2 is not placed
        m = Mock(GOOD_MZ)
        res = run(inp, m)
        self.assertEqual([s["block"] for s in res.supporting], ["y1"])
        self.assertEqual(res.supporting[0]["by"], "no_neighbor")
        self.assertNotIn("### y1", m.llm.calls[0].messages[1]["content"])
        self.assertEqual(res.classifier["no_neighbor"], 1)

    def test_no_ambiguous_block_means_no_call(self):
        inp = world(block_map={**BM, "m1": "db", "z1": "pay"}, row_blocks={**{r: set(b) for r, b in ROW_BLOCKS.items()}, "foundation": {"d1", "z1"}})
        m = Mock(GOOD_MZ)
        run(inp, m)
        self.assertEqual(m.llm.calls, [])

    def test_blocks_are_ranked_and_batched_by_a_token_budget_and_the_budget_stops_the_rest(self):
        m = Mock(lambda t, ids: say(*[(b, "orders/db" if b == "m1" else "orders/pay", "x") for b in ids]), cost=0.5)
        res = run(llm=m, cfg=CellsConfig(batch_tokens=1), budget=Budget(cost=0.5))     # one block per call; the first call spends the whole budget
        self.assertEqual(m.asked, [("cheap", ["m1"])])                                  # rank order: m1 (rank 4, id first), then z1
        self.assertEqual(res.home["m1"], "orders/db")
        self.assertEqual([(s["block"], s["by"]) for s in res.supporting], [("z1", "budget")])
        self.assertIn("budget exhausted", res.supporting[0]["reason"])
        self.assertEqual((res.classifier["batches"], res.classifier["not_reached_by_budget"]), (1, 1))

    def test_higher_edge_count_and_changed_blocks_go_first(self):
        inp = world(blocks={**blocks(), "k1": BlockInfo("k1", "src/k.py", "k1", "function", 0, "def k1()", status="context")},
                    block_map={**BM, "k1": "unmapped"}, edges=EDGES + [("k1", b, 1.0) for b in ("d2", "a2", "a3", "q1", "a4")])
        m = Mock(lambda t, ids: say(*[(b, "supporting", "x") for b in ids]))
        run(inp, m, cfg=CellsConfig(batch_tokens=1))
        self.assertEqual([ids for _, ids in m.asked], [["k1"], ["m1"], ["z1"]])         # k1: context (1) x 5 edges = 5; m1 and z1: changed (2) x 2 = 4

    def test_batch_size_follows_the_token_budget(self):
        small, big = Mock(GOOD_MZ), Mock(GOOD_MZ)
        run(llm=small, cfg=CellsConfig(batch_tokens=1))
        run(llm=big)
        self.assertEqual(len(small.asked), 2)
        self.assertEqual(len(big.asked), 1)

    def test_a_block_too_big_for_the_budget_still_goes_alone_with_its_weakest_candidates_dropped(self):
        m = Mock(lambda t, ids: say(*[(b, "orders/db" if b == "m1" else "orders/pay", "x") for b in ids]))
        res = run(llm=m, cfg=CellsConfig(batch_tokens=1))
        self.assertEqual(res.home["m1"], "orders/db")                                   # the strongest candidate is never dropped
        self.assertNotIn("orders/pay", m.llm.calls[0].messages[1]["content"])           # m1's second candidate did not fit
        self.assertEqual(res.home["z1"], "orders/pay")

    def test_when_no_call_gets_through_the_rest_is_unsure_and_not_tried(self):
        m = Mock(lambda t, ids: LLMError("HTTP 402: no credit"))
        res = run(llm=m, cfg=CellsConfig(batch_tokens=1))
        self.assertEqual(len(m.asked), 3)                                               # the first batch: cheap, cheap, strong; then it stops
        self.assertEqual({p["block"]: p["by"] for p in res.problems if p["kind"] == "unsure"}, {"m1": "call_failed", "z1": "call_failed"})


class Outputs(unittest.TestCase):
    def test_cells_json_has_every_cell_in_doc_order_the_home_map_and_the_problems(self):
        with tempfile.TemporaryDirectory() as d:
            res = run(out_dir=d)
            j = json.loads((Path(d) / "cells.json").read_text())
            self.assertEqual([c["id"] for c in j["cells"]], [c.id for c in res.doc.cells])
            self.assertEqual(j["home"]["p1"], "orders/pay")
            self.assertEqual(j["home"]["m1"], "orders/db")
            self.assertNotIn("n1", j["home"])
            self.assertEqual({p["kind"] for p in j["problems"]}, {"not_in_hld", "cycle"})
            self.assertEqual(j["scope"]["changed"], 10)
            self.assertEqual(j["scope"]["context"], 3)
            users_pay = [c for c in j["cells"] if c["id"] == "users/pay"][0]
            self.assertEqual(users_pay["counts"], {"home": 0, "reference": 1, "context": 1})
            self.assertEqual(users_pay["blocks"][0]["home_cell"], "orders/pay")
            self.assertEqual([c["row_position"] for c in j["cells"]], [1, 2, 2, 2, 3, 3, 3])
            self.assertTrue((Path(d) / "cells_report.txt").read_text().startswith("cells: 13 blocks (10 changed, 3 context)"))
            self.assertIn("problem not_in_hld: n1", (Path(d) / "cells_report.txt").read_text())

    def test_every_block_is_in_exactly_one_place_as_home_or_in_a_list(self):
        res = run()
        inp = world()
        placed = set(res.home)
        listed = {s["block"] for s in res.supporting} | {p["block"] for p in res.problems if p["kind"] == "not_in_hld" and not p["placed"]}
        self.assertEqual(placed | listed, set(inp.blocks))
        self.assertEqual(placed & listed, set())
        self.assertEqual(sum(1 for c in res.doc.cells for e in res.cells[c.id] if e.home), len(res.home))


class Phase20(unittest.TestCase):
    """The loader and the whole phase on a real (mock-model) Phase 20 run, a Phase 21 HLD and a hand-written index output."""

    @classmethod
    def setUpClass(cls):
        cls.w = tm.World()
        cls.changed = "api/v1/orders.py::get_order"
        cls.res = cls.w.run(changed={cls.changed})
        cls.repo = th.setup_repo()["ctx"]
        cls.tmp = Path(tempfile.mkdtemp(prefix="cells-test-"))
        hinp = hld_pkg.inputs_from_run(cls.res.dir, cls.repo)
        h = thld.Harness(thld.replay(hinp))
        h.run(out=cls.tmp, inp=hinp)
        traces = json.loads((cls.res.dir / "rows/final_rows/traces.json").read_text())["rows"]
        cls.context = sorted(set(traces["orders"]) - {cls.changed})[:2]
        (cls.tmp / "changed.json").write_text(json.dumps({"blocks": [{"id": cls.changed, "new_id": cls.changed, "status": "modified"},
                                                                    {"id": "gone.py::old", "new_id": None, "status": "deleted"}]}))
        (cls.tmp / "context.json").write_text(json.dumps({"blocks": [{"changed_id": cls.changed, "context": [{"block_id": b} for b in cls.context + [cls.changed]]}]}))

    def test_the_scope_is_the_changed_blocks_plus_their_context(self):
        inp = inputs_from_run(self.res.dir, self.tmp, self.repo, self.tmp / "hld.json")
        self.assertEqual(sorted(inp.blocks), sorted([self.changed] + self.context))
        self.assertEqual({b: i.status for b, i in inp.blocks.items()}, {self.changed: "changed", **{b: "context" for b in self.context}})
        self.assertEqual([r["id"] for r in inp.hld["rows"]], ["orders", "nightly", "users"])
        self.assertEqual(inp.distance["orders"][self.changed], 0)
        self.assertTrue(inp.blocks[self.changed].signature.startswith("def get_order"))
        self.assertEqual(inp.blocks[self.changed].decorators[0].split("(")[0], "app.get")

    def test_every_block_lands_in_its_cell_and_the_outputs_are_written(self):
        inp = inputs_from_run(self.res.dir, self.tmp, self.repo, self.tmp / "hld.json")
        m = Mock(lambda t, ids: say(*[(b, "supporting", "x") for b in ids]))
        res = run(inp, m, out_dir=self.tmp)
        self.assertEqual(m.llm.calls, [])                                               # the loops placed both blocks: nothing to classify
        self.assertEqual(res.home, {self.changed: "orders/shop", self.context[0]: "orders/shop"})
        self.assertEqual([(e.block, e.context) for e in res.cells["orders/shop"]],           # same distance (0), no edge between them: file, then line
                         [(self.changed, False), (self.context[0], True)])                   # get_order is defined above create_order
        self.assertEqual(res.problems, [])
        j = json.loads((self.tmp / "cells.json").read_text())
        self.assertEqual([c["id"] for c in j["cells"]], ["orders/shop", "nightly/shop", "nightly/tools", "users/shop"])
        self.assertEqual(j["scope"], {"changed": 1, "context": 1, "blocks": 2, "placed_by_rows_and_columns": 2, "ambiguous": 0, "not_in_hld": 0})


class MultiColumnClassifier(unittest.TestCase):
    def test_classifier_also_cells_places_block_across_columns_in_same_row(self):
        from cells.classify import check_answers_full
        # Valid also_cells in the same row are accepted; cross-row entries are filtered out; unknown entries are rejected
        reply = json.dumps([{"block_id": "m1", "cell": "orders/db", "also_cells": ["orders/pay", "users/pay"], "reason": "spans db and pay"}])
        ok, bad = check_answers_full(reply, {"m1": ["orders/db", "orders/pay", "users/pay"]})
        self.assertEqual(bad, {})
        self.assertEqual(ok["m1"], ("orders/db", "spans db and pay", ("orders/pay",)))

        bad_reply = json.dumps([{"block_id": "m1", "cell": "orders/db", "also_cells": ["orders/ghost"], "reason": "bad"}])
        ok2, bad2 = check_answers_full(bad_reply, {"m1": ["orders/db", "orders/pay"]})
        self.assertEqual(ok2, {})
        self.assertIn("also_cells", bad2["m1"])

        # End-to-end through run_cells: m1 lands in BOTH orders/db (home) and orders/pay (reference)
        inp = world()
        def reply_fn(tier, ids):
            ans = []
            for b in ids:
                if b == "m1":
                    ans.append({"block_id": "m1", "cell": "orders/db", "also_cells": ["orders/pay"], "reason": "does db + pay"})
                else:
                    ans.append({"block_id": b, "cell": "supporting", "reason": "helper"})
            return Reply(content=json.dumps(ans))
        res = run(inp, Mock(reply_fn))
        self.assertEqual(res.home["m1"], "orders/db")
        db_m1 = [e for e in res.cells["orders/db"] if e.block == "m1"]
        pay_m1 = [e for e in res.cells["orders/pay"] if e.block == "m1"]
        self.assertEqual(len(db_m1), 1)
        self.assertTrue(db_m1[0].home)
        self.assertEqual(len(pay_m1), 1)
        self.assertFalse(pay_m1[0].home)
        self.assertEqual(pay_m1[0].home_cell, "orders/db")


if __name__ == "__main__":
    unittest.main()
