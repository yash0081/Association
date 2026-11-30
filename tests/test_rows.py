"""Phase 18: row model, traces, row checks, trigger groups and shared-function ranking (all deterministic, no LLM)."""
import os
import random
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cards.run import Confirmed  # noqa: E402
from adapter.schema import Edge  # noqa: E402
from edges import EdgeConfig, EdgeSet  # noqa: E402
from facts.triggers import Evidence, Trigger, Triggers  # noqa: E402
from harness.repo import EntryPoint  # noqa: E402
from issues import AcceptedStore  # noqa: E402
from rows import (Row, RowCheckConfig, RowError, RowModel, TraceIndex, TriggerInfo, check_rows, dominance, group_triggers,  # noqa: E402
                  render_groups, shared_candidates, trigger_infos)


def edge(src, dst, kind="call", status="known"):
    return Edge(source=src, target_block=dst, target_external=None, kind=kind, status=status, line=1,
                graphify_relation="", graphify_confidence=None, graphify_confidence_score=None, graphify_context=None)


def graph(*pairs, extra=()):
    return EdgeSet(EdgeConfig(), [edge(a, b) for a, b in pairs] + list(extra))


#   A -> x, y        B -> y, z        x -> w        y -> w, v        C -> q        CRON -> j
BASE = [("A", "x"), ("A", "y"), ("B", "y"), ("B", "z"), ("x", "w"), ("y", "w"), ("y", "v"), ("C", "q"), ("CRON", "j")]
TRIGGERS = {
    "A": TriggerInfo("A", "http_route", 0.5, "/users"), "B": TriggerInfo("B", "http_route", 1.0, "/users"),
    "C": TriggerInfo("C", "http_route", 0.8, "/admin"), "CRON": TriggerInfo("CRON", "scheduled", 0.2, "jobs"),
    "CLI": TriggerInfo("CLI", "cli", 1.0, "tools")}


def model(*rows):
    return RowModel(tuple(Row(*r) if not isinstance(r, Row) else r for r in rows))


def cap(i, *ts, type="capability"):
    return Row(i, i, type, tuple(ts))


def index(*pairs, marked=(), extra=(), hub=()):
    return TraceIndex(graph(*(pairs or BASE), extra=extra), marked, is_hub=lambda b: b in hub)


def types(res):
    return sorted(p.type for p in res.problems)


# ---------------------------------------------------------------------------------------------------------------------------
class Model(unittest.TestCase):
    def test_round_trip_and_lookups(self):
        m = RowModel.from_dict({"rows": [{"id": "r1", "name": "Users", "type": "capability", "triggers": ["A", "B"], "description": "d"},
                                         {"id": "f1", "type": "foundation", "blocks": ["y"]}]})
        self.assertEqual(RowModel.from_dict(m.to_json()), m)
        self.assertEqual(m.marked(), {"y"})
        self.assertEqual([r.id for r in m.traced], ["r1"])
        self.assertEqual(m.rows_of("A"), ("r1",))
        self.assertEqual(m.assigned(), {"A": ("r1",), "B": ("r1",)})
        self.assertEqual(m.get("f1").name, "f1")

    def test_all_problems_in_one_error(self):
        with self.assertRaises(RowError) as cm:
            model(cap("r", "A", "A"), cap("r", "B"), Row("x", "x", "weird"), Row("f", "f", "foundation", ("A",)),
                  Row("c", "c", "capability", (), "", ("y",)))
        msg = str(cm.exception)
        for part in ("duplicate row id 'r'", "listed twice", "type 'weird'", "no triggers", "not marked blocks"):
            self.assertIn(part, msg)

    def test_a_trigger_in_no_row_or_two_rows_is_not_a_model_error(self):
        model(cap("r1", "A"), cap("r2", "A"))                      # that is a check, not a validation

    def test_uncertainty_and_prefix(self):
        self.assertAlmostEqual(TriggerInfo("a/b.py::f", "cli", 0.25).uncertainty, 0.75)
        self.assertEqual(TriggerInfo("a/b.py::f", "cli", 1.7).uncertainty, 0.0)
        self.assertEqual(TriggerInfo("a/b.py::f", "cli", -1).uncertainty, 1.0)
        self.assertEqual(TriggerInfo("a/b.py::f", "cli").prefix, "a")
        self.assertEqual(TriggerInfo("b.py::f", "cli").prefix, ".")
        self.assertEqual(TriggerInfo("a/b.py::f", "http_route", 1, "/users").prefix, "/users")


# ---------------------------------------------------------------------------------------------------------------------------
class Traces(unittest.TestCase):
    def test_bfs_distances_and_union(self):
        ix = index()
        self.assertEqual(ix.of("A"), {"A": 0, "x": 1, "y": 1, "w": 2, "v": 2})
        self.assertEqual(ix.of("B"), {"B": 0, "y": 1, "z": 1, "w": 2, "v": 2})
        self.assertEqual(ix.union(["A", "B"]), {"A", "B", "x", "y", "z", "w", "v"})
        self.assertEqual(ix.row(cap("r", "A", "C")), {"A", "x", "y", "w", "v", "C", "q"})
        self.assertEqual(ix.row(cap("f", type="foundation")), frozenset())

    def test_only_known_edges_of_some_strength_never_into_a_hub(self):
        g = graph(("A", "x"), ("A", "H"), ("H", "h2"), extra=[edge("A", "u", status="ambiguous"), edge("A", "k", kind="containment"),
                                                              edge("x", "A")])
        ix = TraceIndex(g, is_hub=lambda b: b == "H")
        self.assertEqual(set(ix.of("A")), {"A", "x"})                  # H is not entered, ambiguous and containment are not edges
        self.assertEqual(set(TraceIndex(g).of("A")), {"A", "x", "H", "h2"})

    def test_blocks_marked_foundation_are_left_out_and_so_is_what_only_they_reach(self):
        m = model(cap("r1", "A"), cap("r2", "B"), Row("f", "f", "foundation", (), "", ("y",)))
        ix = TraceIndex(graph(*BASE), m.marked())
        self.assertEqual(set(ix.of("A")), {"A", "x", "w"})             # w still through x; v only through y: gone
        self.assertEqual(set(ix.of("B")), {"B", "z"})
        self.assertNotIn("y", ix.row(m.get("r1")))

    def test_a_marked_trigger_stays_in_its_own_trace(self):
        ix = index(marked={"A", "y"})
        self.assertEqual(set(ix.of("A")), {"A", "x", "w"})
        self.assertNotIn("A", index(("B", "A"), marked={"A"}).of("B"))

    def test_deterministic_and_cached(self):
        ix = index()
        self.assertIs(ix.of("A"), ix.of("A"))
        self.assertEqual(list(index().of("A")), list(ix.of("A")))


# ---------------------------------------------------------------------------------------------------------------------------
class Checks(unittest.TestCase):
    def run_check(self, m, pairs=None, extra=(), cfg=None, triggers=TRIGGERS, marked=None, accepted=None):
        ix = TraceIndex(graph(*(pairs or BASE), extra=extra), m.marked() if marked is None else marked)
        return check_rows(m, triggers, ix, cfg, accepted)

    def of_type(self, res, t):
        return [p for p in res.problems if p.type == t]

    def test_unassigned_triggers_group_by_kind_and_prefix(self):
        res = self.run_check(model(cap("r1", "A")))
        un = self.of_type(res, "unassigned")
        self.assertEqual(sorted(p.blocks[0] for p in un), ["B", "C", "CLI", "CRON"])
        self.assertTrue(all(p.impact == 1 and p.confidence == 1.0 and p.subjects == () for p in un))
        by_group = {p.group for p in un}
        self.assertEqual(by_group, {"unassigned:http_route:/users", "unassigned:http_route:/admin", "unassigned:scheduled:jobs",
                                    "unassigned:cli:tools"})
        two = TRIGGERS | {"B2": TriggerInfo("B2", "http_route", 0.9, "/users")}
        res = self.run_check(model(cap("r1", "A", "C", "CRON", "CLI")), triggers=two)
        self.assertEqual([p.blocks for p in self.of_type(res, "unassigned")], [("B",), ("B2",)])
        (issue,) = [i for i in res.ranking.issues if "unassigned" in i.types]       # B and B2: one issue (same group)
        self.assertEqual(issue.severity, 2.0)

    def test_a_trigger_in_two_rows_is_a_duplicate(self):
        res = self.run_check(model(cap("r1", "A", "B", "C", "CRON", "CLI"), cap("r2", "A")))
        d = self.of_type(res, "duplicate")
        self.assertEqual([(p.subjects, p.blocks) for p in d], [(("r1", "r2"), ("A",))])
        self.assertEqual(self.of_type(res, "unassigned"), [])

    def test_a_complete_assignment_has_neither(self):
        res = self.run_check(model(cap("r1", "A", "B"), cap("r2", "C"), cap("s", "CRON", "CLI", type="system")))
        self.assertNotIn("unassigned", types(res))
        self.assertNotIn("duplicate", types(res))

    def test_low_cohesion_when_triggers_share_no_blocks(self):
        res = self.run_check(model(cap("r1", "A", "C")))
        (p,) = self.of_type(res, "low_cohesion")
        self.assertEqual((p.subjects, p.confidence), (("r1",), 1.0))
        self.assertEqual(set(p.blocks), {"A", "x", "y", "w", "v", "C", "q"})
        self.assertEqual(p.impact, 7)

    def test_low_cohesion_is_partial_when_only_some_triggers_link_up(self):
        (p,) = self.of_type(self.run_check(model(cap("r1", "A", "B", "C"))), "low_cohesion")
        self.assertAlmostEqual(p.confidence, 0.5)                      # 2 groups of 3 triggers: (2-1)/(3-1)
        self.assertEqual(p.detail["groups"], 2)

    def test_triggers_that_share_blocks_and_single_trigger_rows_are_cohesive(self):
        self.assertEqual(self.of_type(self.run_check(model(cap("r1", "A", "B"))), "low_cohesion"), [])
        self.assertEqual(self.of_type(self.run_check(model(cap("r1", "A"), cap("r2", "C"))), "low_cohesion"), [])
        chain = [("P", "m"), ("Q", "m"), ("Q", "n"), ("R", "n")]                              # P-Q share m, Q-R share n: one group
        self.assertEqual(self.of_type(self.run_check(model(cap("r", "P", "Q", "R")), pairs=chain), "low_cohesion"), [])

    def test_two_rows_with_heavily_overlapping_traces_are_a_merge_candidate(self):
        pairs = BASE + [("A2", "x"), ("A2", "y")]
        res = self.run_check(model(cap("rA", "A"), cap("rA2", "A2"), cap("rB", "B")), pairs=pairs)
        (p,) = self.of_type(res, "merge_candidate")
        self.assertEqual((p.subjects, set(p.blocks)), (("rA", "rA2"), {"x", "y", "w", "v"}))
        self.assertAlmostEqual(p.confidence, 4 / 6)                    # {A,x,y,w,v} and {A2,x,y,w,v}: 4 common of 6
        self.assertEqual(p.impact, 4)

    def test_merge_threshold_is_the_jaccard_of_the_traces(self):
        m = model(cap("rA", "A"), cap("rB", "B"))                       # {A,x,y,w,v} and {B,y,z,w,v}: 3 common of 7
        self.assertEqual(self.of_type(self.run_check(m), "merge_candidate"), [])
        (p,) = self.of_type(self.run_check(m, cfg=RowCheckConfig(merge_jaccard=3 / 7)), "merge_candidate")
        self.assertAlmostEqual(p.confidence, 3 / 7)
        self.assertEqual(self.of_type(self.run_check(m, cfg=RowCheckConfig(merge_jaccard=0.44)), "merge_candidate"), [])

    def test_marking_the_shared_blocks_removes_the_merge_candidate(self):
        pairs = BASE + [("A2", "x"), ("A2", "y")]
        m = model(cap("rA", "A"), cap("rA2", "A2"), Row("f", "f", "foundation", (), "", ("x", "y")))
        self.assertEqual(self.of_type(self.run_check(m, pairs=pairs), "merge_candidate"), [])

    def test_a_trace_that_runs_into_another_rows_trigger_is_a_cross_row_route(self):
        res = self.run_check(model(cap("rD", "D"), cap("rB", "B")), extra=[edge("D", "B")])
        (p,) = self.of_type(res, "cross_row_route")
        self.assertEqual((p.subjects, p.blocks), (("rD", "rB"), ("B",)))
        res = self.run_check(model(cap("rD", "D", "B")), extra=[edge("D", "B")])         # B is the same row's own trigger: fine
        self.assertEqual(self.of_type(res, "cross_row_route"), [])
        res = self.run_check(model(cap("rD", "D"), cap("rB", "B")), extra=[edge("D", "z")])   # reaching B's callee is not reaching B
        self.assertEqual(self.of_type(res, "cross_row_route"), [])

    def test_cross_row_route_collects_all_handlers_of_one_other_row(self):
        res = self.run_check(model(cap("rD", "D"), cap("rB", "B", "C")), extra=[edge("D", "B"), edge("D", "C")])
        (p,) = self.of_type(res, "cross_row_route")
        self.assertEqual((p.blocks, p.impact), (("B", "C"), 2))

    def test_capability_row_with_only_cron_or_cli_triggers_is_misclassified(self):
        (p,) = self.of_type(self.run_check(model(cap("r", "CRON", "CLI"))), "misclassified")
        self.assertEqual((p.subjects, p.blocks, p.impact), (("r",), ("CLI", "CRON"), 2))
        self.assertEqual(self.of_type(self.run_check(model(cap("r", "CRON", "A"))), "misclassified"), [])
        self.assertEqual(self.of_type(self.run_check(model(cap("r", "CRON", "CLI", type="system"))), "misclassified"), [])
        self.assertEqual(self.of_type(self.run_check(model(cap("r", "CRON", "NOPE"))), "misclassified"), [])   # a trigger we know nothing of
        cfg = RowCheckConfig(system_kinds=("scheduled",))
        self.assertEqual(self.of_type(self.run_check(model(cap("r", "CRON", "CLI")), cfg=cfg), "misclassified"), [])

    def test_a_system_row_that_runs_into_another_row_is_flagged_but_a_capability_row_is_not(self):
        extra = [edge("j", "y")]                                       # the cron job calls y, which the A and B rows also run
        m = model(cap("rA", "A"), cap("rB", "B"), cap("s", "CRON", type="system"))
        res = self.run_check(m, extra=extra)
        ps = {p.subjects: p for p in self.of_type(res, "system_route")}
        self.assertEqual(set(ps), {("s", "rA"), ("s", "rB")})
        self.assertEqual(ps[("s", "rA")].blocks, ("v", "w", "y"))
        as_cap = model(cap("rA", "A"), cap("rB", "B"), cap("s", "CRON"))
        self.assertEqual(self.of_type(self.run_check(as_cap, extra=extra), "system_route"), [])

    def test_system_route_leaves_the_handlers_to_cross_row_route(self):
        m = model(cap("rA", "A"), cap("s", "CRON", type="system"))
        res = self.run_check(m, extra=[edge("j", "A")])
        (r,) = self.of_type(res, "cross_row_route")
        self.assertEqual((r.subjects, r.blocks), (("s", "rA"), ("A",)))
        (s,) = self.of_type(res, "system_route")
        self.assertEqual(s.blocks, ("v", "w", "x", "y"))               # A itself is the other row's trigger
        res = self.run_check(m, extra=[edge("A", "CRON")])                       # the other way round: rA runs into the job
        self.assertEqual([(p.subjects, p.blocks) for p in self.of_type(res, "cross_row_route")], [(("rA", "s"), ("CRON",))])
        self.assertEqual([(p.subjects, p.blocks) for p in self.of_type(res, "system_route")], [(("s", "rA"), ("j",))])   # the job code is shared

    def test_independent_system_row_has_no_problem(self):
        res = self.run_check(model(cap("rA", "A", "B"), cap("rC", "C"), cap("s", "CRON", type="system"), cap("s2", "CLI", type="system")))
        self.assertEqual(types(res), [])
        self.assertEqual(res.ranking.issues, [])

    def test_problems_go_through_the_generic_ranking(self):
        m = model(cap("r1", "A", "C"))
        res = self.run_check(m)
        self.assertEqual(res.ranking.issues[0].types, {"low_cohesion": 1})        # 7 blocks x 1.0
        self.assertEqual(res.ranking.issues[0].severity, 7.0)
        unassigned = [i for i in res.ranking.issues if "unassigned" in i.types]
        self.assertEqual(sorted(i.severity for i in unassigned), [1.0, 1.0, 1.0])  # B (users), CRON, CLI: one issue per group
        self.assertEqual(res.ranking.issues, sorted(res.ranking.issues, key=lambda i: (-i.severity, i.id)))

    def test_accepted_issues_are_filtered_and_come_back_when_the_evidence_changes(self):
        store = AcceptedStore()
        res = self.run_check(model(cap("r1", "A", "C")), accepted=store)
        top = res.ranking.issues[0]
        store.accept(top, "it is fine")
        again = self.run_check(model(cap("r1", "A", "C")), accepted=store)
        self.assertNotIn(top.id, [i.id for i in again.ranking.issues])
        self.assertIn(top.id, [i.id for i in again.ranking.accepted])
        bigger = [*BASE, *[("C", f"n{i}") for i in range(20)]]
        changed = self.run_check(model(cap("r1", "A", "C")), pairs=bigger, accepted=store)
        self.assertIn(top.id, [i.id for i in changed.ranking.issues])
        self.assertTrue(next(i for i in changed.ranking.issues if i.id == top.id).reopened)

    def test_a_row_with_no_trace_and_unknown_triggers_do_not_break_anything(self):
        m = model(cap("empty"), cap("r", "GHOST"), Row("f", "f", "foundation", (), "", ("y",)))
        res = self.run_check(m)
        self.assertEqual(sorted(set(types(res))), ["unassigned"])


# ---------------------------------------------------------------------------------------------------------------------------
class Groups(unittest.TestCase):
    CHANGED = {"y", "q"}

    def groups(self, **kw):
        return {g.key: g for g in group_triggers(TRIGGERS, index(**kw), self.CHANGED)}

    def test_groups_by_kind_and_prefix_with_hand_computed_scores(self):
        g = self.groups()
        self.assertEqual(set(g), {"http_route:/users", "http_route:/admin", "scheduled:jobs", "cli:tools"})
        u = g["http_route:/users"]                                    # union {A,x,y,w,v,B,z}: 7 blocks, y changed, mean uncertainty (0.5+0)/2
        self.assertEqual((u.triggers, u.size, u.changed), (("A", "B"), 7, 1))
        self.assertAlmostEqual(u.uncertainty, 0.25)
        self.assertAlmostEqual(u.score, 7 * 0.25 * (1 + 2 / 7))        # = 2.25
        self.assertAlmostEqual(u.score, 2.25)
        a = g["http_route:/admin"]                                    # {C, q}: 2 blocks, q changed, uncertainty 0.2
        self.assertAlmostEqual(a.score, 2 * 0.2 * (1 + 2 * 0.5))      # = 0.8
        c = g["scheduled:jobs"]                                       # {CRON, j}: 2 blocks, nothing changed, uncertainty 0.8
        self.assertAlmostEqual(c.score, 2 * 0.8 * 1)                  # = 1.6
        self.assertEqual(g["cli:tools"].score, 0.0)                   # certain: no uncertainty

    def test_groups_come_sorted_by_score_with_no_cutoff(self):
        out = group_triggers(TRIGGERS, index(), self.CHANGED)
        self.assertEqual([g.key for g in out], ["http_route:/users", "scheduled:jobs", "http_route:/admin", "cli:tools"])
        many = {f"t{i}": TriggerInfo(f"t{i}", "event", 0.5, f"p{i:02d}") for i in range(200)}
        self.assertEqual(len(group_triggers(many, index())), 200)

    def test_ties_break_by_kind_then_prefix(self):
        t = {"a": TriggerInfo("a", "event", 0.5, "z"), "b": TriggerInfo("b", "cli", 0.5, "y"), "c": TriggerInfo("c", "cli", 0.5, "x")}
        self.assertEqual([g.key for g in group_triggers(t, index(("a", "a1"), ("b", "b1"), ("c", "c1")))], ["cli:x", "cli:y", "event:z"])

    def test_the_trace_excludes_marked_blocks(self):
        u = self.groups(marked={"y"})["http_route:/users"]            # A: {A,x,w}; B: {B,z}: 5 blocks, none changed
        self.assertEqual((u.size, u.changed), (5, 0))
        self.assertAlmostEqual(u.score, 5 * 0.25)

    def test_changed_share_counts_a_shared_block_once(self):
        u = self.groups()["http_route:/users"]
        self.assertAlmostEqual(u.changed_share, 1 / 7)

    def test_the_line_and_the_rendering(self):
        out = group_triggers(TRIGGERS, index(), self.CHANGED)
        self.assertEqual(out[0].line(), "http_route /users | 2 triggers | trace 7 blocks | changed 14% | uncertainty 0.25 | score 2.2")
        text = render_groups(out)
        self.assertTrue(text.startswith("1. http_route /users"))
        self.assertEqual(len(text.splitlines()), 4)

    def test_the_prefix_defaults_to_the_folder(self):
        t = {"svc/jobs/a.py::f": TriggerInfo("svc/jobs/a.py::f", "scheduled", 0.5)}
        self.assertEqual(group_triggers(t, index())[0].prefix, "svc/jobs")

    def test_empty(self):
        self.assertEqual(group_triggers({}, index()), [])


# ---------------------------------------------------------------------------------------------------------------------------
class Shared(unittest.TestCase):
    M = model(cap("rA", "A"), cap("rB", "B"), cap("rC", "C"))

    def cands(self, changed=(), m=None, **kw):
        m = m or self.M
        return shared_candidates(m, TraceIndex(graph(*BASE), m.marked()), set(changed), **kw)

    def test_scores_match_hand_computed_values(self):
        out = {c.block: c for c in self.cands({"y", "q"})}
        self.assertEqual(set(out), {"y", "w", "v"})                    # in two rows' traces; triggers are never candidates
        y = out["y"]                                                   # y is in rows rA, rB; marking it frees y and v (only reached via y)
        self.assertEqual((y.spread, y.rows, y.payoff, y.changed), (2, ("rA", "rB"), 2, 1))
        self.assertAlmostEqual(y.score, 2 * 2 * (1 + 2 * 0.5))         # = 8
        w = out["w"]                                                   # reachable through x as well: only w itself goes
        self.assertEqual((w.spread, w.payoff, w.changed), (2, 1, 0))
        self.assertAlmostEqual(w.score, 2.0)
        self.assertAlmostEqual(out["v"].score, 2.0)

    def test_sorted_by_score_then_block(self):
        self.assertEqual([c.block for c in self.cands({"y", "q"})], ["y", "v", "w"])
        self.assertEqual([c.block for c in self.cands()], ["y", "v", "w"])         # unchanged: y 2*2=4, v 2, w 2
        self.assertEqual([c.block for c in self.cands({"w"})], ["w", "y", "v"])    # w changed: 2*1*(1+2)=6 > y's 2*2=4
        self.assertAlmostEqual(self.cands({"w"})[0].score, 6.0)

    def test_a_block_in_one_rows_trace_is_not_shared(self):
        names = {c.block for c in self.cands()}
        self.assertTrue({"x", "z", "q"}.isdisjoint(names))
        self.assertEqual(self.cands(m=model(cap("rAB", "A", "B"))), [])        # two triggers of one row: spread 1
        self.assertEqual({c.block for c in self.cands(min_spread=1)} >= {"x", "z", "q"}, True)

    def test_spread_counts_rows_not_triggers(self):
        m = model(cap("r1", "A", "B"), cap("r2", "C"))
        self.assertEqual(self.cands(m=m), [])
        m = model(cap("r1", "A", "B"), cap("r2", "A2"))
        ix = TraceIndex(graph(*BASE, ("A2", "y")), m.marked())
        out = {c.block: c for c in shared_candidates(m, ix)}
        self.assertEqual((out["y"].spread, out["y"].rows), (2, ("r1", "r2")))

    def test_marked_blocks_are_not_candidates_and_shrink_the_rest(self):
        m = model(cap("rA", "A"), cap("rB", "B"), Row("f", "f", "foundation", (), "", ("y",)))
        self.assertEqual(self.cands(m=m), [])                           # w only via x for A; B reaches none of it: nothing shared
        m2 = model(cap("rA", "A"), cap("rB", "B"), Row("f", "f", "cross_cutting", (), "", ("w",)))
        self.assertEqual([c.block for c in self.cands(m=m2)], ["y", "v"])         # v: still in both traces, only y goes with it

    def test_unassigned_triggers_and_foundation_rows_do_not_count_toward_spread(self):
        self.assertEqual(self.cands(m=model(cap("rA", "A"))), [])

    def test_payoff_equals_the_shrink_of_the_union_when_marked(self):
        rnd = random.Random(7)
        for _ in range(25):
            n = rnd.randint(4, 14)
            nodes = [f"n{i}" for i in range(n)]
            pairs = [(a, b) for a in nodes for b in nodes if a != b and rnd.random() < 0.18]
            trig = nodes[:rnd.randint(1, 3)]
            ix = TraceIndex(graph(*pairs))
            union = ix.union(trig)
            dom = dominance(ix, trig, {nodes[3]})
            self.assertEqual(set(dom.size), set(union))
            for b in union:
                after = TraceIndex(graph(*pairs), {b}).union(t for t in trig if t != b)
                lost = union - after - ({b} if b in trig else set())
                if b in trig:
                    self.assertEqual(dom.size[b], 1 + len(set(dom.dominated(b)) - {b}))
                    continue
                self.assertEqual(dom.size[b], len(union) - len(after), (pairs, trig, b))
                self.assertEqual(set(dom.dominated(b)), union - after)
                self.assertEqual(dom.changed[b], len({nodes[3]} & set(dom.dominated(b))))
                self.assertTrue(lost >= {b})

    def test_a_trigger_is_never_dominated_by_another_block(self):
        ix = TraceIndex(graph(("A", "B"), ("B", "C"), ("C", "B")))
        dom = dominance(ix, ["A", "B"])
        self.assertEqual(dom.size, {"A": 1, "B": 2, "C": 1})           # B is a trigger: A does not dominate it
        self.assertEqual(dom.dominated("B"), ["B", "C"])

    def test_cycles(self):
        dom = dominance(TraceIndex(graph(("A", "b"), ("b", "c"), ("c", "b"), ("c", "d"))), ["A"])
        self.assertEqual((dom.size["b"], dom.size["c"], dom.size["d"]), (3, 2, 1))

    def test_no_candidates_no_work(self):
        self.assertEqual(shared_candidates(model(), TraceIndex(graph())), [])

    def test_hubs_stay_out_of_the_traces_and_so_of_the_candidates(self):
        m = self.M
        ix = TraceIndex(graph(*BASE), is_hub=lambda b: b == "y")
        self.assertEqual([c.block for c in shared_candidates(m, ix)], [])         # w is only in A's trace now, v in none


# ---------------------------------------------------------------------------------------------------------------------------
class FromRepo(unittest.TestCase):
    def test_trigger_infos_take_confidence_and_group_from_indexing(self):
        ev = Evidence("a.py", 1, "@app.get('/users')")
        facts = SimpleNamespace(triggers=Triggers([
            Trigger("a.py::f", "certain", "http_route", "decorator", ev, 0.95, "k1"),
            Trigger("a.py::f", "likely", "http_route", "decorator", ev, 0.7, "k1"),
            Trigger("t.py::test_f", "certain", "test", "pytest", ev, 0.95, "k2"),
            Trigger("b.py::g", "likely", "unknown", "decorator", ev, 0.6, "k3"),
            Trigger("c.py::h", "root_candidate", "unknown", "none", ev, 0.2, "k4"),
            Trigger("d.py::m", "certain", "cli", "manifest", ev, 0.9, "k5"),
            Trigger("d.py::m", "certain", "test", "pytest", ev, 0.9, "k6")]))
        confirmed = {"b.py::g": Confirmed("b.py::g", "event", "on message", 0.6, "k3", None, "agent")}
        entries = [EntryPoint("a.py::f", "http_route", "certain", "decorator", "@app.get", "/users"),
                   EntryPoint("b.py::g", "event", "confirmed", "agent", "on message", "."),
                   EntryPoint("d.py::m", "cli", "certain", "manifest", "bin", ".")]
        repo = SimpleNamespace(facts=facts, confirmed=confirmed, entries=entries)
        out = trigger_infos(repo)
        self.assertEqual(sorted(out), ["a.py::f", "b.py::g", "d.py::m"])           # no test, no root candidate
        self.assertEqual(out["a.py::f"], TriggerInfo("a.py::f", "http_route", 0.95, "/users"))   # the highest confidence on the block
        self.assertEqual(out["b.py::g"], TriggerInfo("b.py::g", "event", 0.6, "."))              # the agent's typing and confidence
        self.assertEqual(out["d.py::m"].kind, "cli")                               # a block that is also a test counts as the other kind


if __name__ == "__main__":
    unittest.main()
