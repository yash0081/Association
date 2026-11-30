"""Phase 15: the checker (checker/): component graph, each problem type, and the ranked list, on small hand-built graphs whose
expected numbers are derived in the comments. No model, no index: blocks are (id, file, name_path) tuples, edges are triples."""
from __future__ import annotations

import itertools
import math
import random
import sys
import time
import unittest
from collections import namedtuple
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checker import CheckerConfig, ComponentGraph, abstraction_state, check, weighted_edges  # noqa: E402
from components import ComponentModel, apply_rules  # noqa: E402
from issues import AcceptedStore  # noqa: E402

B = namedtuple("B", "id file name_path")


def bid(c: str, i: int) -> str:
    return f"{c.lower()}/m.py::f{i}"


def world(sizes: dict, shared=(), mappings=(), extra_rules=(), outside=(), edges=(), cfg=None, accepted=None):
    """Components ``sizes`` = {id: n blocks}; component C's blocks are ``c/m.py::f1..fn`` (``bid``) and a dir rule maps ``c/`` to C.
    ``outside`` are extra blocks (file, name) in no rule's reach. ``edges`` are (source, target[, weight]) over block ids."""
    blocks = [B(bid(c, i), f"{c.lower()}/m.py", f"f{i}") for c, n in sizes.items() for i in range(1, n + 1)]
    blocks += [B(f"{f}::{n}", f, n) for f, n in outside]
    model = ComponentModel.from_dict({
        "components": [{"id": c, "name": c, "kind": "shared" if c in shared else "normal"} for c in sizes],
        "expected_mappings": [f"{a} -> {b}" for a, b in mappings],
        "rules": [{"component": c, "type": "dir", "pattern": c.lower()} for c in sizes] + list(extra_rules)})
    applied = apply_rules(model, blocks)
    triples = [(e[0], e[1], e[2] if len(e) > 2 else 1.0) for e in edges]
    return model, applied, triples, check(model, applied, triples, cfg, accepted)


def of(result, type):
    return sorted((p for p in result.problems if p.type == type), key=lambda p: p.key)


def link(a, i, b, j, w=1.0):
    return (bid(a, i), bid(b, j), w)


def clique(c, lo, hi, w=1.0):
    return [link(c, i, c, j, w) for i, j in itertools.combinations(range(lo, hi + 1), 2)]


# ---------------------------------------------------------------------------------------------------------------------------
class Graph(unittest.TestCase):
    def test_w_n_out_total_and_internal(self):
        comp = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C", "u": None}
        edges = [("a1", "b1", 1.0), ("a2", "b1", 0.5), ("a1", "b2", 2.0),      # A -> B: W 3.5, N 3
                 ("b1", "a1", 0.25),                                           # B -> A: W 0.25, N 1
                 ("a1", "a2", 1.0), ("b1", "b2", 0.5),                         # internal
                 ("b2", "c1", 1.0),                                            # B -> C
                 ("a1", "u", 9.0), ("u", "c1", 9.0), ("a1", "zzz", 9.0),       # an endpoint without a component: ignored
                 ("a1", "a1", 9.0)]                                            # a self edge: ignored
        g = ComponentGraph(comp, edges)
        self.assertEqual(dict(g.W), {("A", "B"): 3.5, ("B", "A"): 0.25, ("B", "C"): 1.0})
        self.assertEqual(dict(g.N), {("A", "B"): 3, ("B", "A"): 1, ("B", "C"): 1})
        self.assertEqual((g.out_w["A"], g.out_w["B"], g.out_w.get("C", 0)), (3.5, 1.25, 0))
        self.assertEqual((g.in_w["A"], g.in_w["B"], g.in_w["C"]), (0.25, 3.5, 1.0))
        self.assertEqual(g.total, 4.75)
        self.assertEqual((dict(g.internal_w), dict(g.internal_n)), ({"A": 1.0, "B": 0.5}, {"A": 1, "B": 1}))
        self.assertEqual(dict(g.size), {"A": 2, "B": 2, "C": 1})
        self.assertEqual(g.edges_used, 7)
        self.assertEqual(g.cohesion("A"), 1.0 / (1.0 + 3.5 + 0.25))
        self.assertIsNone(ComponentGraph({"x": "X"}, []).cohesion("X"))

    def test_parallel_edges_each_count(self):
        g = ComponentGraph({"a": "A", "b": "B"}, [("a", "b", 1.0), ("a", "b", 1.0)])
        self.assertEqual((g.W[("A", "B")], g.N[("A", "B")]), (2.0, 2))

    def test_block_dependencies_count_both_directions(self):
        g = ComponentGraph({"a": "A", "b": "B", "c": "B", "d": "A"}, [("a", "b", 1.0), ("c", "a", 2.0), ("a", "d", 4.0)])
        self.assertEqual(g.dep["a"], {"B": [3.0, 2]})                         # other components only ...
        self.assertEqual(g.dep["b"], {"A": [1.0, 1]})
        self.assertEqual((g.own["a"], g.own["d"], g.own.get("b", 0.0)), (4.0, 4.0, 0.0))     # ... and the weight inside its own

    def test_weighted_edges_takes_known_positive_strength_edges_between_two_blocks(self):
        from adapter.schema import Edge
        from edges import EdgeConfig
        from edges.build import EdgeSet

        def e(src, tgt, kind="call", status="known", ext=None):
            return Edge(src, tgt, ext, kind, status, 1, "calls", None, None, None)
        es = EdgeSet(EdgeConfig(), [e("a", "b"), e("a", "b", "import"), e("a", "c", "containment"), e("a", None, status="unknown"),
                                    e("a", "a"), e("a", None, status="external", ext="os"), e("b", "c", "type_ref")], [], [])
        self.assertEqual(weighted_edges(es), [("a", "b", 1.0), ("a", "b", 0.2), ("b", "c", 0.6)])


# ---------------------------------------------------------------------------------------------------------------------------
class Unmapped(unittest.TestCase):
    def test_a_block_with_no_rule(self):
        *_, r = world({"A": 2}, outside=[("lib/x.py", "f"), ("lib/x.py", "g"), ("lib/y.py", "h"), ("other/z.py", "k")])
        ps = of(r, "unmapped")
        self.assertEqual([p.blocks for p in ps], [("lib/x.py::f",), ("lib/x.py::g",), ("lib/y.py::h",), ("other/z.py::k",)])
        self.assertTrue(all((p.impact, p.confidence) == (1, 1.0) for p in ps))
        self.assertEqual([p.group for p in ps], ["unmapped:lib", "unmapped:lib", "unmapped:lib", "unmapped:other"])

    def test_one_issue_per_folder(self):
        *_, r = world({"A": 2}, outside=[("lib/x.py", "f"), ("lib/x.py", "g"), ("lib/y.py", "h"), ("other/z.py", "k")])
        self.assertEqual([(i.severity, len(i.blocks)) for i in r.ranking.issues], [(3.0, 3), (1.0, 1)])

    def test_files_in_the_repo_root_group_under_a_dot(self):
        *_, r = world({"A": 1}, outside=[("setup.py", "main")])
        self.assertEqual(of(r, "unmapped")[0].group, "unmapped:.")

    def test_nothing_unmapped_nothing_reported(self):
        *_, r = world({"A": 3, "B": 3})
        self.assertEqual(of(r, "unmapped"), [])


class Conflict(unittest.TestCase):
    def test_a_specificity_tie_between_components(self):
        rules = [{"component": "A", "type": "file", "pattern": "x/*.py"}, {"component": "B", "type": "file", "pattern": "x/m.*"}]
        *_, r = world({"A": 1, "B": 1}, extra_rules=rules, outside=[("x/m.py", "f"), ("x/m.py", "g")])
        ps = of(r, "conflict")
        self.assertEqual([p.blocks for p in ps], [("x/m.py::f",), ("x/m.py::g",)])
        self.assertEqual((ps[0].subjects, ps[0].impact, ps[0].confidence), (("A", "B"), 1, 1.0))
        self.assertEqual(ps[0].group, "conflict:r3+r4")                 # the two tied rules (r1, r2 are the dir rules)
        self.assertEqual(len(r.ranking.issues), 1)                        # both blocks: one issue
        self.assertEqual(r.ranking.issues[0].severity, 2.0)

    def test_tied_rules_of_one_component_are_no_conflict(self):
        rules = [{"component": "A", "type": "file", "pattern": "x/*.py"}, {"component": "A", "type": "file", "pattern": "x/m.*"}]
        *_, r = world({"A": 1}, extra_rules=rules, outside=[("x/m.py", "f")])
        self.assertEqual(of(r, "conflict"), [])


# ---------------------------------------------------------------------------------------------------------------------------
class Divergence(unittest.TestCase):
    """Graph: A->B x3 (W 3), B->C x2 (W 2, expected), A->S x4 (W 4, S shared), C->A x1.
    out(A)=7, out(B)=2, out(C)=1, total=10. For A->B: expected W = 7*2/10 = 1.4, ratio 3/1.4, confidence log2(3/1.4)/3."""
    EDGES = [link("A", 1, "B", 1), link("A", 2, "B", 1), link("A", 3, "B", 2),
             link("B", 1, "C", 1), link("B", 2, "C", 1),
             link("A", 1, "S", 1), link("A", 2, "S", 1), link("A", 3, "S", 2), link("A", 4, "S", 3),
             link("C", 1, "A", 1)]

    def run_(self, **kw):
        kw.setdefault("mappings", [("B", "C")])
        kw.setdefault("shared", ["S"])
        return world({"A": 6, "B": 6, "C": 6, "S": 6}, edges=self.EDGES, **kw)[-1]

    def test_unexpected_dependency(self):
        r = self.run_()
        ps = of(r, "divergence")
        self.assertEqual([p.key for p in ps], ["divergence:A>B"])
        p = ps[0]
        self.assertEqual(p.subjects, ("A", "B"))
        self.assertEqual(p.blocks, tuple(sorted([bid("A", 1), bid("A", 2), bid("A", 3), bid("B", 1), bid("B", 2)])))
        self.assertEqual(p.impact, 5)
        self.assertAlmostEqual(p.confidence, math.log2(3 / 1.4) / 3, places=9)
        self.assertEqual((p.detail["W"], p.detail["N"], p.detail["expected_W"]), (3.0, 3, 1.4))
        self.assertAlmostEqual(r.graph.total, 10.0)

    def test_expected_mappings_shared_targets_and_few_edges_are_exempt(self):
        r = self.run_(mappings=[("B", "C"), ("A", "B")])
        self.assertEqual(of(r, "divergence"), [])                         # A->B is expected now; A->S shared; C->A has N=1
        r = self.run_()
        self.assertNotIn("divergence:A>S", [p.key for p in r.problems])    # shared target
        self.assertNotIn("divergence:C>A", [p.key for p in r.problems])    # N = 1 < 3
        self.assertNotIn("divergence:B>C", [p.key for p in r.problems])    # N = 2 (and expected)

    def test_the_edge_threshold_is_configurable(self):
        r = self.run_(cfg=CheckerConfig(divergence_min_edges=1))
        self.assertIn("divergence:C>A", [p.key for p in r.problems])

    def test_confidence_is_clamped_at_3_bits(self):
        # A->B has W far above the null model: ratio 64 -> log2 = 6 -> clamp 3 -> confidence 1
        edges = [link("A", i, "B", 1) for i in range(1, 5)] + [link("C", 1, "A", 1)] + [link("B", 1, "C", 1)] * 0
        r = world({"A": 5, "B": 5, "C": 5}, edges=edges)[-1]
        p = [p for p in r.problems if p.key == "divergence:A>B"][0]
        # out(A)=4, out(B)=0 -> expected 0 -> infinite ratio -> 1
        self.assertEqual(p.confidence, 1.0)

    def test_a_dependency_no_stronger_than_chance_has_no_confidence_and_is_not_reported(self):
        # A->B x3 (W 3); B->A x3 (W 3): out(A)=out(B)=3, total 6, expected 1.5, ratio 2 -> conf 1/3: reported;
        # make A->B weak against a busy A and B: out(A)=3+27, out(B)=3+27, total=60 -> expected 15 > 3 -> ratio < 1 -> conf 0
        edges = [link("A", i, "B", 1) for i in (1, 2, 3)] + [link("B", i, "A", 1) for i in (1, 2, 3)]
        r = world({"A": 5, "B": 5}, edges=edges)[-1]
        p = [p for p in r.problems if p.key == "divergence:A>B"][0]
        self.assertAlmostEqual(p.confidence, math.log2(2) / 3)
        edges += [link("A", 1, "C", 1, 9.0)] * 3 + [link("B", 1, "D", 1, 9.0)] * 3
        r = world({"A": 5, "B": 5, "C": 5, "D": 5}, mappings=[("A", "C"), ("B", "D")], edges=edges)[-1]
        self.assertNotIn("divergence:A>B", [p.key for p in r.problems])

    def test_direction_matters(self):
        r = self.run_(mappings=[("C", "B")])
        self.assertIn("divergence:A>B", [p.key for p in r.problems])


# ---------------------------------------------------------------------------------------------------------------------------
class LowCohesion(unittest.TestCase):
    """X (5 blocks): 8 internal edges, X->Y x2 -> coh 8/(8+2+0)=0.8.   Y (5): 6 internal, Y->Z x2, in 2 -> 6/10=0.6.
    Z (5): 2 internal, in 2 -> 2/4=0.5.   T (4 blocks) is too small to count.   median(0.8, 0.6, 0.5) = 0.6;
    only Z is below it: confidence (0.6-0.5)/0.6."""
    def edges(self):
        pairs = lambda c, k: [link(c, i, c, j) for i, j in itertools.islice(itertools.combinations(range(1, 6), 2), k)]  # noqa: E731
        return (pairs("X", 8) + pairs("Y", 6) + pairs("Z", 2) + [link("T", 1, "T", 2)] * 3
                + [link("X", 1, "Y", 1), link("X", 2, "Y", 2), link("Y", 1, "Z", 1), link("Y", 2, "Z", 2)])

    def result(self, **kw):
        return world({"X": 5, "Y": 5, "Z": 5, "T": 4}, edges=self.edges(), **kw)[-1]

    def test_only_the_component_below_the_median_is_flagged(self):
        r = self.result()
        ps = of(r, "low_cohesion")
        self.assertEqual([p.subjects for p in ps], [("Z",)])
        self.assertAlmostEqual(ps[0].confidence, (0.6 - 0.5) / 0.6, places=9)
        self.assertEqual((ps[0].impact, len(ps[0].blocks)), (5, 5))
        self.assertEqual((ps[0].detail["cohesion"], ps[0].detail["median"], ps[0].detail["size"]), (0.5, 0.6, 5))
        self.assertEqual(r.graph.cohesion("X"), 0.8)
        self.assertAlmostEqual(r.graph.cohesion("Y"), 0.6)

    def test_small_components_are_neither_flagged_nor_counted_in_the_median(self):
        r = self.result(cfg=CheckerConfig(cohesion_min_size=4))                 # T joins: coh(T) = 3/3 = 1.0; median of 4 = 0.7
        ps = of(r, "low_cohesion")
        self.assertEqual([p.subjects for p in ps], [("Y",), ("Z",)])
        self.assertAlmostEqual(ps[0].confidence, (0.7 - 0.6) / 0.7, places=9)
        self.assertAlmostEqual(ps[1].confidence, (0.7 - 0.5) / 0.7, places=9)

    def test_a_component_without_edges_is_left_out(self):
        r = world({"X": 5, "Y": 5, "Q": 5}, edges=[link("X", 1, "X", 2), link("X", 2, "X", 3), link("Y", 1, "Y", 2)])[-1]
        self.assertEqual(of(r, "low_cohesion"), [])
        self.assertIsNone(r.graph.cohesion("Q"))

    def test_the_spec_has_no_exception_for_shared_components_but_it_is_configurable(self):
        r = self.result(shared=["Z"])
        self.assertEqual([p.subjects for p in of(r, "low_cohesion")], [("Z",)])
        r = self.result(shared=["Z"], cfg=CheckerConfig(cohesion_include_shared=False))      # median of (0.8, 0.6) = 0.7
        self.assertEqual([p.subjects for p in of(r, "low_cohesion")], [("Y",)])
        self.assertAlmostEqual(of(r, "low_cohesion")[0].confidence, (0.7 - 0.6) / 0.7, places=9)


class Absence(unittest.TestCase):
    def test_an_expected_mapping_with_no_edges(self):
        edges = [link("A", 1, "B", 1)]
        r = world({"A": 2, "B": 2, "C": 2}, mappings=[("A", "B"), ("B", "C"), ("C", "A")], edges=edges)[-1]
        ps = of(r, "absence")
        self.assertEqual([p.key for p in ps], ["absence:B>C", "absence:C>A"])
        p = ps[0]
        self.assertEqual((p.subjects, p.blocks, p.impact, p.confidence), (("B", "C"), (), 2.0, 1.0))

    def test_the_direction_is_the_expected_one(self):
        r = world({"A": 2, "B": 2}, mappings=[("A", "B")], edges=[link("B", 1, "A", 1)])[-1]
        self.assertEqual([p.key for p in of(r, "absence")], ["absence:A>B"])

    def test_impact_is_configurable(self):
        r = world({"A": 2, "B": 2}, mappings=[("A", "B")], cfg=CheckerConfig(absence_impact=7))[-1]
        self.assertEqual(r.ranking.issues[0].severity, 7.0)

    def test_a_mapping_to_an_empty_component_is_left_to_the_dead_rule_problem(self):
        r = world({"A": 2, "B": 0}, mappings=[("A", "B")])[-1]
        self.assertEqual(of(r, "absence"), [])
        self.assertEqual([p.key for p in of(r, "dead_rule")], ["dead_rule:r2"])


def world_files(layout: dict, edges=(), **kw):
    """Like ``world`` but with the files spelled out: ``layout`` = {component: {file: n blocks}}, block ids ``<file>::f<i>``, and a
    dir rule maps the folder named after the component (lower case) to it, so every file must live under it."""
    blocks = [B(f"{f}::f{i}", f, f"f{i}") for files in layout.values() for f, n in files.items() for i in range(1, n + 1)]
    model = ComponentModel.from_dict({"components": [{"id": c, "name": c} for c in layout],
                                      "rules": [{"component": c, "type": "dir", "pattern": c.lower()} for c in layout]})
    applied = apply_rules(model, blocks)
    triples = [(e[0], e[1], e[2] if len(e) > 2 else 1.0) for e in edges]
    return check(model, applied, triples, kw.get("cfg"))


def fb(f: str, i: int) -> str:
    return f"{f}::f{i}"


def fclique(f: str, lo: int, hi: int, w: float = 1.0):
    return [(fb(f, i), fb(f, j), w) for i, j in itertools.combinations(range(lo, hi + 1), 2)]


def fcross(f1: str, r1, f2: str, r2, w: float = 1.0):
    return [(fb(f1, i), fb(f2, j), w) for i in r1 for j in r2]


class Split(unittest.TestCase):
    """Two cliques of 6 joined by one edge: 15 + 15 + 1 = 31 edges of weight 1. cross = 1/31; random assignment of sizes (6, 6)
    out of 12: expected_cross = 1 - (30 + 30) / (12 * 11) = 72/132. Relative confidence 1 - (1/31) / (72/132); literal
    (30/31) / (72/132) clamped to 1."""
    REL = 1 - (1 / 31) / (72 / 132)

    @staticmethod
    def two_cliques(f1, f2, bridge=True):
        return fclique(f1, 1, 6) + fclique(f2, 1, 6) + ([(fb(f1, 1), fb(f2, 1), 1.0)] if bridge else [])

    def one(self, r):
        ps = of(r, "split_candidate")
        self.assertEqual(len(ps), 1, [p.summary for p in ps])
        return ps[0]

    # -- step 1: folders, then files ---------------------------------------------------------------------------------------------
    def test_two_weakly_connected_subfolders_split_by_folder(self):
        layout = {"K": {"k/models/m.py": 6, "k/views/v.py": 6}}
        with mock.patch("checker.split.leiden_groups", side_effect=AssertionError("Leiden must not run")):
            r = world_files(layout, self.two_cliques("k/models/m.py", "k/views/v.py"))
        p = self.one(r)
        d = p.detail
        self.assertEqual((d["grouping_method"], d["root"], d["size"]), ("folder", "k", 12))
        self.assertEqual([g["path"] for g in d["groups"]], ["k/models", "k/views"])
        self.assertEqual([(g["block_count"], g["internal_weight"], g["cross_weight"], g["share"]) for g in d["groups"]],
                         [(6, 15.0, 1.0, 0.5)] * 2)
        self.assertEqual(d["other"], {"block_count": 0, "paths": []})
        self.assertAlmostEqual(d["cross"], 1 / 31, places=4)
        self.assertAlmostEqual(d["expected_cross"], 72 / 132, places=4)
        self.assertAlmostEqual(p.confidence, self.REL, places=3)
        self.assertEqual((p.subjects, p.impact, len(p.blocks)), (("K",), 12, 12))
        self.assertIn("by folder", p.summary)

    def test_a_single_flat_folder_with_two_weakly_connected_files_splits_by_file(self):
        layout = {"K": {"k/a.py": 6, "k/b.py": 6}}
        with mock.patch("checker.split.leiden_groups", side_effect=AssertionError("Leiden must not run")):
            r = world_files(layout, self.two_cliques("k/a.py", "k/b.py"))
        d = self.one(r).detail
        self.assertEqual((d["grouping_method"], d["root"]), ("file", "k"))
        self.assertEqual([(g["path"], g["block_count"], g["internal_weight"], g["cross_weight"]) for g in d["groups"]],
                         [("k/a.py", 6, 15.0, 1.0), ("k/b.py", 6, 15.0, 1.0)])

    def test_the_common_root_is_the_deepest_folder_all_files_share(self):
        layout = {"K": {"k/sub/models/m.py": 6, "k/sub/views/v.py": 6}}
        d = self.one(world_files(layout, self.two_cliques("k/sub/models/m.py", "k/sub/views/v.py"))).detail
        self.assertEqual((d["grouping_method"], d["root"], [g["path"] for g in d["groups"]]),
                         ("folder", "k/sub", ["k/sub/models", "k/sub/views"]))

    def test_the_immediate_subfolder_groups_everything_below_it(self):
        layout = {"K": {"k/models/a.py": 3, "k/models/deep/b.py": 3, "k/views/c.py": 6}}
        edges = fclique("k/models/a.py", 1, 3) + fclique("k/models/deep/b.py", 1, 3) + fcross("k/models/a.py", [1], "k/models/deep/b.py", [1]) \
            + fclique("k/views/c.py", 1, 6) + fcross("k/models/a.py", [1], "k/views/c.py", [1])
        d = self.one(world_files(layout, edges)).detail
        self.assertEqual([(g["path"], g["block_count"]) for g in d["groups"]], [("k/models", 6), ("k/views", 6)])

    def test_blocks_directly_in_the_root_folder_fall_into_other(self):
        layout = {"K": {"k/x.py": 3, "k/models/m.py": 6, "k/views/v.py": 6}}
        edges = self.two_cliques("k/models/m.py", "k/views/v.py") + fclique("k/x.py", 1, 3) + fcross("k/x.py", [1], "k/models/m.py", [1])
        d = self.one(world_files(layout, edges)).detail
        self.assertEqual(d["grouping_method"], "folder")
        self.assertEqual([g["path"] for g in d["groups"]], ["k/models", "k/views"])
        self.assertEqual((d["other"]["block_count"], d["other"]["paths"], d["other"]["internal_weight"], d["other"]["cross_weight"]),
                         (3, ["k/x.py"], 3.0, 1.0))
        # parts: 6, 6 and the other bucket (3): expected = 1 - (30 + 30 + 6) / (15 * 14); 2 of 35 edge weights cross
        self.assertAlmostEqual(d["expected_cross"], 1 - 66 / 210, places=4)
        self.assertAlmostEqual(d["cross"], 2 / 35, places=4)

    # -- groups that do not count ------------------------------------------------------------------------------------------------
    def test_a_group_under_5_blocks_goes_to_other_and_is_not_counted(self):
        layout = {"K": {"k/a/m.py": 6, "k/b/m.py": 6, "k/c/m.py": 4}}
        edges = self.two_cliques("k/a/m.py", "k/b/m.py") + fclique("k/c/m.py", 1, 4) + fcross("k/c/m.py", [1], "k/a/m.py", [1])
        d = self.one(world_files(layout, edges)).detail
        self.assertEqual([g["path"] for g in d["groups"]], ["k/a", "k/b"])
        self.assertEqual((d["other"]["block_count"], d["other"]["paths"]), (4, ["k/c/m.py"]))

    def test_only_one_group_of_5_or_more_means_no_folder_split_and_no_leiden_split_either(self):
        layout = {"K": {"k/a/m.py": 6, "k/b/m.py": 4}}
        edges = fclique("k/a/m.py", 1, 6) + fclique("k/b/m.py", 1, 4) + fcross("k/a/m.py", [1], "k/b/m.py", [1])
        self.assertEqual(of(world_files(layout, edges), "split_candidate"), [])     # the 4-block group never counts, by any method

    def test_a_group_under_20_percent_does_not_count(self):
        edges = fclique("k/a/m.py", 1, 24) + fclique("k/b/m.py", 1, 5) + fcross("k/a/m.py", [1], "k/b/m.py", [1])
        self.assertEqual(of(world_files({"K": {"k/a/m.py": 24, "k/b/m.py": 5}}, edges), "split_candidate"), [])      # 5 < 0.2 * 29
        edges = fclique("k/a/m.py", 1, 20) + fclique("k/b/m.py", 1, 5) + fcross("k/a/m.py", [1], "k/b/m.py", [1])
        d = self.one(world_files({"K": {"k/a/m.py": 20, "k/b/m.py": 5}}, edges)).detail                # 5 >= 0.2 * 25
        self.assertEqual([g["block_count"] for g in d["groups"]], [20, 5])

    def test_a_third_group_under_20_percent_is_left_out_of_the_evidence_but_still_counts_in_the_score(self):
        layout = {"K": {"k/a/m.py": 20, "k/b/m.py": 20, "k/c/m.py": 5}}
        edges = fclique("k/a/m.py", 1, 20) + fclique("k/b/m.py", 1, 20) \
            + fclique("k/c/m.py", 1, 5) + fcross("k/a/m.py", [1], "k/b/m.py", [1]) + fcross("k/c/m.py", [1], "k/a/m.py", [1])
        p = self.one(world_files(layout, edges))                                                       # n = 45: need 9
        self.assertEqual([g["path"] for g in p.detail["groups"]], ["k/a", "k/b"])
        self.assertEqual(len(p.blocks), 40)
        self.assertAlmostEqual(p.detail["cross"], 2 / (190 + 190 + 10 + 2), places=4)
        self.assertAlmostEqual(p.detail["expected_cross"], 1 - (2 * 380 + 20) / (45 * 44), places=4)
        self.assertEqual(p.detail["other"]["block_count"], 0)                                          # c has 5 blocks: a part, not "other"

    def test_tightly_connected_subfolders_are_no_split(self):
        # every block of models talks to every block of views: 36 cross edges against 15 + 15 inside: cross 36/66 = expected
        layout = {"K": {"k/models/m.py": 6, "k/views/v.py": 6}}
        edges = self.two_cliques("k/models/m.py", "k/views/v.py", bridge=False) + fcross("k/models/m.py", range(1, 7), "k/views/v.py", range(1, 7))
        with mock.patch("checker.split.leiden_groups", side_effect=AssertionError("two folders qualify: no Leiden")):
            r = world_files(layout, edges)
        self.assertEqual(of(r, "split_candidate"), [])
        # more cross than inside is no better
        edges = fclique("k/models/m.py", 1, 6)[:5] + fclique("k/views/v.py", 1, 6)[:5] + fcross("k/models/m.py", range(1, 7), "k/views/v.py", range(1, 7))
        self.assertEqual(of(world_files(layout, edges), "split_candidate"), [])

    def test_subfolders_without_any_internal_edge_are_not_reported(self):
        layout = {"K": {"k/models/m.py": 6, "k/views/v.py": 6}}
        self.assertEqual(of(world_files(layout, []), "split_candidate"), [])

    def test_small_components_are_not_examined(self):
        layout = {"K": {"k/a/m.py": 5, "k/b/m.py": 4}}
        self.assertEqual(of(world_files(layout, fclique("k/a/m.py", 1, 5) + fclique("k/b/m.py", 1, 4)), "split_candidate"), [])

    # -- step 2: Leiden ----------------------------------------------------------------------------------------------------------
    def test_one_file_with_two_disconnected_clusters_of_functions_splits_by_leiden(self):
        layout = {"K": {"k/m.py": 12}}
        p = self.one(world_files(layout, fclique("k/m.py", 1, 6) + fclique("k/m.py", 7, 12)))
        d = p.detail
        self.assertEqual((d["grouping_method"], d["root"], d["cross"]), ("leiden", None, 0.0))
        self.assertNotIn("other", d)
        self.assertEqual({frozenset(g["blocks"]) for g in d["groups"]},
                         {frozenset(fb("k/m.py", i) for i in range(1, 7)), frozenset(fb("k/m.py", i) for i in range(7, 13))})
        self.assertEqual([(g["block_count"], g["internal_weight"], g["cross_weight"], g["share"]) for g in d["groups"]], [(6, 15.0, 0.0, 0.5)] * 2)
        self.assertEqual(p.confidence, 1.0)
        self.assertIn("by leiden", p.summary)

    def test_leiden_groups_are_never_internally_disconnected(self):
        # three cliques that Louvain-style merging could glue; every Leiden group must be connected in the internal graph
        layout = {"K": {"k/m.py": 20}}
        edges = fclique("k/m.py", 1, 6) + fclique("k/m.py", 7, 12) + fclique("k/m.py", 13, 18) + [(fb("k/m.py", 1), fb("k/m.py", 7), 1.0), (fb("k/m.py", 7), fb("k/m.py", 13), 1.0)]
        p = self.one(world_files(layout, edges))
        adj = {}
        for u, v, _ in edges:
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
        for g in p.detail["groups"]:
            members, seen, todo = set(g["blocks"]), set(), [g["blocks"][0]]
            while todo:
                x = todo.pop()
                if x not in seen:
                    seen.add(x)
                    todo += [y for y in adj.get(x, ()) if y in members]
            self.assertEqual(seen, members)
        self.assertEqual(sorted(g["block_count"] for g in p.detail["groups"]), [6, 6, 6])
        self.assertEqual(p.impact, 18)
        self.assertAlmostEqual(p.detail["cross"], 2 / 47, places=4)
        self.assertAlmostEqual(p.detail["expected_cross"], 1 - 90 / 380, places=4)                    # sizes 6, 6, 6, 1, 1 of 20

    def test_leiden_uses_edge_weights(self):
        # a chain of two heavy pairs-of-cliques: the weak middle edge is where the cut falls
        layout = {"K": {"k/m.py": 12}}
        edges = fclique("k/m.py", 1, 6, 5.0) + fclique("k/m.py", 7, 12, 5.0) + [(fb("k/m.py", 6), fb("k/m.py", 7), 0.1)]
        p = self.one(world_files(layout, edges))
        self.assertAlmostEqual(p.detail["cross"], 0.1 / (75 + 75 + 0.1), places=4)
        self.assertEqual(sorted(g["block_count"] for g in p.detail["groups"]), [6, 6])

    def test_leiden_is_used_when_folders_give_fewer_than_two_groups(self):
        layout = {"K": {"k/models/m.py": 12}}                                                        # one subfolder, one file
        p = self.one(world_files(layout, fclique("k/models/m.py", 1, 6) + fclique("k/models/m.py", 7, 12)))
        self.assertEqual(p.detail["grouping_method"], "leiden")

    def test_a_well_connected_component_is_no_leiden_split(self):
        self.assertEqual(of(world_files({"K": {"k/m.py": 12}}, fclique("k/m.py", 1, 12)), "split_candidate"), [])

    def test_leiden_needs_its_packages_only_when_it_is_reached(self):
        edges = fclique("k/m.py", 1, 6) + fclique("k/m.py", 7, 12)
        with mock.patch.dict(sys.modules, {"leidenalg": None}):
            with self.assertRaises(ImportError) as cm:
                world_files({"K": {"k/m.py": 12}}, edges)
            self.assertIn("pip install leidenalg igraph", str(cm.exception))
            ok = world_files({"K": {"k/a.py": 6, "k/b.py": 6}}, self.two_cliques("k/a.py", "k/b.py"))      # by file: no Leiden involved
        self.assertEqual(self.one(ok).detail["grouping_method"], "file")

    # -- determinism and scoring -------------------------------------------------------------------------------------------------
    def test_same_input_twice_gives_identical_output(self):
        for layout, edges in (({"K": {"k/m.py": 20}}, fclique("k/m.py", 1, 8) + fclique("k/m.py", 9, 16) + fclique("k/m.py", 17, 20)
                               + [(fb("k/m.py", 8), fb("k/m.py", 9), 1.0), (fb("k/m.py", 3), fb("k/m.py", 17), 0.5)]),
                              ({"K": {"k/a.py": 6, "k/b.py": 6}}, self.two_cliques("k/a.py", "k/b.py"))):
            a, b = world_files(layout, edges), world_files(layout, list(edges))
            self.assertEqual(a.to_json(), b.to_json())
            self.assertEqual([p.to_json() for p in a.problems], [p.to_json() for p in b.problems])

    def test_the_seed_comes_from_the_config_and_output_is_stable_across_processes(self):
        import json
        import subprocess
        code = ("import json, sys; sys.path.insert(0, 'tests'); import test_checker as t; "
                "e = t.fclique('k/m.py', 1, 8) + t.fclique('k/m.py', 9, 16) + [(t.fb('k/m.py', 8), t.fb('k/m.py', 9), 1.0)]; "
                "r = t.world_files({'K': {'k/m.py': 16}}, e, cfg=t.CheckerConfig(split_seed=int(sys.argv[1]))); "
                "print(json.dumps([p.to_json() for p in r.problems if p.type == 'split_candidate'], sort_keys=True))")
        root = str(Path(__file__).resolve().parent.parent)
        outs = [subprocess.run([sys.executable, "-c", code, "7"], capture_output=True, text=True, cwd=root, check=True,
                               env={"PYTHONHASHSEED": h, "PATH": "/usr/bin:/bin"}).stdout for h in ("0", "1", "12345")]
        self.assertEqual(len(set(outs)), 1)
        self.assertEqual(json.loads(outs[0])[0]["detail"]["grouping_method"], "leiden")
        self.assertEqual(CheckerConfig().split_seed, 0)

    def test_both_confidence_formulas_are_available(self):
        layout = {"K": {"k/a.py": 6, "k/b.py": 6}}
        edges = self.two_cliques("k/a.py", "k/b.py")
        self.assertAlmostEqual(self.one(world_files(layout, edges)).confidence, self.REL, places=3)
        self.assertEqual(self.one(world_files(layout, edges, cfg=CheckerConfig(split_confidence="literal"))).confidence, 1.0)

    def test_blocks_of_other_components_do_not_take_part(self):
        layout = {"K": {"k/a.py": 6, "k/b.py": 6}, "O": {"o/m.py": 12}}
        edges = self.two_cliques("k/a.py", "k/b.py") + [(fb("k/a.py", i), fb("o/m.py", i), 1.0) for i in range(1, 13)]
        d = self.one(world_files(layout, edges)).detail
        self.assertAlmostEqual(d["cross"], 1 / 31, places=4)
        self.assertEqual([g["cross_weight"] for g in d["groups"]], [1.0, 1.0])

    def test_unrelated_problem_types_are_untouched_by_the_grouping(self):
        layout = {"K": {"k/a.py": 6, "k/b.py": 6}}
        r = world_files(layout, self.two_cliques("k/a.py", "k/b.py"))
        self.assertEqual({p.type for p in r.problems}, {"split_candidate"})


class Misplaced(unittest.TestCase):
    """A1 has 3 edges to D (weight 1 each) and 1 edge inside A: dep(A1, D)=3, dep(A1, A)=1, confidence log2(3)/2."""
    def edges(self):
        return [link("A", 1, "D", 1), link("A", 1, "D", 2), link("D", 3, "A", 1), link("A", 1, "A", 2)]

    def test_a_block_pulled_towards_another_component(self):
        *_, r = world({"A": 6, "D": 6}, edges=self.edges())
        ps = of(r, "misplaced")
        self.assertEqual([p.key for p in ps], [f"misplaced:{bid('A', 1)}"])
        p = ps[0]
        self.assertEqual((p.subjects, p.blocks, p.impact, p.group), (("A", "D"), (bid("A", 1),), 1, "misplaced:A>D"))
        self.assertAlmostEqual(p.confidence, math.log2(3) / 2, places=9)
        self.assertEqual((p.detail["dep_best"], p.detail["dep_own"], p.detail["edges_to_best"]), (3.0, 1.0, 3))

    def test_edge_weights_not_counts_decide_dep(self):
        edges = [link("A", 1, "D", 1, 0.5), link("A", 1, "D", 2, 0.5), link("A", 1, "D", 3, 1.0), link("A", 1, "A", 2, 1.0)]
        p = of(world({"A": 6, "D": 6}, edges=edges)[-1], "misplaced")[0]
        self.assertAlmostEqual(p.confidence, math.log2(2.0 / 1.0) / 2)                     # dep(D)=2, dep(A)=1

    def test_confidence_is_clamped_at_2_bits(self):
        edges = [link("A", 1, "D", i, 1.0) for i in range(1, 6)] + [link("A", 1, "A", 2, 0.5)]          # ratio 10 -> log2 3.3 -> 1
        self.assertEqual(of(world({"A": 6, "D": 6}, edges=edges)[-1], "misplaced")[0].confidence, 1.0)

    def test_a_block_with_no_edge_inside_its_own_component_gets_full_confidence(self):
        edges = [link("A", 1, "D", i) for i in range(1, 4)]
        self.assertEqual(of(world({"A": 6, "D": 6}, edges=edges)[-1], "misplaced")[0].confidence, 1.0)

    def test_fewer_than_three_edges_or_a_stronger_home_is_not_misplaced(self):
        two = [link("A", 1, "D", 1), link("A", 1, "D", 2)]
        self.assertEqual(of(world({"A": 6, "D": 6}, edges=two)[-1], "misplaced"), [])
        home = [link("A", 1, "D", 1), link("A", 1, "D", 2), link("A", 1, "D", 3)] + [link("A", 1, "A", i) for i in (2, 3, 4)]
        self.assertEqual(of(world({"A": 6, "D": 6}, edges=home)[-1], "misplaced"), [])       # 3 vs 3: log2(1) = 0

    def test_the_best_other_component_wins(self):
        edges = ([link("A", 1, "D", i) for i in (1, 2, 3)] + [link("A", 1, "E", i, 2.0) for i in (1, 2, 3)] + [link("A", 1, "A", 2)])
        p = of(world({"A": 6, "D": 6, "E": 6}, edges=edges)[-1], "misplaced")[0]
        self.assertEqual((p.subjects, p.detail["dep_best"]), (("A", "E"), 6.0))
        self.assertAlmostEqual(p.confidence, 1.0)                                        # log2(6) clamps to 2 bits

    def test_a_shared_target_is_skipped_unless_configured(self):
        edges = [link("A", 1, "S", i) for i in (1, 2, 3)]
        self.assertEqual(of(world({"A": 6, "S": 6}, shared=["S"], edges=edges)[-1], "misplaced"), [])
        r = world({"A": 6, "S": 6}, shared=["S"], edges=edges, cfg=CheckerConfig(misplaced_skip_shared_target=False))[-1]
        self.assertEqual(len(of(r, "misplaced")), 1)

    def test_misplaced_blocks_of_one_pair_merge_into_one_issue(self):
        edges = [link("A", 1, "D", j) for j in (1, 2, 3)] + [link("A", 2, "D", j) for j in (4, 5, 6)] + [link("A", 3, "D", j) for j in (1, 2, 3)]
        r = world({"A": 6, "D": 6}, edges=edges)[-1]
        mp = of(r, "misplaced")
        self.assertEqual(len(mp), 3)
        issue = next(i for i in r.ranking.issues if "misplaced" in i.types)
        self.assertEqual(issue.types["misplaced"], 3)
        self.assertEqual(sum(p.sev for p in mp), 3.0)                                       # no edge inside A: confidence 1 each


class DeadRule(unittest.TestCase):
    def test_a_rule_matching_no_blocks(self):
        extra = [{"id": "ghost", "component": "A", "type": "dir", "pattern": "nowhere"}, {"component": "A", "type": "sym", "pattern": "Nope*"}]
        *_, r = world({"A": 2}, extra_rules=extra)
        ps = of(r, "dead_rule")
        self.assertEqual([p.key for p in ps], ["dead_rule:ghost", "dead_rule:r3"])
        self.assertEqual((ps[0].subjects, ps[0].blocks, ps[0].impact, ps[0].confidence), (("A",), (), 2.0, 1.0))
        self.assertEqual(ps[0].detail, {"rule": "ghost", "type": "dir", "pattern": "nowhere"})

    def test_a_live_rule_is_not_dead(self):
        self.assertEqual(of(world({"A": 2})[-1], "dead_rule"), [])


class Abstraction(unittest.TestCase):
    def test_share_of_blocks_in_shared_components(self):
        model, applied, _, r = world({"A": 4, "S": 2, "T": 1}, shared=["S", "T"], outside=[("lib/x.py", "f"), ("lib/x.py", "g")])
        self.assertEqual(abstraction_state(model, applied), {"shared_blocks": 3, "blocks": 9, "percent": 33.33, "text": "shared 33% of blocks"})
        self.assertIn("shared 33% of blocks", r.status_line())

    def test_no_blocks(self):
        model, applied, _, r = world({"A": 0})
        self.assertEqual(r.abstraction["percent"], 0.0)

    def test_status_line_joins_the_issue_status_and_the_abstraction(self):
        _, _, _, r = world({"A": 2}, outside=[("lib/x.py", "f")])
        self.assertEqual(r.status_line(), "1 open issues, top severity 1.0, shared 0% of blocks")


# ---------------------------------------------------------------------------------------------------------------------------
class Ranking(unittest.TestCase):
    def test_one_check_ranks_every_problem_type_together(self):
        rules = [{"id": "ghost", "component": "A", "type": "dir", "pattern": "nowhere"}]
        *_, r = world({"A": 6, "B": 6}, mappings=[("B", "A")], extra_rules=rules, outside=[("lib/x.py", "f")],
                      edges=[link("A", i, "B", i) for i in (1, 2, 3)])
        kinds = {p.type for p in r.problems}
        self.assertTrue({"unmapped", "divergence", "absence", "dead_rule"} <= kinds)
        sevs = [i.severity for i in r.ranking.issues]
        self.assertEqual(sevs, sorted(sevs, reverse=True))
        text = r.ranking.render()
        self.assertEqual(text.count("evidence blocks:") <= 5, True)

    def test_an_accepted_issue_stays_hidden_until_its_evidence_changes(self):
        edges = [link("A", i, "B", i) for i in (1, 2, 3)]
        *_, r1 = world({"A": 6, "B": 6}, edges=edges)
        issue = next(i for i in r1.ranking.issues if "divergence" in i.types)
        store = AcceptedStore()
        store.accept(issue)
        *_, r2 = world({"A": 6, "B": 6}, edges=edges, accepted=store)
        self.assertNotIn(issue.id, [i.id for i in r2.ranking.issues])
        self.assertIn("1 accepted hidden", r2.status_line())
        more = edges + [link("A", i, "B", i) for i in (4, 5, 6)]                          # 6 + 6 of 12 endpoint blocks vs 3 + 3 of 6
        *_, r3 = world({"A": 6, "B": 6}, edges=more, accepted=store)
        self.assertIn("i-" + issue.id[2:], [i.id for i in r3.ranking.issues])               # similarity 0.5 < 0.7: back

    def test_expand_issue_gives_full_evidence(self):
        *_, r = world({"A": 6, "B": 6}, edges=[link("A", i, "B", i) for i in (1, 2, 3)])
        issue = next(i for i in r.ranking.issues if "divergence" in i.types)
        text = r.ranking.expand(issue.id)
        for b in issue.blocks:
            self.assertIn(b, text)
        self.assertIn("sample_edges", text)

    def test_the_result_serialises(self):
        import json
        *_, r = world({"A": 6, "B": 6}, edges=[link("A", i, "B", i) for i in (1, 2, 3)], outside=[("lib/x.py", "f")])
        j = json.loads(json.dumps(r.to_json()))
        self.assertEqual(j["problems_by_type"]["unmapped"], 1)
        self.assertEqual(j["graph"]["W"], [{"from": "A", "to": "B", "W": 3.0, "N": 3}])
        self.assertEqual(j["status"], r.status_line())

    def test_identical_input_gives_identical_output(self):
        edges = ([link("K", i, "K", j) for i, j in itertools.combinations(range(1, 7), 2)] + [link("K", i, "K", j) for i, j in itertools.combinations(range(7, 13), 2)]
                 + [link("K", 1, "O", 1)] * 3)
        a = world({"K": 12, "O": 6}, edges=edges, outside=[("lib/x.py", "f")])[-1]
        b = world({"K": 12, "O": 6}, edges=list(edges), outside=[("lib/x.py", "f")])[-1]
        self.assertEqual(a.to_json(), b.to_json())
        self.assertEqual(a.ranking.render(), b.ranking.render())


# ---------------------------------------------------------------------------------------------------------------------------
class Speed(unittest.TestCase):
    FLAT = ("c1", "c2")                       # these components keep all their blocks in one file: split detection falls back to Leiden

    def synthetic(self, n=50_000, k=20, seed=11):
        """k components of n/k blocks, each made of 4 dense subgroups that sit in 4 subfolders (two components are one flat file
        instead); ~100k edges (2 per block): mostly inside subgroups, some between them, some across components (a ring, plus a few
        against the expected mappings), a bit of noise; 2% of blocks unmapped."""
        rnd = random.Random(seed)
        per = n // k
        quarter = per // 4
        sizes = [f"c{i}" for i in range(k)]

        def idf(c, j):
            f = f"{c}/m.py" if c in self.FLAT else f"{c}/q{min((j - 1) // quarter, 3)}/m.py"
            return f"{f}::f{j}"
        blocks = [B(idf(c, j), idf(c, j).split("::")[0], f"f{j}") for c in sizes for j in range(1, per + 1)]
        blocks += [B(f"lib/m{j // 100}.py::f{j}", f"lib/m{j // 100}.py", f"f{j}") for j in range(1000)]
        model = ComponentModel.from_dict({
            "components": [{"id": c, "name": c, "kind": "shared" if c == "c0" else "normal"} for c in sizes],
            "expected_mappings": [f"c{i} -> c{(i + 1) % k}" for i in range(k)],
            "rules": [{"component": c, "type": "dir", "pattern": c} for c in sizes]})
        edges = []
        for ci in range(k):
            c = f"c{ci}"
            for _ in range(4500):
                g = rnd.randrange(4) * quarter
                edges.append((idf(c, g + rnd.randrange(1, quarter)), idf(c, g + rnd.randrange(1, quarter)), 1.0))
            for _ in range(200):
                edges.append((idf(c, rnd.randrange(1, per)), idf(c, rnd.randrange(1, per)), 0.4))
            nxt = f"c{(ci + 1) % k}"
            for _ in range(250):
                edges.append((idf(c, rnd.randrange(1, per)), idf(nxt, rnd.randrange(1, per)), 1.0))
            other = f"c{rnd.randrange(k)}"
            for _ in range(40):
                edges.append((idf(c, rnd.randrange(1, per)), idf(other, rnd.randrange(1, per)), 0.6))
        return model, apply_rules(model, blocks), edges

    def test_full_rerun_on_50k_blocks_in_about_two_seconds(self):
        model, applied, edges = self.synthetic()
        self.assertEqual(applied.counts()["blocks"], 51_000)
        self.assertGreater(len(edges), 99_000)
        best, result = 99.0, None
        for _ in range(2):
            t = time.perf_counter()
            result = check(model, applied, edges)
            best = min(best, time.perf_counter() - t)
        self.assertLess(best, 2.0, f"check took {best:.2f}s for {len(edges)} edges")
        kinds = {p.type for p in result.problems}
        self.assertTrue({"unmapped", "divergence", "split_candidate", "misplaced"} <= kinds, kinds)
        methods = {p.subjects[0]: p.detail["grouping_method"] for p in result.problems if p.type == "split_candidate"}
        self.assertEqual({m for c, m in methods.items() if c not in self.FLAT}, {"folder"})
        self.assertEqual({methods[c] for c in self.FLAT}, {"leiden"})
        self.assertEqual(len([p for p in result.problems if p.type == "unmapped"]), 1000)
        self.assertEqual(len([i for i in result.ranking.issues if "unmapped" in i.types]), 1)         # 10 files, one folder: lib/
        self.assertTrue(result.ranking.render())


if __name__ == "__main__":
    unittest.main()
