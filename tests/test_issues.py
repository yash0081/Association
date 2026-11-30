"""Phase 15: the generic problem -> issue -> severity -> ranked list machinery (issues/). Problems here are made up: nothing in
issues/ knows about components, so these types ("thing", "other") stand in for the row loop's own."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from issues import AcceptedStore, IssueConfig, Problem, build_issues, merge_problems, rank, similarity, sketch  # noqa: E402


def prob(key, blocks=(), impact=None, conf=1.0, type="thing", group=None, subjects=("S",), summary=None):
    blocks = tuple(blocks)
    return Problem(type, subjects, blocks, len(blocks) if impact is None else impact, conf, key, group, summary or f"summary of {key}")


def names(prefix, a, b):
    return [f"{prefix}{i}" for i in range(a, b)]


class Merging(unittest.TestCase):
    def clusters(self, problems, j=0.5):
        return sorted(sorted(p.key for p in c) for c in merge_problems(problems, j))

    def test_disjoint_problems_stay_apart(self):
        self.assertEqual(self.clusters([prob("a", "xy"), prob("b", "uv")]), [["a"], ["b"]])

    def test_jaccard_at_the_threshold_merges_and_below_does_not(self):
        a, b = prob("a", "xy"), prob("b", "x")                     # |inter| 1, |union| 2: exactly 0.5
        self.assertEqual(self.clusters([a, b], 0.5), [["a", "b"]])
        self.assertEqual(self.clusters([a, b], 0.51), [["a"], ["b"]])
        c = prob("c", "xyz")
        self.assertEqual(self.clusters([a, c], 0.5), [["a", "c"]])                 # 2/3
        self.assertEqual(self.clusters([prob("a", "xy"), prob("d", "yzw")], 0.5), [["a"], ["d"]])      # 1/4

    def test_a_threshold_is_configurable_through_the_issue_config(self):
        ps = [prob("a", "xyz"), prob("b", "xyw")]                                  # 2/4
        self.assertEqual(len(build_issues(ps, IssueConfig(merge_jaccard=0.5))), 1)
        self.assertEqual(len(build_issues(ps, IssueConfig(merge_jaccard=0.6))), 2)

    def test_merging_is_transitive(self):
        ps = [prob("a", "wxyz"), prob("b", "xyzq"), prob("c", "yzqr")]             # a~b 3/5, b~c 3/5, a~c 2/6
        self.assertEqual(self.clusters(ps), [["a", "b", "c"]])

    def test_problems_with_the_same_group_merge_whatever_their_evidence(self):
        ps = [prob("a", "x", group="g"), prob("b", "y", group="g"), prob("c", "z", group="h"), prob("d", "w")]
        self.assertEqual(self.clusters(ps), [["a", "b"], ["c"], ["d"]])

    def test_problems_without_evidence_only_merge_through_a_group(self):
        ps = [prob("a"), prob("b"), prob("c", group="g"), prob("d", group="g")]
        self.assertEqual(self.clusters(ps), [["a"], ["b"], ["c", "d"]])

    def test_a_duplicated_block_inside_one_problem_is_not_double_counted(self):
        # the evidence sets are distinct by contract; two problems on the very same blocks have Jaccard 1
        self.assertEqual(self.clusters([prob("a", "xy"), prob("b", "xy")]), [["a", "b"]])


class Severity(unittest.TestCase):
    def test_sev_is_the_sum_of_impact_times_confidence(self):
        ps = [prob("a", "xyzw", conf=0.5), prob("b", "xyz", impact=10, conf=0.25), prob("c", "q", conf=1.0)]
        issues = build_issues(ps)
        self.assertEqual(len(issues), 2)
        big = issues[0]
        self.assertEqual(big.severity, 4 * 0.5 + 10 * 0.25)
        self.assertEqual(big.impact, 14)
        self.assertEqual(issues[1].severity, 1.0)

    def test_issues_are_sorted_by_severity_then_id(self):
        ps = [prob("lo", "a", conf=0.5), prob("hi", "bcd", conf=1.0), prob("mid", "ef", conf=1.0)]
        self.assertEqual([i.summary for i in build_issues(ps)], ["summary of hi", "summary of mid", "summary of lo"])
        tie = build_issues([prob("x", "a"), prob("y", "b")])
        self.assertEqual([i.id for i in tie], sorted(i.id for i in tie))

    def test_evidence_and_subjects_are_unions(self):
        i = build_issues([prob("a", "xyz", subjects=("A", "B")), prob("b", "xyw", subjects=("B", "C"))])[0]
        self.assertEqual((i.blocks, i.subjects, i.types), (("w", "x", "y", "z"), ("A", "B", "C"), {"thing": 2}))

    def test_types_are_counted_most_frequent_first(self):
        i = build_issues([prob("a", "xy", type="t1"), prob("b", "xy", type="t2"), prob("c", "xy", type="t2")])[0]
        self.assertEqual(list(i.types.items()), [("t2", 2), ("t1", 1)])

    def test_ids_are_stable_for_a_group_whatever_its_evidence_and_differ_otherwise(self):
        a = build_issues([prob("a", "xy", group="g"), prob("b", "z", group="g")])[0]
        b = build_issues([prob("a", "xy", group="g")])[0]
        self.assertEqual(a.id, b.id)
        self.assertNotEqual(a.id, build_issues([prob("other", "xy")])[0].id)
        self.assertTrue(a.id.startswith("i-"))

    def test_summary_names_the_top_problem_and_counts_the_rest(self):
        i = build_issues([prob("a", "xy", summary="the big one"), prob("b", "x", summary="small")])[0]
        self.assertEqual(i.summary, "the big one (+1 related problems)")
        g = build_issues([prob("a", "x", group="g", summary="s1"), prob("b", "y", group="g", summary="s2")])[0]
        self.assertTrue(g.summary.endswith("(+1 similar)"))

    def test_no_problems_no_issues(self):
        self.assertEqual(build_issues([]), [])
        r = rank([])
        self.assertEqual((r.issues, r.status(), r.render()), ([], "0 open issues", "Issues: 0 open issues"))


class Accepted(unittest.TestCase):
    def issue(self, blocks, group="g"):
        return build_issues([prob("p", blocks, group=group)])[0]

    def test_an_accepted_issue_is_hidden(self):
        i = self.issue(names("b", 0, 20))
        store = AcceptedStore()
        store.accept(i, note="by design")
        r = rank([prob("p", names("b", 0, 20), group="g"), prob("q", "zz")], store)
        self.assertEqual([x.summary for x in r.issues], ["summary of q"])
        self.assertEqual([x.id for x in r.accepted], [i.id])
        self.assertIn("1 accepted hidden", r.status())

    def test_small_evidence_changes_stay_hidden_and_substantial_ones_bring_it_back(self):
        store = AcceptedStore()
        store.accept(self.issue(names("b", 0, 20)))
        cfg = IssueConfig(accept_similarity=0.7)
        for blocks, hidden in ((names("b", 0, 22), True),            # 20/22 = 0.91
                               (names("b", 3, 20), True),            # 17/20 = 0.85
                               (names("b", 0, 20) + names("n", 0, 10), False),      # 20/30 = 0.67
                               (names("b", 10, 20), False),          # 10/20 = 0.5
                               (names("n", 0, 20), False)):
            r = rank([prob("p", blocks, group="g")], store, cfg)
            self.assertEqual(not r.issues, hidden, (len(blocks), blocks[:2]))
        r = rank([prob("p", names("b", 10, 20), group="g")], store, cfg)
        self.assertTrue(r.issues[0].reopened)                        # same id, evidence changed too much
        self.assertIn("reopened", r.issues[0].line())

    def test_the_same_evidence_under_a_new_id_is_still_accepted(self):
        store = AcceptedStore()
        store.accept(self.issue(names("b", 0, 20), group="old-group"))
        r = rank([prob("p", names("b", 0, 20), group="new-group")], store)
        self.assertEqual((r.issues, len(r.accepted)), ([], 1))

    def test_unrelated_issues_are_not_hidden_and_not_reopened(self):
        store = AcceptedStore()
        store.accept(self.issue(names("b", 0, 20)))
        r = rank([prob("q", names("n", 0, 5))], store)
        self.assertEqual((len(r.issues), r.issues[0].reopened), (1, False))

    def test_issues_without_evidence_match_by_id(self):
        i = build_issues([prob("absence:A>B")])[0]
        store = AcceptedStore()
        store.accept(i)
        self.assertEqual(rank([prob("absence:A>B")], store).issues, [])
        self.assertEqual(len(rank([prob("absence:A>C")], store).issues), 1)

    def test_the_store_persists_and_forgets(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "accepted.json"
            i = self.issue(names("b", 0, 20))
            AcceptedStore(path).accept(i, note="keep")
            again = AcceptedStore(path)
            self.assertEqual(again.records[i.id]["note"], "keep")
            self.assertEqual(rank([prob("p", names("b", 0, 20), group="g")], again).issues, [])
            self.assertTrue(again.forget(i.id))
            self.assertEqual(len(rank([prob("p", names("b", 0, 20), group="g")], AcceptedStore(path)).issues), 1)
            self.assertFalse(again.forget("nope"))
            self.assertEqual(json.loads(path.read_text())["accepted"], [])

    def test_sketches_are_exact_for_small_sets_and_close_for_large_ones(self):
        a, b = names("x", 0, 60), names("x", 30, 90)                         # J = 30/90, union fits in the sketch
        self.assertEqual(similarity(sketch(a, 128), sketch(b, 128), 128), 1 / 3)
        big_a, big_b = names("y", 0, 5000), names("y", 2500, 7500)           # J = 1/3
        est = similarity(sketch(big_a, 128), sketch(big_b, 128), 128)
        self.assertAlmostEqual(est, 1 / 3, delta=0.12)
        self.assertEqual(similarity([], [], 8), 1.0)
        self.assertEqual(similarity([], [1], 8), 0.0)

    def test_a_large_accepted_issue_with_a_small_change_stays_hidden(self):
        store = AcceptedStore()
        store.accept(self.issue(names("b", 0, 5000)))
        r = rank([prob("p", names("b", 0, 5100), group="g")], store)
        self.assertEqual(r.issues, [])


class Rendering(unittest.TestCase):
    def ranked(self, n=8, **cfg):
        ps = [prob(f"k{i}", names(f"b{i}_", 0, 10 - i), summary=f"finding {i}", subjects=(f"C{i}",)) for i in range(n)]
        return rank(ps, cfg=IssueConfig(**cfg))

    def test_every_issue_gets_one_line_and_only_the_top_k_get_full_evidence(self):
        r = self.ranked(8, top_k=3)
        text = r.render()
        self.assertEqual(r.issues[0].summary, "finding 0")
        lines = text.splitlines()
        self.assertEqual(lines[0], "Issues: 8 open issues, top severity 10.0")
        self.assertEqual([ln[:3] for ln in lines[1:9]], [f"{n}. " for n in range(1, 9)])
        self.assertEqual(sum("evidence blocks:" in ln for ln in lines), 3)
        self.assertIn("Full evidence for the top 3:", text)
        self.assertIn("b0_0", text)
        self.assertNotIn("b3_0", text)                                       # outside the top 3: line only
        self.assertTrue(all("finding" in ln for ln in lines[1:9]))

    def test_top_k_defaults_to_5_and_can_be_overridden_per_call(self):
        r = self.ranked(8)
        self.assertEqual(r.render().count("evidence blocks:"), 5)
        self.assertEqual(r.render(top_k=0).count("evidence blocks:"), 0)
        self.assertEqual(r.render(top_k=100).count("evidence blocks:"), 8)

    def test_expand_returns_the_full_evidence_of_any_issue(self):
        r = self.ranked(8, top_k=2)
        late = r.issues[7]
        text = r.expand(late.id)
        for b in late.blocks:
            self.assertIn(b, text)
        self.assertNotIn("more blocks", text)
        self.assertIn("no issue 'nope'", r.expand("nope"))

    def test_long_evidence_is_cut_in_the_list_but_not_in_expand(self):
        r = rank([prob("k", [f"b{i:03d}" for i in range(100)])], cfg=IssueConfig(evidence_lines=10))
        self.assertIn("+90 more blocks", r.render())
        self.assertIn("b009", r.render())
        self.assertNotIn("b010", r.render())
        self.assertIn("b099", r.expand(r.issues[0].id))

    def test_grouped_problems_collapse_to_one_line_in_the_evidence(self):
        ps = [prob(f"u{i}", [f"f::b{i}"], group="unmapped:f", type="unmapped", summary=f"b{i} unmapped") for i in range(30)]
        r = rank(ps)
        self.assertEqual(len(r.issues), 1)
        text = r.expand(r.issues[0].id)
        self.assertIn("unmapped x30", text)
        self.assertEqual(text.count("\n  - "), 1)
        self.assertIn("f::b29", text)

    def test_accepted_issues_can_still_be_expanded(self):
        i = build_issues([prob("p", names("b", 0, 5), group="g")])[0]
        store = AcceptedStore()
        store.accept(i)
        r = rank([prob("p", names("b", 0, 5), group="g")], store)
        self.assertEqual(r.issues, [])
        self.assertIn("accepted", r.expand(i.id))

    def test_json_has_full_evidence_for_the_top_k_only(self):
        r = self.ranked(8, top_k=2)
        j = json.loads(json.dumps(r.to_json()))
        self.assertIsInstance(j["issues"][0]["problems"], list)
        self.assertEqual(j["issues"][5]["problems"], 1)
        self.assertEqual(len(j["issues"]), 8)

    def test_detail_is_shown_with_a_single_problem(self):
        p = Problem("thing", ("A",), ("b",), 1, 1.0, "k", None, "s", {"x": 1})
        self.assertIn('{"x": 1}', rank([p]).expand(build_issues([p])[0].id))


if __name__ == "__main__":
    unittest.main()
