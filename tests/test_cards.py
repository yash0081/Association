"""Phase 10: agent cards (cards/) and trigger distance by BFS (reach/), with a mock agent."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter.schema import Edge  # noqa: E402
from cards import (ROOT_KEY, AgentConfig, AgentError, BudgetExceeded, LabelCache, LabelConfig, Labeler, MockAgent,  # noqa: E402
                   GatewayAgent, classify_candidates, default_responder, make_agent, make_batches, walk_back)
from cards.agent import BlockReader  # noqa: E402
from edges import EdgeConfig, EdgeSet, build_edges  # noqa: E402
from facts import HubConfig, analyze_facts, detect_hubs  # noqa: E402
from fixtures_facts import FILES  # noqa: E402
from reach import ReachConfig, compute_reach, trigger_kinds  # noqa: E402
from symbols import RepoSnapshot, SymbolIndex  # noqa: E402

GROUPS = {
    "api/helper.py": "def helper():\n    return 1\n",
    "api/routes.py": (
        "from fastapi import FastAPI\nfrom api.helper import helper\n\napp = FastAPI()\n\n\n"
        + "".join(f'@app.get("/r{i}")\ndef r{i}():\n    return helper()\n\n\n' for i in range(6))
        + "".join(f'@app.post("/p{i}")\ndef p{i}():\n    return helper()\n\n\n' for i in range(2))),
    "api/cli.py": "import click\nfrom api.helper import helper\n\n\n@click.command()\ndef hello():\n    helper()\n",
    "api/jobs.py": ("from apscheduler.schedulers.background import BackgroundScheduler\nfrom api.helper import helper\n\n"
                    "scheduler = BackgroundScheduler()\n\n\ndef job():\n    helper()\n\n\nscheduler.add_job(job)\n"),
    "api/internal.py": "from api.helper import helper\n\n\n" + "".join(f"def orphan{i}():\n    helper()\n\n\n" for i in range(4)),
    "api/main.py": "from api.helper import helper\n\n\ndef boot():\n    helper()\n\n\nif __name__ == \"__main__\":\n    boot()\n",
    "tests/test_helper.py": "from api.helper import helper\n\n\ndef test_h():\n    helper()\n",
}


def pipeline(files):
    ix = SymbolIndex.build(RepoSnapshot.from_files(files))
    g = build_edges(ix)
    return ix, g, analyze_facts(ix, g)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ix, cls.g, cls.f = pipeline(GROUPS)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self._tmp.name, "labels.jsonl")

    def tearDown(self):
        self._tmp.cleanup()

    def classify(self, agent, cache=None, cfg=None, ix=None, g=None, f=None, changed=("api/helper.py::helper",)):
        ix, g, f = ix or self.ix, g or self.g, f or self.f
        lab = Labeler(agent, ix, cfg, cache=cache, log_path=self.log)
        return classify_candidates(ix, g, f, list(changed), lab), lab

    def rows(self):
        with open(self.log, encoding="utf8") as fh:
            return [json.loads(ln) for ln in fh]


class TestSelectionAndGrouping(Base):
    def test_walk_back_and_candidates(self):
        agent = MockAgent()
        res, _ = self.classify(agent)
        self.assertIn("api/routes.py::r0", res.visited)
        self.assertNotIn("tests/test_helper.py::test_h", res.visited)              # a test caller is not a root
        got = {c.block_id for c in res.candidates}
        self.assertEqual({f"api/routes.py::r{i}" for i in range(6)} | {f"api/routes.py::p{i}" for i in range(2)}
                         | {"api/cli.py::hello", "api/jobs.py::job"} | {f"api/internal.py::orphan{i}" for i in range(4)}, got)
        self.assertNotIn("api/main.py::boot", got)                                  # has a caller (the __main__ block)
        self.assertNotIn("api/main.py::", got)                                      # certain trigger: no agent needed

    def test_groups_by_pattern_key_with_at_most_three_representatives(self):
        res, _ = self.classify(MockAgent())
        groups = {g.key: g for g in res.groups}
        self.assertEqual({"decorator:app.get": 6, "decorator:app.post": 2, "decorator:click.command": 1,
                          "passed_into:scheduler.add_job#0": 1, ROOT_KEY: 4}, {k: len(g.members) for k, g in groups.items()})
        self.assertEqual({"decorator:app.get": 3, "decorator:app.post": 2, "decorator:click.command": 1,
                          "passed_into:scheduler.add_job#0": 1, ROOT_KEY: 3}, {k: len(g.reps) for k, g in groups.items()})
        get = groups["decorator:app.get"]
        ids = [c.block_id for c in get.members]
        self.assertEqual([ids[0], ids[-1]], [get.reps[0].block_id, get.reps[-1].block_id])     # spread over the group
        self.assertTrue({c.block_id for c in get.reps} <= set(ids))

    def test_one_call_covers_all_groups_and_sees_only_representatives(self):
        agent = MockAgent()
        res, lab = self.classify(agent)
        self.assertEqual(1, len(agent.calls))                                       # 10 cards: one batch, not one call per block
        sent = set(agent.calls[0])
        self.assertEqual(10, len(sent))
        reps = {c.block_id for g in res.groups for c in g.reps}
        self.assertEqual(reps, sent)
        members = {c.block_id for c in res.candidates}
        self.assertEqual(14 - 10, len(members - sent))                            # non-representatives never reach the agent
        self.assertEqual(members, set(res.labels))                                  # ... but every block of a group is labeled

    def test_label_applies_to_the_whole_group(self):
        res, _ = self.classify(MockAgent())
        for i in range(6):
            r = res.labels[f"api/routes.py::r{i}"]
            self.assertEqual(("yes", "http_route"), (r["trigger"], r["kind"]), i)
            self.assertIn(f"api/routes.py::r{i}", res.confirmed)
        self.assertEqual("process_entry", res.confirmed["api/jobs.py::job"].kind)  # passed_into app: the mock's default kind
        self.assertEqual("cli", res.confirmed["api/cli.py::hello"].kind)
        inherited = {b for b, r in res.labels.items() if r.get("inherited_from")}
        self.assertEqual(3 + 1, len(inherited))                                     # 3 non-rep gets + 1 non-rep root
        for b in inherited:
            r = res.labels[b]
            self.assertEqual("", r["label"])                                        # "GET /x" belongs to the representative
            self.assertEqual(r["evidence"]["file"], b.split("::")[0])               # the line the trigger rules found for it
        self.assertEqual({"group"}, {c.via for b, c in res.confirmed.items() if b in inherited})
        self.assertEqual({"no"}, {res.labels[f"api/internal.py::orphan{i}"]["trigger"] for i in range(4)})
        self.assertFalse([b for b in res.confirmed if "orphan" in b])

    def test_unsure_and_disagreement_leave_the_group_as_roots(self):
        def responder(card, header, rb=None):
            r = default_responder(card, header, rb)
            if card["pattern_key"] == "decorator:app.get":                           # reps disagree
                r["trigger"], r["kind"] = ("yes", "http_route") if card["id"].endswith("r0") else ("no", "unknown")
            if card["pattern_key"] == "decorator:app.post":
                r["trigger"], r["kind"] = "unsure", "unknown"
            return r
        res, _ = self.classify(MockAgent(responder))
        self.assertEqual({"unsure"}, {res.labels[f"api/routes.py::r{i}"]["trigger"] for i in range(6)} - {"yes", "no"})
        self.assertFalse([b for b in res.confirmed if "routes.py" in b])           # nobody confirmed
        self.assertIn("group_disagreement", res.labels["api/routes.py::r0"]["flags"])
        self.assertEqual({"unsure"}, {res.labels[f"api/routes.py::p{i}"]["trigger"] for i in range(2)})

    def test_hub_callers_are_not_walked(self):
        hubs = {"api/routes.py::r0"}
        seen = walk_back(self.g, ["api/helper.py::helper"], lambda b: b in hubs)
        self.assertNotIn("api/routes.py::r0", seen)
        self.assertIn("api/routes.py::r1", seen)


class TestBatching(unittest.TestCase):
    def test_batches_are_15_to_30(self):
        for n in (1, 14, 15, 30):
            self.assertEqual([n], [len(b) for b in make_batches(list(range(n)))])
        self.assertEqual([16, 15], [len(b) for b in make_batches(list(range(31)))])
        self.assertEqual([21, 20, 20], [len(b) for b in make_batches(list(range(61)))])
        for n in range(31, 400):
            sizes = [len(b) for b in make_batches(list(range(n)))]
            self.assertEqual(n, sum(sizes))
            self.assertTrue(all(15 <= s <= 30 for s in sizes), (n, sizes))
        self.assertEqual([], make_batches([]))


class TestAgentCalls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ix = SymbolIndex.build(RepoSnapshot.from_files(FILES))

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self._tmp.name, "labels.jsonl")

    def tearDown(self):
        self._tmp.cleanup()

    def card(self, i, **kw):
        c = {"id": f"svc/internal.py::x{i}", "pattern_key": "decorator:app.get", "content_hash": f"h{i}", "known_callers": 0,
             "trigger": {"level": "likely", "source": "decorator",
                         "evidence": {"file": "svc/internal.py", "line": 1, "text": "def orphan_helper():"}}}
        c.update(kw)
        return c

    def good(self, card, **kw):
        r = {"id": card["id"], "trigger": "yes", "kind": "http_route", "label": "GET /x",
             "evidence": {"file": "svc/internal.py", "line": 1, "text": "def orphan_helper():"}, "confidence": 0.9}
        r.update(kw)
        return r

    def rows(self):
        with open(self.log, encoding="utf8") as fh:
            return [json.loads(ln) for ln in fh]

    def test_fake_evidence_is_rejected_then_retried_once(self):
        fakes = [{"file": "svc/internal.py", "line": 1, "text": "def totally_made_up():"},      # the line exists, the text does not
                 {"file": "svc/internal.py", "line": 99, "text": "def orphan_helper():"},      # no such line
                 {"file": "svc/nope.py", "line": 1, "text": "x"},                              # no such file
                 {"file": "svc/internal.py", "line": 1}]                                       # malformed
        for fake in fakes:
            seen = []

            def responder(card, header, rb=None, fake=fake):
                seen.append(card.get("rejection"))
                return self.good(card, evidence=fake) if len(seen) == 1 else self.good(card)      # fixed on the retry
            agent = MockAgent(responder)
            lab = Labeler(agent, self.ix, log_path=self.log)
            [r] = lab.label_trigger_cards({}, [self.card(0)])
            self.assertEqual("yes", r["trigger"], fake)                                        # accepted after ONE retry
            self.assertEqual(2, len(agent.calls))
            self.assertIsNone(seen[0])
            self.assertIn("evidence", seen[1])                                                 # the reason is handed back
            first, second = self.rows()
            self.assertEqual((1, False, 2, True), (first["attempt"], first["accepted"], second["attempt"], second["accepted"]))

    def test_evidence_rejected_twice_becomes_unsure_and_is_not_cached(self):
        agent = MockAgent(lambda c, h, rb=None: self.good(c, evidence={"file": "svc/internal.py", "line": 1, "text": "nonsense"}))
        cache = LabelCache()
        lab = Labeler(agent, self.ix, cache=cache, log_path=self.log)
        [r] = lab.label_trigger_cards({}, [self.card(0)])
        self.assertEqual(("unsure", ["evidence_rejected"], None), (r["trigger"], r["flags"], r["evidence"]))
        self.assertEqual(2, len(agent.calls))                                                  # one retry, not more
        self.assertEqual(0, len(cache))
        lab.label_trigger_cards({}, [self.card(0)])
        self.assertEqual(4, len(agent.calls))                                                  # so it asks again next time

    def test_invalid_kind_trigger_confidence_and_missing_answers_are_rejected(self):
        bad = [lambda c: self.good(c, kind="not_a_kind"), lambda c: self.good(c, trigger="maybe"),
               lambda c: self.good(c, confidence=1.5), lambda c: self.good(c, evidence=None),   # yes needs evidence
               lambda c: None]
        for make in bad:
            agent = MockAgent(lambda c, h, rb=None, make=make: make(c))
            [r] = Labeler(agent, self.ix).label_trigger_cards({}, [self.card(0)])
            self.assertEqual("unsure", r["trigger"])
            self.assertEqual(2, len(agent.calls))
        agent = MockAgent(lambda c, h, rb=None: self.good(c, trigger="no", kind="unknown", evidence=None))
        [r] = Labeler(agent, self.ix).label_trigger_cards({}, [self.card(0)])
        self.assertEqual(("no", 1), (r["trigger"], len(agent.calls)))                           # no/unsure may omit evidence

    def test_agent_errors_become_unsure(self):
        def boom(card, header, rb=None):
            raise AgentError("down")
        agent = MockAgent(boom)
        [r] = Labeler(agent, self.ix).label_trigger_cards({}, [self.card(0)])
        self.assertEqual(("unsure", ["agent_error"]), (r["trigger"], r["flags"]))

    def test_yes_with_three_known_callers_is_flagged(self):
        agent = MockAgent(lambda c, h, rb=None: self.good(c))
        lab = Labeler(agent, self.ix)
        a, b = lab.label_trigger_cards({}, [self.card(0, known_callers=3), self.card(1, known_callers=2)])
        self.assertEqual((["yes_with_known_callers"], "yes"), (a["flags"], a["trigger"]))       # flagged, still yes
        self.assertEqual([], b["flags"])
        self.assertEqual("no", Labeler(MockAgent(lambda c, h, rb=None: self.good(c, trigger="no", kind="unknown")), self.ix)
                         .label_trigger_cards({}, [self.card(0, known_callers=9)])[0]["trigger"])
        self.assertEqual([], Labeler(MockAgent(lambda c, h, rb=None: self.good(c, trigger="no", kind="unknown")), self.ix)
                         .label_trigger_cards({}, [self.card(0, known_callers=9)])[0]["flags"])

    def test_batches_run_in_parallel(self):
        lock, state = threading.Lock(), {"now": 0, "max": 0}

        def slow(card, header, rb=None):
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.05)
            with lock:
                state["now"] -= 1
            return self.good(card)
        # one card per call would be serial inside a batch; give each batch a card by making batches of 1 via batch_max
        agent = MockAgent(slow)
        cards = [self.card(i) for i in range(6)]
        Labeler(agent, self.ix, LabelConfig(batch_max=1, parallel=3)).label_trigger_cards({}, cards)
        self.assertEqual(6, len(agent.calls))
        self.assertGreaterEqual(state["max"], 2)
        self.assertLessEqual(state["max"], 3)

    def test_read_block_budget_is_three_per_batch(self):
        got = {}

        def reading(card, header, rb=None):
            if card["id"].endswith("x0"):
                texts = []
                for _ in range(3):
                    texts.append(rb("svc/internal.py::orphan_helper"))
                try:
                    rb("svc/internal.py::used_helper")
                except BudgetExceeded as e:
                    got["err"] = str(e)
                got["text"], got["reads"] = texts[0], list(rb.reads)
            return self.good(card)
        Labeler(MockAgent(reading), self.ix).label_trigger_cards({}, [self.card(0), self.card(1)])
        self.assertIn("budget", got["err"])
        self.assertEqual(3, len(got["reads"]))
        self.assertIn("1| def orphan_helper():", got["text"])                                   # numbered full code
        self.assertIn("2|     return 1", got["text"])
        self.assertTrue(BlockReader(lambda i: None)("nope").startswith("error: unknown block"))
        reader = BlockReader(lambda i: "x", 3)                                                   # a fresh budget per batch
        for _ in range(3):
            reader("a")
        with self.assertRaises(BudgetExceeded):
            reader("a")

    def test_log_has_every_card_and_label(self):
        agent = MockAgent(lambda c, h, rb=None: self.good(c))
        cards = [self.card(i) for i in range(3)]
        Labeler(agent, self.ix, log_path=self.log).label_trigger_cards({}, cards)
        rows = self.rows()
        self.assertEqual([c["id"] for c in cards], [r["card"]["id"] for r in rows])
        for r in rows:
            self.assertEqual(("agent", 1, True, "yes"), (r["source"], r["attempt"], r["accepted"], r["label"]["trigger"]))


class TestCache(Base):
    def test_cache_hit_skips_the_agent_on_rerun(self):
        cache = LabelCache()
        a1 = MockAgent()
        res1, _ = self.classify(a1, cache)
        self.assertEqual(1, len(a1.calls))
        a2 = MockAgent()
        res2, lab2 = self.classify(a2, cache)
        self.assertEqual([], a2.calls)                                                         # not called at all
        self.assertEqual(10, lab2.stats["cache_hits"])
        self.assertEqual({b: (r["trigger"], r["kind"]) for b, r in res1.labels.items()},
                         {b: (r["trigger"], r["kind"]) for b, r in res2.labels.items()})
        self.assertEqual(set(res1.confirmed), set(res2.confirmed))
        self.assertEqual({"cache"}, {r["source"] for r in self.rows() if r["card"].get("content_hash")})   # logged as such

    def test_changed_content_is_a_miss_for_that_block_only(self):
        cache = LabelCache()
        self.classify(MockAgent(), cache)
        files = dict(GROUPS)
        files["api/internal.py"] = files["api/internal.py"].replace("def orphan0():\n    helper()", "def orphan0():\n    helper()\n    helper()")
        ix, g, f = pipeline(files)
        agent = MockAgent()
        self.classify(agent, cache, ix=ix, g=g, f=f)
        self.assertEqual([["api/internal.py::orphan0"]], agent.calls)                           # only the edited rep; the others
        #                                                                                         only moved down a line and follow it

    def test_key_includes_pattern_key_agent_and_survives_a_file(self):
        path = os.path.join(self._tmp.name, "cache.json")
        c1 = LabelCache(path)
        self.classify(MockAgent(), c1)
        self.assertTrue(os.path.exists(path))
        a = MockAgent()
        self.classify(a, LabelCache(path))                                                       # a new process would reload it
        self.assertEqual([], a.calls)
        other = MockAgent()
        other.name = "mock-b"
        self.classify(other, LabelCache(path))
        self.assertEqual(1, len(other.calls))                                                    # another agent: no reuse

    def test_trigger_line_evidence_follows_the_code_and_vanished_evidence_is_a_miss(self):
        cache = LabelCache()
        self.classify(MockAgent(), cache)
        files = dict(GROUPS)
        files["api/cli.py"] = "# moved\n" * 3 + files["api/cli.py"]                              # same code, 3 lines lower
        ix, g, f = pipeline(files)
        agent = MockAgent()
        res, _ = self.classify(agent, cache, ix=ix, g=g, f=f)
        self.assertEqual([], agent.calls)
        ev = res.labels["api/cli.py::hello"]["evidence"]
        self.assertEqual(("api/cli.py", 8), (ev["file"], ev["line"]))                            # the decorator, now on line 8
        for entry in cache._data.values():                                                        # evidence the agent cited elsewhere
            entry.pop("evidence_anchor", None)                                                    # and that has since gone
            if entry.get("evidence"):
                entry["evidence"]["text"] = "gone"
        agent2 = MockAgent()
        self.classify(agent2, cache)
        self.assertEqual(1, len(agent2.calls))                                                    # re-asked, in one call
        self.assertEqual(10, len(agent2.calls[0]))


class TestReach(unittest.TestCase):
    @staticmethod
    def edge(src, dst, kind="call", status="known"):
        return Edge(source=src, target_block=dst, target_external=None, kind=kind, status=status, line=1,
                    graphify_relation="", graphify_confidence=None, graphify_confidence_score=None, graphify_context=None)

    def graph(self):
        e = self.edge
        return EdgeSet(EdgeConfig(), [
            e("A", "C"), e("B", "C"), e("C", "D"), e("D", "E"), e("A", "H"), e("H", "E"),      # H: a hub, the shortcut A->H->E
            e("T", "D"), e("T", "X"), e("A", "U", status="ambiguous"), e("A", "K", kind="containment"),
            e("E", "A"),                                                                       # a cycle back to a trigger
            e("A2", "C")])

    TRIG = {"A": "http_route", "A2": "http_route", "B": "cli", "T": "test"}

    def test_distances_kind_counts_and_tests_apart(self):
        r = compute_reach(self.graph(), self.TRIG, is_hub=lambda b: b == "H")
        c = r.of("C")
        self.assertEqual({"A": 1, "A2": 1, "B": 1}, c.triggers)
        self.assertEqual((1, {"http_route": 2, "cli": 1}), (c.min_distance, c.kind_counts))
        d = r.of("D")
        self.assertEqual({"A": 2, "A2": 2, "B": 2}, d.triggers)
        self.assertEqual(({"T": 1}, 1, 1), (d.tests, d.test_count, d.test_min_distance))       # the test is counted apart
        self.assertEqual({"http_route": 2, "cli": 1}, d.kind_counts)                           # ... not in the kind counts
        e = r.of("E")
        self.assertEqual({"A": 3, "A2": 3, "B": 3}, e.triggers)                                # 3 via C and D, not 2 via the hub
        self.assertEqual({"T": 2}, e.tests)
        self.assertEqual(0, r.of("A").min_distance)                                            # a trigger reaches itself
        self.assertEqual({"A": 0, "A2": 4, "B": 4}, r.of("A").triggers)          # the others come around the cycle E->A

    def test_hubs_are_not_traversed_or_recorded(self):
        with_hub = compute_reach(self.graph(), self.TRIG, is_hub=lambda b: b == "H")
        self.assertNotIn("H", with_hub.blocks)
        no_hub = compute_reach(self.graph(), self.TRIG)
        self.assertEqual(2, no_hub.of("E").triggers["A"])                                      # the shortcut exists without the hook
        self.assertIn("H", no_hub.blocks)
        only_via_hub = EdgeSet(EdgeConfig(), [self.edge("A", "H"), self.edge("H", "Z")])
        self.assertNotIn("Z", compute_reach(only_via_hub, {"A": "cli"}, is_hub=lambda b: b == "H").blocks)
        self.assertIn("Z", compute_reach(only_via_hub, {"A": "cli"}).blocks)

    def test_only_known_strength_edges_and_tests_only_blocks(self):
        r = compute_reach(self.graph(), self.TRIG, is_hub=lambda b: b == "H")
        self.assertNotIn("U", r.blocks)                                                        # ambiguous: not followed
        self.assertNotIn("K", r.blocks)                                                        # containment: strength 0
        x = r.of("X")
        self.assertEqual((None, {}, {}, 1, 1), (x.min_distance, x.triggers, x.kind_counts, x.test_count, x.test_min_distance))
        self.assertEqual((None, 0, 0), (r.of("nope").min_distance, r.of("nope").test_count, len(r.of("nope").kind_counts)))

    def test_max_depth(self):
        r = compute_reach(self.graph(), self.TRIG, is_hub=lambda b: b == "H", cfg=ReachConfig(max_depth=1))
        self.assertIn("D", r.blocks)                                                           # T -> D is one edge
        self.assertEqual({}, r.of("D").triggers)                                               # A needs two
        self.assertNotIn("E", r.blocks)

    def test_triggers_come_from_certain_kinded_likely_and_confirmed(self):
        ix, g, f = pipeline(FILES)
        kinds = trigger_kinds(f)
        self.assertEqual("cli", kinds["svc/cli.py::main"])
        self.assertEqual("test", kinds["tests/test_api.py::test_list"])
        self.assertEqual("ui_entry", kinds["apps/web/app/page.tsx::Page"])                      # kinded likely (file route)
        self.assertNotIn("svc/api.py::list_items", kinds)                                       # unknown-kind likely: needs the agent
        self.assertNotIn("svc/internal.py::orphan_helper", kinds)                               # root candidate: never a trigger
        self.assertEqual("process_entry", kinds["svc/api.py::"])
        self.assertEqual("public_api", kinds["packages/lib/src/index.ts::hello"])
        from cards.run import Confirmed
        k2 = trigger_kinds(f, {"svc/api.py::list_items": Confirmed("svc/api.py::list_items", "http_route", "GET /items", 0.9,
                                                                  "decorator:app.get", None, "agent")})
        self.assertEqual("http_route", k2["svc/api.py::list_items"])


class TestEndToEnd(unittest.TestCase):
    def test_changed_block_to_reach(self):
        ix, g, f = pipeline(FILES)
        agent = MockAgent()
        with tempfile.TemporaryDirectory() as tmp:
            lab = Labeler(agent, ix, log_path=os.path.join(tmp, "l.jsonl"))
            res = classify_candidates(ix, g, f, ["svc/internal.py::used_helper"], lab)
        self.assertEqual({"svc/api.py::list_items"}, {c.block_id for c in res.candidates})     # route whose only caller is a test
        self.assertEqual("http_route", res.confirmed["svc/api.py::list_items"].kind)
        reach = compute_reach(g, trigger_kinds(f, res.confirmed), f.hubs.is_hub)
        r = reach.of("svc/internal.py::used_helper")
        self.assertEqual(1, r.triggers["svc/api.py::list_items"])
        self.assertEqual({"http_route": 1, "process_entry": 1}, r.kind_counts)                  # + the `__main__`/Dockerfile module
        self.assertEqual(2, r.test_count)                                                       # both tests reach it, apart
        self.assertEqual(2, r.test_min_distance)
        self.assertNotIn("svc/log.py::get_logger", reach.blocks)                                # the hub is never reached


class TestGatewayAgent(unittest.TestCase):
    def test_tool_loop_budget_and_json_parsing(self):
        sent = []
        replies = [
            {"choices": [{"message": {"content": None, "tool_calls": [
                {"id": f"t{i}", "function": {"name": "read_block", "arguments": json.dumps({"id": f"b{i}"})}} for i in range(4)]}}]},
            {"choices": [{"message": {"content": "```json\n" + json.dumps([{"id": "c1", "trigger": "no"}]) + "\n```"}}]}]

        def transport(url, headers, payload, timeout):
            sent.append(json.loads(json.dumps(payload)))
            return replies[len(sent) - 1]
        agent = GatewayAgent(AgentConfig(backend="gateway", model="some/model"), transport=transport)
        reader = BlockReader(lambda i: f"code of {i}", 3)
        out = agent.label_trigger_cards({"deps": {}}, [{"id": "c1"}], reader)
        self.assertEqual([{"id": "c1", "trigger": "no"}], out)
        self.assertEqual(["b0", "b1", "b2"], reader.reads)
        tool_msgs = [m for m in sent[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(["code of b0", "code of b1", "code of b2"], [m["content"] for m in tool_msgs[:3]])
        self.assertIn("budget", tool_msgs[3]["content"])                                        # the 4th read is refused, politely
        self.assertEqual("some/model", sent[0]["model"])
        self.assertEqual("read_block", sent[0]["tools"][0]["function"]["name"])
        self.assertIn('"cards"', sent[0]["messages"][1]["content"])
        self.assertEqual("gateway:some/model", agent.name)

    def test_bad_answers_and_config(self):
        agent = GatewayAgent(AgentConfig(backend="gateway", model="m"),
                                transport=lambda *a: {"choices": [{"message": {"content": "I think yes."}}]})
        with self.assertRaises(AgentError):
            agent.label_trigger_cards({}, [{"id": "c"}], BlockReader(lambda i: ""))
        endless = GatewayAgent(AgentConfig(backend="gateway", model="m"), transport=lambda *a: {"choices": [{"message": {
            "content": None, "tool_calls": [{"id": "x", "function": {"name": "read_block", "arguments": "{\"id\": \"b\"}"}}]}}]})
        with self.assertRaises(AgentError):
            endless.label_trigger_cards({}, [{"id": "c"}], BlockReader(lambda i: "", 3))
        old = os.environ.pop("ASSOC_LLM_MODEL", None)
        try:
            with self.assertRaises(AgentError):
                GatewayAgent(AgentConfig(backend="gateway"), transport=lambda *a: {})        # no model is ever guessed
        finally:
            if old:
                os.environ["ASSOC_LLM_MODEL"] = old
        self.assertEqual("mock", make_agent(AgentConfig()).name)                                 # the default is the mock
        with self.assertRaises(ValueError):
            make_agent(AgentConfig(backend="nope"))


class TestHubCacheAndRootRule(unittest.TestCase):
    def test_hubs_are_cached_per_edge_set_and_config(self):
        ix, g, f = pipeline(FILES)
        self.assertIs(detect_hubs(g), detect_hubs(g))
        self.assertIs(f.hubs, detect_hubs(g))                                                   # analyze_facts used the cache
        self.assertIs(detect_hubs(g, HubConfig(min_dirs=1)), detect_hubs(g, HubConfig(min_dirs=1)))
        self.assertIsNot(detect_hubs(g), detect_hubs(g, HubConfig(min_dirs=1)))
        self.assertIsNot(detect_hubs(g), detect_hubs(build_edges(ix)))                           # a new snapshot's graph: new hubs

    def test_a_block_used_as_a_type_or_base_class_is_not_a_root_candidate(self):
        _, _, f = pipeline({"m.py": "class Base:\n    pass\n\n\nclass Child(Base):\n    pass\n\n\n"
                                    "class Typed:\n    pass\n\n\ndef use(x: Typed):\n    pass\n\n\nclass Alone:\n    pass\n"})
        roots = {t.block_id for t in f.triggers.level("root_candidate")}
        self.assertNotIn("m.py::Base", roots)                                                    # inherited from
        self.assertNotIn("m.py::Typed", roots)                                                   # a type annotation refers to it
        self.assertEqual({"m.py::Child", "m.py::use", "m.py::Alone"}, roots)


if __name__ == "__main__":
    unittest.main()
