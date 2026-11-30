"""Phase 16: Phase A (survey) of the column loop, with the mock client. No network, no real model.

The repository is the Phase 12 test repo (11 top-level folders, 69 blocks, indexed once); every answer of the "model" is scripted.
Strong-tier calls are the main agent, cheap-tier calls are explore_area subagents.
"""
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_harness as th  # noqa: E402
from column import (EXPLORE_TOOLS, MAIN_TOOLS, Survey, SurveyConfig, column_base, column_role, conditions, survey_header)  # noqa: E402
from components import ModelStore  # noqa: E402
from harness import Budget, MockLLM, Reply, json_reply  # noqa: E402
from harness.shared_tools import SHARED_TOOL_NAMES  # noqa: E402

TOPS = th.setup_repo()["ctx"].children("")[0]
FINAL = {"summary": "done", "open_risks": []}
EXPLORE = {"answer": "the folder holds the pricing code", "confidence": 0.8, "evidence_block_ids": ["app/pricing.py::total_price"],
           "suggested_rules": [{"component": "shop", "type": "dir", "pattern": "app"}]}
MODEL = {"components": [{"id": "shop", "name": "Shop", "description": "orders, pricing, invoices"},
                        {"id": "tools", "name": "Tooling", "description": "scripts and helpers", "kind": "shared"}],
         "expected_mappings": [{"from": "shop", "to": "tools"}],
         "rules": [{"component": "shop", "type": "dir", "pattern": "app"}, {"component": "shop", "type": "dir", "pattern": "api"},
                   {"component": "tools", "type": "dir", "pattern": "py"}, {"component": "tools", "type": "dir", "pattern": "scripts"}]}


def tc(*calls) -> Reply:
    return Reply(tool_calls=tuple(calls))


def hyps(folders) -> Reply:
    return tc(*[("set_hypothesis", {"scope": f, "text": f"{f}: what it does"}) for f in folders])


def all_hyps() -> list[Reply]:
    return [hyps(TOPS[:8]), hyps(TOPS[8:])]


def write(model=None, reason="first model: folders map to two components") -> Reply:
    return tc(("write_component_model", {"model": model or MODEL, "reason": reason}))


def final() -> Reply:
    return json_reply(FINAL)


class SlowMock(th.SlowMock):
    pass


def survey(main, sub=None, cfg=None, llm_cls=MockLLM, budget=None, **kw) -> Survey:
    """A Survey whose main agent says ``main`` (a list of replies / callables, in order) and whose subagents answer with ``sub``."""
    queue = list(main)

    def responder(req):
        if req.tier == "strong":
            if not queue:
                raise AssertionError("the main agent was called more often than scripted")
            return queue.pop(0)
        return sub(req) if sub else json_reply(EXPLORE)
    llm = llm_cls(responder=responder, cfg=th.CFG, **kw)
    s = Survey(llm, th.setup_repo()["ctx"], th.new_run(), cfg or SurveyConfig(), budget=budget)
    s.queue = queue
    return s


def run(s: Survey):
    return asyncio.run(s.run())


def main_calls(s: Survey):
    return [c for c in s.harness.llm.calls if c.tier == "strong"]


def header(call) -> str:
    return call.messages[1]["content"]


# ---------------------------------------------------------------------------------------------------------------------------
class Prompts(unittest.TestCase):
    def test_the_prompt_files_exist_with_their_content(self):
        base, role = column_base(), column_role()
        self.assertTrue(base.startswith("You are mapping a codebase into COMPONENTS (the columns of a design document)."))
        self.assertTrue(base.rstrip().endswith("- Respond only with tool calls or the required JSON."))
        self.assertIn("- shared component: cross-cutting code many components use (utils, logging,\n  config). Keep it small; it hides structure.", base)
        self.assertIn("- Every change to the component model must state its reason in one line.", base)
        self.assertTrue(role.startswith("What a good component model looks like:\n- 5-15 components for a typical app"))
        self.assertIn("Order of work (Phase A — survey):", role)
        self.assertIn("Stop Phase A when every top-level folder has a hypothesis, no open question\ncovers more than ~5% of blocks, and a complete component model is written.\n\nPhase B — fix issues:\n", role)
        self.assertTrue(role.rstrip().endswith("or the budget is used up."))
        self.assertEqual((len(base.splitlines()), len(role.splitlines())), (22, 48))

    def test_system_prompt_is_base_then_role_then_initial_context_and_the_header_follows_it(self):
        s = survey([final()])
        run(s)
        sys_msg = main_calls(s)[0].messages[0]
        self.assertEqual(sys_msg["role"], "system")
        want = (column_base().strip() + "\n\n" + column_role().strip() + "\n\n# Initial context\n" + s.harness.initial_context.strip() + "\n")
        self.assertEqual(sys_msg["content"], want)
        self.assertLess(want.index("You are mapping"), want.index("What a good component model looks like"))
        self.assertLess(want.index("What a good component model looks like"), want.index("# Initial context"))
        m1 = main_calls(s)[0].messages[1]
        self.assertTrue(m1["content"].startswith("STATUS (written by the harness"))
        self.assertIn("Phase A", m1["content"])

    def test_the_static_prefix_is_identical_on_every_call(self):
        s = survey([hyps(TOPS[:3]), final()])
        run(s)
        calls = main_calls(s)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].messages[0], calls[1].messages[0])
        self.assertEqual(calls[0].tools, calls[1].tools)
        self.assertNotEqual(header(calls[0]), header(calls[1]))

    def test_the_main_loop_is_on_the_strong_tier_with_exactly_the_listed_tools(self):
        s = survey([final()])
        run(s)
        c = main_calls(s)[0]
        self.assertEqual([t["function"]["name"] for t in c.tools], list(MAIN_TOOLS))
        for name in ("expand_folder", "file_outline", "get_block", "neighbors", "grep", "read_doc", "list_entry_points",
                     "set_hypothesis", "add_question", "note", "write_component_model"):
            self.assertIn(name, MAIN_TOOLS)
        self.assertNotIn("explore_area", MAIN_TOOLS)             # small repo: no subagents
        self.assertNotIn("expand_issue", MAIN_TOOLS)
        self.assertTrue(set(MAIN_TOOLS) - {"write_component_model"} <= set(SHARED_TOOL_NAMES))
        self.assertEqual({r["agent"] for r in s.harness.llm.log.records}, {"main"})
        self.assertEqual({r["tier"] for r in s.harness.llm.log.records}, {"strong"})

    def test_a_prompt_directory_can_be_given(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "column_base.md").write_text("BASE TEXT\n")
            (Path(d) / "column_role.md").write_text("ROLE TEXT\n")
            llm = MockLLM([final()], cfg=th.CFG)
            s = Survey(llm, th.setup_repo()["ctx"], th.new_run(), prompts_dir=d)
            run(s)
        self.assertTrue(llm.calls[0].messages[0]["content"].startswith("BASE TEXT\n\nROLE TEXT\n\n# Initial context\n"))


class Hypotheses(unittest.TestCase):
    def test_hypotheses_are_recorded_and_coverage_counts_top_level_folders(self):
        s = survey([hyps(TOPS[:8]), hyps(TOPS[8:]), final()])
        res = run(s)
        self.assertEqual(res.state.hypotheses, {f: f"{f}: what it does" for f in TOPS})
        notes = s.run_record.notes_path.read_text()
        for f in TOPS:
            self.assertIn(f"hypothesis: {f}\n{f}: what it does", notes)
        h = [header(c) for c in main_calls(s)]
        self.assertIn(f"coverage 0/{len(TOPS)} folders (missing: {', '.join(TOPS[:3])}, +{len(TOPS) - 3} more)", h[0])
        self.assertIn(f"coverage 8/{len(TOPS)} folders (missing: {', '.join(TOPS[8:])})", h[1])
        self.assertIn(f"coverage {len(TOPS)}/{len(TOPS)} folders", h[2])
        self.assertNotIn("missing", h[2])
        self.assertEqual(res.conditions, {"hypotheses": True, "questions": True, "model": False})

    def test_reading_a_folder_or_a_hypothesis_about_a_subfolder_does_not_cover_it(self):
        s = survey([tc(("expand_folder", {"path": "app"}), ("file_outline", {"path": "app/pricing.py"}),
                       ("set_hypothesis", {"scope": "app/pricing.py", "text": "pricing"}), ("set_hypothesis", {"scope": "./py/", "text": "python helpers"})),
                    final()])
        res = run(s)
        self.assertEqual(sorted(res.state.coverage.covered), ["py"])                 # "./py/" is the folder py; the others are not top-level
        self.assertIn("app", res.state.coverage.missing())
        self.assertIn(f"coverage 1/{len(TOPS)} folders", header(main_calls(s)[1]))


class Questions(unittest.TestCase):
    def test_open_questions_are_stored_with_est_blocks_and_shown_sorted(self):
        add = tc(("add_question", {"text": "what is in ts?", "est_blocks": 10}), ("add_question", {"text": "how do app and api relate?", "est_blocks": 300}),
                 ("add_question", {"text": "is py shared?", "est_blocks": 50}))
        s = survey([add, tc(("resolve_question", {"question_id": "Q2", "answer": "api calls app"})), final()])
        res = run(s)
        h = [header(c) for c in main_calls(s)]
        self.assertIn("open Q: 3 (~360 blocks) | top: Q2", h[1])
        self.assertRegex(h[1], r'questions by est\. blocks: Q2 ~300 "how do app and api relate\?"; Q3 ~50 "is py shared\?"; Q1 ~10 "what is in ts\?"')
        self.assertIn("open Q: 2 (~60 blocks) | top: Q3", h[2])
        self.assertEqual([q.id for q in res.state.open_questions()], ["Q3", "Q1"])
        self.assertEqual(res.state.questions["Q2"].answer, "api calls app")
        self.assertIn("question Q2 (~300 blocks)\nhow do app and api relate?", s.run_record.notes_path.read_text())

    def test_the_header_lists_at_most_five_questions_and_cuts_long_texts(self):
        qs = [("add_question", {"text": f"question number {i} " + "x" * 80, "est_blocks": i}) for i in range(1, 7)]
        s = survey([tc(*qs), final()])
        run(s)
        h = header(main_calls(s)[1])
        self.assertIn("Q6 ~6", h)
        self.assertNotIn("Q1 ~1 ", h)
        self.assertIn("; +1 more", h)
        self.assertIn('...",', h.replace('..."; ', '...",'))

    def test_the_model_can_answer_several_questions_in_one_step(self):
        s = survey([tc(*[("add_question", {"text": f"q{i}", "est_blocks": 5 + i}) for i in range(4)]),
                    tc(*[("resolve_question", {"question_id": f"Q{i}", "answer": "ok"}) for i in (1, 2, 3)]), final()])
        res = run(s)
        self.assertEqual([q.id for q in res.state.open_questions()], ["Q4"])
        self.assertIn("open Q: 1", header(main_calls(s)[2]))


class Stop(unittest.TestCase):
    def test_phase_a_ends_when_all_three_conditions_hold(self):
        s = survey([*all_hyps(), tc(("add_question", {"text": "what is dist?", "est_blocks": 2})), write()])
        res = run(s)
        self.assertEqual((res.status, res.complete), ("complete", True))
        self.assertEqual(res.conditions, {"hypotheses": True, "questions": True, "model": True})
        self.assertEqual(len(main_calls(s)), 4)                                        # no further call after the model was written
        self.assertEqual(s.queue, [])
        self.assertIsNone(res.final)

    def test_a_big_open_question_keeps_the_loop_going_until_it_is_answered(self):
        s = survey([*all_hyps(), tc(("add_question", {"text": "what are config and lib?", "est_blocks": 20})), write(),
                    tc(("resolve_question", {"question_id": "Q1", "answer": "settings and helpers"}))])
        res = run(s)
        self.assertEqual((res.status, res.complete, len(main_calls(s))), ("complete", True, 5))
        self.assertIn("open Q: 1 (~20 blocks) | top: Q1", header(main_calls(s)[4]))          # 20 blocks > 5% of 69
        self.assertEqual(res.state.questions["Q1"].status, "answered")

    def test_the_threshold_is_five_percent_of_the_blocks_and_configurable(self):
        s = survey([final()])
        st = s.new_state()
        s.session.model = SimpleNamespace(components=[1], rules=[1])
        st.coverage.covered.update(TOPS)
        self.assertEqual(s.total_blocks, 69)
        st.add_question("a", 3)
        self.assertTrue(conditions(st, s.session, 69, s.cfg)["questions"])                # 3 <= 3.45
        st.add_question("b", 4)
        self.assertFalse(conditions(st, s.session, 69, s.cfg)["questions"])               # 4 > 3.45
        self.assertTrue(conditions(st, s.session, 69, SurveyConfig(max_question_fraction=0.1))["questions"])

    def test_without_a_model_or_hypotheses_the_loop_does_not_stop(self):
        s = survey([*all_hyps(), final()])
        res = run(s)
        self.assertEqual((res.status, res.complete), ("final", False))                    # the model chose to stop; conditions are reported
        self.assertEqual(res.final, FINAL)
        self.assertEqual(res.conditions["model"], False)

    def test_phase_a_ends_on_budget(self):
        cfg = SurveyConfig(budget={"steps": 2})
        s = survey([hyps(TOPS[:2]), hyps(TOPS[2:4]), hyps(TOPS[4:6])], cfg=cfg)
        res = run(s)
        self.assertEqual((res.status, res.complete, res.state.step), ("budget:steps", False, 2))
        self.assertEqual(len(main_calls(s)), 2)

    def test_reading_steps_do_not_trip_the_no_change_stop_early(self):
        reads = [tc(("file_outline", {"path": "app/pricing.py"})) for _ in range(5)]
        s = survey([hyps(TOPS[:2]), *reads, final()])
        res = run(s)
        self.assertEqual(res.status, "final")                                              # 5 unchanged steps < no_change_steps (6)
        s2 = survey([hyps(TOPS[:2]), *[tc(("file_outline", {"path": "app/pricing.py"})) for _ in range(6)], final()])
        self.assertEqual(run(s2).status, "no_change")

    def test_the_header_shows_the_model_state(self):
        s = survey([write(), final()])
        run(s)
        h = [header(c) for c in main_calls(s)]
        self.assertTrue(h[0].endswith("model: not written"))
        self.assertTrue(h[1].endswith("model: v1"))
        self.assertEqual(survey_header(s.new_state(), s.session, s.cfg).split(" | ")[:2], ["budget 0% (step 0/60)", "Phase A"])


class Model(unittest.TestCase):
    def test_the_model_is_written_the_rules_applied_and_the_checker_run(self):
        s = survey([write(), final()])
        res = run(s)
        m = res.model
        self.assertEqual((m.version, m.step), (1, "phase_a:1"))
        saved = ModelStore(s.run_record.dir / "components").load()
        self.assertEqual(saved.to_dict(), m.to_dict())
        self.assertTrue((s.run_record.dir / "components" / "model.v0001.json").exists())
        counts = res.applied.counts()
        self.assertEqual(counts["blocks"], 69)
        self.assertEqual(set(counts["components"]), {"shop", "tools"})
        self.assertGreater(counts["unmapped"], 0)                                             # ts, tools, lib, ... have no rule yet
        self.assertEqual(counts["components"]["shop"], len(res.applied.blocks_of("shop")))
        types = {p.type for p in res.check.problems}
        self.assertIn("unmapped", types)
        self.assertTrue(res.issues)                                                           # Phase B starts with the issues ready
        self.assertEqual([i.id for i in res.issues], [i.id for i in res.check.ranking.issues])
        self.assertEqual(res.state.abstraction, res.check.abstraction["text"])
        self.assertEqual(sorted(res.state.issues), sorted(i.id for i in res.check.ranking.issues))
        tool_msg = [x for x in res.loop.messages if x["role"] == "tool"][0]["content"]
        self.assertIn("saved component model v1 (2 components, 1 expected mappings, 4 rules). Reason: first model", tool_msg)
        self.assertRegex(tool_msg, r"rules applied: \d+/69 blocks mapped \(\d+%\), \d+ unmapped, 0 in conflicts")
        self.assertIn("checker: ", tool_msg)
        self.assertIn(res.issues[0].id, tool_msg)
        self.assertIn("component model v1", s.run_record.notes_path.read_text())
        self.assertIn("first model: folders map to two components", s.run_record.notes_path.read_text())

    def test_the_next_header_shows_the_issues_and_the_model_version(self):
        s = survey([write(), final()])
        res = run(s)
        h = header(main_calls(s)[1])
        self.assertIn(f"issues: {len(res.issues)} open, top severity", h)
        self.assertIn("abstraction: shared", h)
        self.assertTrue(h.endswith("model: v1"))

    def test_rewriting_the_model_makes_the_next_version_and_reports_the_change(self):
        m2 = json.loads(json.dumps(MODEL))
        m2["rules"].append({"component": "tools", "type": "dir", "pattern": "tools"})
        s = survey([write(), write(m2, reason="tools/ belongs with the shared helpers"), final()])
        res = run(s)
        self.assertEqual(res.model.version, 2)
        self.assertEqual(ModelStore(s.run_record.dir / "components").versions(), [1, 2])
        self.assertEqual([c["reason"] for c in s.session.changes], ["first model: folders map to two components",
                                                                    "tools/ belongs with the shared helpers"])
        self.assertEqual(s.session.changes[1]["summary"], "components +0 -0, rules +1 -0, mappings +0 -0")
        self.assertIn("component model v2", s.run_record.notes_path.read_text())
        self.assertEqual(res.applied.counts()["components"]["tools"], len(res.applied.blocks_of("tools")))
        self.assertEqual(ModelStore(s.run_record.dir / "components").load(1).rules.__len__(), 4)

    def test_an_invalid_model_is_refused_with_every_problem_and_changes_nothing(self):
        bad = {"components": [{"id": "shop", "name": "Shop"}],
               "expected_mappings": [{"from": "shop", "to": "shop"}, {"from": "shop", "to": "ghost"}],
               "rules": [{"component": "nope", "type": "dir", "pattern": "app"}, {"component": "shop", "type": "dir", "pattern": "a/[b"}]}
        s = survey([write(bad), final()])
        res = run(s)
        tool_msg = [x for x in res.loop.messages if x["role"] == "tool"][0]["content"]
        self.assertTrue(tool_msg.startswith("error: the model was not saved."), tool_msg)
        self.assertIn("unknown component 'nope'", tool_msg)
        self.assertIn("unknown component 'ghost'", tool_msg)
        self.assertIn("a component may always depend on itself", tool_msg)
        self.assertIn("rule r2:", tool_msg)                                                  # the malformed glob
        self.assertIsNone(res.model)
        self.assertEqual(ModelStore(s.run_record.dir / "components").versions(), [])
        self.assertEqual(res.state.issues, {})
        self.assertEqual(res.conditions["model"], False)

    def test_a_reason_is_required_and_arguments_are_checked(self):
        s = survey([tc(("write_component_model", {"model": MODEL, "reason": "   "})), tc(("write_component_model", {"model": MODEL})),
                    tc(("write_component_model", {"model": {"rules": []}, "reason": "x"})), final()])
        res = run(s)
        msgs = [x["content"] for x in res.loop.messages if x["role"] == "tool"]
        self.assertTrue(msgs[0].startswith("error: a reason is required"))
        self.assertIn("missing required 'reason'", msgs[1])
        self.assertIn("missing required 'components'", msgs[2])
        self.assertIsNone(res.model)

    def test_an_empty_model_is_not_complete(self):
        s = survey([*all_hyps(), tc(("write_component_model", {"model": {"components": [], "rules": []}, "reason": "nothing yet"})), final()])
        res = run(s)
        self.assertEqual(res.model.version, 1)
        self.assertEqual((res.status, res.conditions["model"]), ("final", False))

    def test_a_multi_line_reason_is_kept_as_one_line(self):
        s = survey([write(reason="line one\n\n  line two"), final()])
        run(s)
        self.assertEqual(s.session.changes[0]["reason"], "line one line two")

    def test_the_survey_is_written_to_the_run_directory(self):
        s = survey([*all_hyps(), tc(("add_question", {"text": "q", "est_blocks": 1})), write()])
        res = run(s)
        data = json.loads((s.run_record.dir / "survey.json").read_text())
        self.assertEqual((data["status"], data["complete"], data["model_version"]), ("complete", True, 1))
        self.assertEqual(set(data["hypotheses"]), set(TOPS))
        self.assertEqual(data["questions"][0]["est_blocks"], 1)
        self.assertEqual(len(data["issues"]), len(res.issues))


class Explore(unittest.TestCase):
    CFG = dict(explore_area_min_blocks=10)

    def explore_calls(self, *questions, **extra):
        return tc(*[("explore_area", {"question": q, **extra}) for q in questions])

    def test_explore_area_is_offered_only_in_a_large_repo(self):
        s = survey([final()])
        run(s)
        self.assertNotIn("explore_area", [t["function"]["name"] for t in main_calls(s)[0].tools])
        s = survey([final()], cfg=SurveyConfig(explore_area_min_blocks=68))
        run(s)
        self.assertEqual([t["function"]["name"] for t in main_calls(s)[0].tools], [*MAIN_TOOLS, "explore_area"])
        s = survey([final()], cfg=SurveyConfig(explore_area_min_blocks=69))                     # "repo > N blocks": 69 > 69 is false
        run(s)
        self.assertNotIn("explore_area", [t["function"]["name"] for t in main_calls(s)[0].tools])

    def test_explore_area_runs_on_the_cheap_tier_with_read_only_tools_and_returns_the_result(self):
        s = survey([self.explore_calls("what do app and api do?"), final()], cfg=SurveyConfig(**self.CFG))
        res = run(s)
        sub = [c for c in s.harness.llm.calls if c.tier == "cheap"]
        self.assertEqual(len(sub), 1)
        self.assertEqual([t["function"]["name"] for t in sub[0].tools], list(EXPLORE_TOOLS))
        self.assertEqual(list(EXPLORE_TOOLS), ["expand_folder", "file_outline", "get_block", "neighbors", "grep", "read_doc"])
        for banned in ("set_hypothesis", "add_question", "write_component_model", "explore_area", "list_entry_points", "note"):
            self.assertNotIn(banned, EXPLORE_TOOLS)
        self.assertTrue(sub[0].messages[0]["content"].startswith(column_base().strip()))
        self.assertIn("Role: explore_area (Phase A", sub[0].messages[0]["content"])
        self.assertIn(s.harness.initial_context.strip(), sub[0].messages[0]["content"])
        self.assertIn("what do app and api do?", [m["content"] for m in sub[0].messages if m["role"] == "user"])
        tool_msg = json.loads([x for x in res.loop.messages if x["role"] == "tool"][0]["content"])
        self.assertEqual(tool_msg["status"], "ok")
        self.assertEqual(set(tool_msg["result"]), {"answer", "suggested_rules", "confidence", "evidence_block_ids"})
        self.assertEqual(tool_msg["result"], EXPLORE)
        self.assertEqual({r["agent"] for r in s.harness.llm.log.records}, {"main", "explore_area#1"})

    def test_subagent_results_are_validated_against_the_result_shape(self):
        bad = {**EXPLORE, "confidence": 3}
        calls = []

        def sub(req):
            calls.append(req.tier)
            return json_reply(bad if len(calls) == 1 else {**EXPLORE, "confidence": 0.5})
        s = survey([self.explore_calls("q"), final()], sub=sub, cfg=SurveyConfig(**self.CFG))
        res = run(s)
        tool_msg = json.loads([x for x in res.loop.messages if x["role"] == "tool"][0]["content"])
        self.assertEqual(tool_msg["result"]["confidence"], 0.5)                                # one retry with the reason, then valid
        self.assertEqual(len(calls), 2)

    def test_several_explore_area_calls_run_in_parallel(self):
        SlowMock.in_flight = SlowMock.peak = 0
        s = survey([self.explore_calls("billing?", "jobs?", "api?"), final()], cfg=SurveyConfig(**self.CFG), llm_cls=SlowMock, max_parallel=4)
        res = run(s)
        self.assertEqual(SlowMock.peak, 3)                                                    # all three subagents were in flight together
        tool_msgs = [json.loads(x["content"]) for x in res.loop.messages if x["role"] == "tool"]
        self.assertEqual([m["status"] for m in tool_msgs], ["ok"] * 3)
        self.assertEqual({m["agent"] for m in tool_msgs}, {"explore_area#1", "explore_area#2", "explore_area#3"})
        self.assertEqual(len([c for c in s.harness.llm.calls if c.tier == "cheap"]), 3)

    def test_subagents_are_charged_to_phase_a_and_get_the_budget_they_ask_for(self):
        s = survey([tc(("explore_area", {"question": "a", "max_steps": 3, "max_tokens": 4000}), ("explore_area", {"question": "b"})), final()],
                   cfg=SurveyConfig(**self.CFG, explore_budget={"tokens": 9000, "steps": 5}))
        res = run(s)
        tool_msgs = [json.loads(x["content"]) for x in res.loop.messages if x["role"] == "tool"]
        self.assertEqual(tool_msgs[0]["usage"]["limit"], {"tokens": 4000, "cost": None, "steps": 3})
        self.assertEqual(tool_msgs[1]["usage"]["limit"], {"tokens": 9000, "cost": None, "steps": 5})
        logged = sum(r["tokens_in"] + r["tokens_out"] for r in s.harness.llm.log.records)
        self.assertEqual(res.state.budget.used["tokens"], logged)                              # main + both children
        self.assertEqual(s.harness.budget.used["tokens"], logged)

    def test_parallel_subagents_stay_within_the_budget(self):
        """Phase A has 9000 tokens; every call costs 1000. The two children are cut to what is left, stop with budget:tokens,
        and the overshoot is at most the one call each had in flight when the budget ran out."""
        loop_forever = lambda req: Reply(tool_calls=(("grep", {"pattern": "def "}),), tokens_in=900, tokens_out=100)       # noqa: E731
        main = Reply(tool_calls=(("explore_area", {"question": "a"}), ("explore_area", {"question": "b"})), tokens_in=900, tokens_out=100)
        s = survey([main, final()], sub=loop_forever, cfg=SurveyConfig(**self.CFG, budget={"tokens": 9000}), llm_cls=SlowMock)
        res = run(s)
        tool_msgs = [json.loads(x["content"]) for x in res.loop.messages if x["role"] == "tool"]
        self.assertEqual([m["status"] for m in tool_msgs], ["budget:tokens"] * 2)
        for m in tool_msgs:
            self.assertLessEqual(m["usage"]["limit"]["tokens"], 8000)                          # clipped to what the parent had left
            self.assertLessEqual(m["usage"]["used"]["tokens"], m["usage"]["limit"]["tokens"] + 1000)
        self.assertLessEqual(res.state.budget.used["tokens"], 9000 + 2 * 1000)
        self.assertGreaterEqual(res.state.budget.used["tokens"], 7000)                         # they ran until the next call no longer fit
        self.assertEqual(s.harness.budget.used["tokens"], res.state.budget.used["tokens"])      # all of it charged up to the run

    def test_the_main_agent_decides_what_to_keep_from_a_subagent(self):
        s = survey([self.explore_calls("what is app?"),
                    tc(("set_hypothesis", {"scope": "app", "text": "pricing and invoices (per the explorer, confidence 0.8)"}),
                       ("write_component_model", {"model": MODEL, "reason": "app and api are the shop"})),
                    final()], cfg=SurveyConfig(**self.CFG))
        res = run(s)
        self.assertEqual(res.state.hypotheses["app"], "pricing and invoices (per the explorer, confidence 0.8)")
        self.assertEqual(res.model.version, 1)                                                # only what the main agent wrote counts
        self.assertEqual(res.state.questions, {})

    def test_a_failed_subagent_is_a_result_not_an_exception(self):
        from harness import LLMError
        s = survey([self.explore_calls("q"), final()], sub=lambda req: LLMError("HTTP 500: down"), cfg=SurveyConfig(**self.CFG))
        res = run(s)
        tool_msg = json.loads([x for x in res.loop.messages if x["role"] == "tool"][0]["content"])
        self.assertEqual((tool_msg["status"], tool_msg["result"]), ("error", None))
        self.assertEqual(res.status, "final")


class Flow(unittest.TestCase):
    def test_a_whole_survey_with_subagents_ends_with_issues_ready(self):
        add = tc(("add_question", {"text": "what do config and lib hold?", "est_blocks": 12}),
                 ("add_question", {"text": "is ts a client or a service?", "est_blocks": 30}))
        s = survey([*all_hyps(), add,
                    tc(("explore_area", {"question": "is ts a client or a service?"}), ("explore_area", {"question": "what do config and lib hold?"})),
                    tc(("resolve_question", {"question_id": "Q2", "answer": "a service"}), ("resolve_question", {"question_id": "Q1", "answer": "helpers"})),
                    write()], cfg=SurveyConfig(explore_area_min_blocks=10))
        res = run(s)
        self.assertEqual((res.status, res.complete), ("complete", True))
        self.assertEqual(res.model.version, 1)
        self.assertTrue(res.issues)
        self.assertEqual(res.state.open_questions(), [])
        self.assertEqual(res.applied.counts()["blocks"], 69)
        self.assertEqual(res.check.graph.size["shop"], len(res.applied.blocks_of("shop")))
        u = res.state.budget.snapshot()["used"]
        self.assertEqual(u["tokens"], sum(r["tokens_in"] + r["tokens_out"] for r in s.harness.llm.log.records))
        self.assertEqual(u["steps"], len(main_calls(s)) + 2 * 1)                               # main steps + one step per subagent

    def test_a_budget_object_for_the_whole_run_caps_phase_a(self):
        s = survey([hyps(TOPS[:2]), hyps(TOPS[2:4])], budget=Budget(steps=1))
        res = run(s)
        self.assertEqual((res.status, len(main_calls(s))), ("budget:steps", 1))


if __name__ == "__main__":
    unittest.main()
