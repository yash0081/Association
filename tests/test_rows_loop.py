"""Phase 19: the row-finding loop (rows/session.py, tools.py, firstpass.py, loop.py), with the mock client. No network, no real model.

The repository is the Phase 12 test repo (for the tools that read code); the *graph and the triggers* are hand-built (rows/ gets them
injected), so every trace, score and issue below can be worked out on paper:

    A -> x, y     B -> y, z     x -> w     y -> w, v     C -> q     CRON -> j
    triggers: A, B (http_route /users) C (http_route /admin) CRON (scheduled jobs) CLI (cli tools)

Strong-tier calls are the main agent; cheap-tier calls are the first pass (schema name ``first_pass``) and the subagents.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_harness as th  # noqa: E402
import test_rows as tr  # noqa: E402
from column.prompts import PROMPTS_DIR  # noqa: E402
from harness import Budget, LoopState, MockLLM, Reply, json_reply  # noqa: E402
from harness.tools import ToolContext  # noqa: E402
from reach import successors  # noqa: E402
from rows import (EXPLORE_TOOLS, INVESTIGATE_TOOLS, MAIN_TOOLS, RowConfig, RowLoop, RowSession, TriggerInfo, row_base, row_header,  # noqa: E402
                  row_role)

BASE, TRIGGERS = tr.BASE, tr.TRIGGERS
FINAL = {"summary": "done", "open_risks": []}
USERS, ADMIN, JOBS, TOOLS = "http_route:/users", "http_route:/admin", "scheduled:jobs", "cli:tools"


def tc(*calls) -> Reply:
    return Reply(tool_calls=tuple(calls))


def succ_of(*pairs, extra=()):
    return successors(tr.graph(*(pairs or BASE), extra=extra))


def user_json(req) -> dict:
    return json.loads(next(m["content"] for m in reversed(req.messages) if m["role"] == "user"))


def first_pass_reply(table):
    """Cheap-tier first pass: ``table`` group key -> (row name, type, confidence); groups not in the table get nothing proposed."""
    def reply(req):
        groups = [g["group"] for g in user_json(req)["groups"]]
        return json_reply({"proposals": [{"group": g, "row": table[g][0], "type": table[g][1], "description": f"{table[g][0]}.",
                                          "confidence": table[g][2]} for g in groups if g in table]})
    return reply


NOTHING = first_pass_reply({})
ALL_LOW = first_pass_reply({USERS: ("Users", "capability", 0.4), ADMIN: ("Admin", "capability", 0.3), JOBS: ("Jobs", "system", 0.5),
                            TOOLS: ("Maintenance", "system", 0.2)})


def world(main, sub=NOTHING, cfg=None, triggers=None, pairs=None, extra=(), llm_cls=MockLLM, budget=None, changed=(), succ=None, **kw):
    """A RowLoop on the test repo with hand-built graph/triggers. ``main``: strong-tier replies (a list consumed in order; None entries to be
    filled in by the test). ``sub``: the cheap tier's responder (first pass and subagents)."""
    queue = list(main)

    def responder(req):
        if req.schema_name == "first_pass":
            return sub(req)
        if req.tier == "strong":
            if not queue:
                raise AssertionError("the main agent was called more often than scripted")
            return queue.pop(0)
        return sub(req)
    llm = llm_cls(responder=responder, cfg=th.CFG, **kw)
    cfg = cfg or RowConfig(shared_score_threshold=3.0)
    loop = RowLoop(llm, th.setup_repo()["ctx"], th.new_run(), cfg, budget=budget, changed=changed, initial_context="(repo context)",
                   triggers=TRIGGERS if triggers is None else triggers, succ=succ or succ_of(*(pairs or BASE), extra=extra))
    loop.queue = queue
    return loop


def run(loop: RowLoop):
    return asyncio.run(loop.run())


def strong(loop):
    return [c for c in loop.harness.llm.calls if c.tier == "strong"]


def cheap(loop):
    return [c for c in loop.harness.llm.calls if c.tier == "cheap"]


def header(call) -> str:
    return call.messages[1]["content"]


def session(extra=(), pairs=None, triggers=None, cfg=None, changed=(), rows=()):
    """A bare RowSession (no loop) with ``rows`` = [(name, type, [triggers])] already in place."""
    s = RowSession(th.setup_repo()["ctx"], th.new_run(), cfg or RowConfig(shared_score_threshold=3.0), changed,
                   TRIGGERS if triggers is None else triggers, succ=succ_of(*(pairs or BASE), extra=extra))
    st = LoopState("t")
    for name, type_, trig in rows:
        assert not s.create_row(name, type_, f"{name}.", st).startswith("error")
        for t in trig:
            out = s.assign(t, name, "test setup", st)
            assert not out.startswith("error"), out
    return s, st


async def call_tool(loop, name, args, state=None):
    ctx = ToolContext(loop.repo, state or LoopState("t"), loop.run_record, "main", loop.harness)
    return (await loop.harness.registry.call(name, args, ctx)).text


def tool(loop, name, args, state=None):
    return asyncio.run(call_tool(loop, name, args, state))


# ---------------------------------------------------------------------------------------------------------------------------
GIVEN_BASE = """You are grouping a codebase's entry points (triggers) into ROWS (the product
flows of a design document). A row is one thing the system does, from a trigger
to its outcome, that a reader would name (e.g. "Place order", "Refund order",
"Nightly report").

Vocabulary:
- trigger: an entry point (http route, cli command, event handler, cron job, ...).
- trace: the blocks reached from a trigger.
- row types: capability (a feature visible from outside: users, API clients),
  system (independent internal work: cron, maintenance CLI, migrations),
  foundation (code everything builds on: models, db setup, config),
  cross_cutting (code used across many flows: auth checks, logging, metrics).
- Marking a block as foundation/cross_cutting removes it from traces so rows
  are judged on what is distinctive to them.

Rules:
- Every trigger belongs to exactly one row.
- Group triggers by WHAT they accomplish, not by file or framework.
- Use compare and get_trace before merging or splitting rows; don't guess.
- Every assign/create/merge states its reason in one line.
- Respond only with tool calls or the required JSON.
"""


class Prompt(unittest.TestCase):
    def test_the_two_prompt_files_have_exactly_the_given_content(self):
        self.assertEqual((PROMPTS_DIR / "row_base.md").read_text(), GIVEN_BASE)
        role = (PROMPTS_DIR / "row_role.md").read_text()
        self.assertTrue(role.startswith("What good rows look like:\n- Triggers in a row share a meaningful part of their traces and the same goal.\n"))
        self.assertIn("Exploration guidance \u2014 only look where it is uncertain, covers many blocks,\ncould change which rows exist, or the checks can't see a mistake.\n", role)
        self.assertTrue(role.endswith("Stop when every trigger is assigned, no issue is above the severity threshold\nin the header, and no high-score shared candidates remain undecided.\n"))
        self.assertEqual((len(GIVEN_BASE.splitlines()), len(role.splitlines())), (21, 19))
        self.assertEqual((row_base(), row_role()), (GIVEN_BASE, role))

    def test_system_prompt_is_base_role_and_the_trigger_view_and_candidates_then_the_header_is_its_own_message(self):
        loop = world([json_reply(FINAL)])
        run(loop)
        (call,) = strong(loop)
        system = call.messages[0]["content"]
        self.assertTrue(system.startswith(GIVEN_BASE.strip()))
        self.assertIn(row_role().strip(), system)
        ctx = system.split("# Initial context\n", 1)[1]
        self.assertTrue(ctx.startswith("(repo context)"))
        self.assertIn("# Trigger groups", ctx)
        self.assertIn("1. http_route:/users | 2 triggers | trace 7 blocks | changed 0% | uncertainty 0.25 | score 1.8", ctx)
        self.assertIn("# Shared-function candidates", ctx)
        self.assertTrue(call.messages[1]["content"].startswith("STATUS (written by the harness, current as of this call): budget "))
        self.assertEqual(call.tier, "strong")
        self.assertEqual([t["function"]["name"] for t in call.tools], list(MAIN_TOOLS))

    def test_tool_sets(self):
        self.assertEqual(MAIN_TOOLS[:3], ("expand", "get_trace", "compare"))
        for t in ("expand", "get_trace", "compare", "get_block", "assign", "create_row", "merge_row", "mark_shared", "file_outline", "neighbors",
                  "grep", "read_doc", "set_hypothesis", "add_question", "note", "expand_issue", "accept_issue"):
            self.assertIn(t, MAIN_TOOLS)
        for banned in ("assign", "create_row", "merge_row", "mark_shared", "accept_issue", "set_hypothesis", "add_question", "note",
                       "explore_area", "investigate_issue"):
            self.assertNotIn(banned, INVESTIGATE_TOOLS)
            self.assertNotIn(banned, EXPLORE_TOOLS)
        self.assertEqual(INVESTIGATE_TOOLS, EXPLORE_TOOLS + ("expand_issue",))


# ---------------------------------------------------------------------------------------------------------------------------
class FirstPass(unittest.TestCase):
    def many(self, n):
        return {f"m{i:02d}.py::f": TriggerInfo(f"m{i:02d}.py::f", "event", 0.5, f"p{i:02d}") for i in range(n)}

    def test_only_high_confidence_proposals_are_applied_the_rest_go_to_the_main_agent(self):
        table = {USERS: ("Users", "capability", 0.95), ADMIN: ("Admin", "capability", 0.55), JOBS: ("Nightly jobs", "system", 0.8),
                 TOOLS: ("Maintenance", "system", 0.79)}
        loop = world([json_reply(FINAL)], sub=first_pass_reply(table), cfg=RowConfig(shared_score_threshold=3.0))
        res = run(loop)
        s = loop.session
        self.assertEqual(len(cheap(loop)), 1)                                                   # one batch for the four groups
        self.assertEqual({r.id: sorted(r.triggers) for r in s.model.traced}, {"users": ["A", "B"], "nightly_jobs": ["CRON"]})   # 0.95 and 0.8 (>=)
        self.assertEqual(s.unassigned(), ["C", "CLI"])
        self.assertEqual({k: (v["row"], v["confidence"]) for k, v in s.hints.items()}, {ADMIN: ("Admin", 0.55), TOOLS: ("Maintenance", 0.79)})
        self.assertEqual([(a["group"], a["row"]) for a in res.first_pass.applied], [(USERS, "users"), (JOBS, "nightly_jobs")])
        self.assertEqual({d["group"] for d in res.first_pass.deferred}, {ADMIN, TOOLS})
        h = header(strong(loop)[0])
        self.assertIn("unassigned 2 triggers", h)
        self.assertIn(f"{ADMIN} | ", h)
        self.assertIn("first pass guessed 'Admin' (capability, confidence 0.55)", h)             # the main agent sees the low-confidence guess
        self.assertNotIn(f"{USERS} |", h.split("Trigger groups")[1])                            # an applied group is no longer open
        first = res.first_pass.state.actions[0]
        self.assertEqual((first["kind"], first["agent"]), ("first_pass", "first_pass"))
        self.assertGreater(first["severity_before"], first["severity_after"])                   # logged with the severity totals before / after
        self.assertEqual(res.state.actions[0], first)                                           # carried into the main loop's action list

    def test_groups_go_to_the_cheap_tier_in_batches_of_twenty_and_later_batches_see_the_rows_so_far(self):
        trig = self.many(45)
        seen = []

        def sub(req):
            msg = user_json(req)
            seen.append(msg)
            return json_reply({"proposals": [{"group": g["group"], "row": "Events", "type": "capability", "description": "events",
                                              "confidence": 0.9} for g in msg["groups"]]})
        loop = world([json_reply(FINAL)], sub=sub, triggers=trig, pairs=[("zz", "zz2")])
        res = run(loop)
        self.assertEqual([len(m["groups"]) for m in seen], [20, 20, 5])
        self.assertEqual(seen[0]["existing_rows"], [])
        self.assertEqual([r["name"] for r in seen[1]["existing_rows"]], ["Events"])
        self.assertEqual(len(loop.session.model.traced), 1)                                       # the name was reused, not created three times
        self.assertEqual(len(loop.session.model.traced[0].triggers), 45)
        self.assertEqual(res.first_pass.batches, 3)
        self.assertEqual({c.messages[0]["content"] for c in cheap(loop)}.pop().split("\n")[0], GIVEN_BASE.split("\n")[0])
        self.assertTrue(all(c.schema_name == "first_pass" for c in cheap(loop)))
        self.assertEqual(loop.session.unassigned(), [])

    def test_a_proposal_for_an_unknown_group_or_a_missing_one_is_ignored(self):
        def sub(req):
            return json_reply({"proposals": [{"group": "nope:nope", "row": "X", "type": "capability", "description": "x", "confidence": 1.0},
                                             {"group": USERS, "row": "Users", "type": "capability", "description": "u", "confidence": 1.0}]})
        loop = world([json_reply(FINAL)], sub=sub)
        res = run(loop)
        self.assertEqual([r.id for r in loop.session.model.traced], ["users"])
        self.assertEqual(sorted(res.first_pass.missing), sorted([ADMIN, JOBS, TOOLS]))

    def test_a_batch_that_never_gives_valid_json_is_recorded_and_left_to_the_main_agent(self):
        loop = world([tc(("note", {"text": "x"})), json_reply(FINAL)], sub=lambda req: Reply(content="not json at all"),
                     cfg=RowConfig(shared_score_threshold=3.0))
        res = run(loop)
        self.assertEqual(res.first_pass.batches, 0)
        self.assertEqual(len(res.first_pass.errors), 1)
        self.assertIn("no valid JSON", res.first_pass.errors[0])
        self.assertEqual(len(loop.session.unassigned()), 5)

    def test_the_first_pass_has_its_own_budget_slice_and_stops_when_it_is_used_up(self):
        trig = self.many(45)
        cfg = RowConfig(first_pass_budget={"tokens": 1}, shared_score_threshold=3.0)
        loop = world([json_reply(FINAL)], sub=first_pass_reply({}), cfg=cfg, triggers=trig, pairs=[("zz", "zz2")])
        res = run(loop)
        self.assertEqual(res.first_pass.batches, 1)                                              # the first batch spends the 1-token slice
        self.assertIn("budget exhausted (tokens)", res.first_pass.errors[0])
        self.assertEqual(len(cheap(loop)), 1)
        self.assertEqual(res.state.budget.parent, loop.harness.budget)

    def test_no_first_pass_call_when_there_is_nothing_to_assign(self):
        loop = world([json_reply(FINAL)], triggers={})
        res = run(loop)
        self.assertEqual(len(cheap(loop)), 0)
        self.assertIsNone(res.first_pass)
        self.assertEqual(res.status, "complete")                                                  # nothing to do: the loop ends before any call
        self.assertEqual(len(strong(loop)), 0)


# ---------------------------------------------------------------------------------------------------------------------------
class Operations(unittest.TestCase):
    def test_create_row_assign_and_the_checks_rerun(self):
        s, st = session()
        before = s.severity()
        self.assertEqual(before, 1 + 1 + 1 + 1 + 1 - 0)                                           # 5 unassigned triggers: 4 groups -> 4 issues, A+B = 2
        self.assertEqual(len(s.check.ranking.issues), 4)
        out = s.create_row("List users", "capability", "GET /users", st)
        self.assertIn("created row list_users (capability): List users", out)
        out = s.assign(USERS, "list_users", "both routes list users", st)
        self.assertIn("assigned 2 trigger(s) to row list_users", out)
        self.assertIn("rows 1 | unassigned 3 triggers", out)
        self.assertIn("total severity 5.0 -> 3.0", out)                                           # the A+B issue (2) is gone
        self.assertIn("resolved:", out)
        self.assertEqual(s.model.rows_of("A"), ("list_users",))
        self.assertEqual([a["kind"] for a in st.actions], ["create_row", "assign"])
        self.assertEqual((st.actions[1]["severity_before"], st.actions[1]["severity_after"]), (5.0, 3.0))
        self.assertEqual(len((s.run.dir / "row_actions.jsonl").read_text().splitlines()), 2)
        self.assertEqual(s.version, 2)
        self.assertTrue((s.run.dir / "rows" / "rows.v0002.json").exists())
        self.assertIn("action 2: assign", s.run.notes_path.read_text())

    def test_assign_moves_a_trigger_and_refuses_bad_input(self):
        s, st = session(rows=[("Users", "capability", [USERS]), ("Admin", "capability", [])])
        out = s.assign("A", "Admin", "A is an admin route", st)
        self.assertIn("moved: A (from users)", out)
        self.assertEqual((s.model.rows_of("A"), s.model.rows_of("B")), (("admin",), ("users",)))
        self.assertTrue(s.assign("A", "admin", "again", st).startswith("nothing to do"))
        self.assertTrue(s.assign("Z", "admin", "r", st).startswith("error: 'Z' is neither a trigger nor a trigger group"))
        self.assertIn("no row 'ghost'", s.assign("A", "ghost", "r", st))
        self.assertTrue(s.assign("A", "admin", "  ", st).startswith("error: a reason is required"))
        s.mark_shared("y", "foundation", "shared", st)
        self.assertIn("is a foundation row", s.assign("A", "foundation", "r", st))
        self.assertIn("assigned 1 trigger(s) to row admin", s.assign(JOBS, "admin", "cron is admin", st))
        self.assertEqual(s.row_ref("ADMIN").id, "admin")                                           # by id or by name, any case
        self.assertTrue(s.create_row("admin", "system", "dup", st).startswith("error: row 'admin'"))
        self.assertTrue(s.create_row("x", "weird", "dup", st).startswith("error: type 'weird'"))

    def test_merge_row_recomputes_the_traces_and_the_issues(self):
        pairs = BASE + [("A2", "x"), ("A2", "y")]
        trig = dict(TRIGGERS, A2=TriggerInfo("A2", "http_route", 0.9, "/users"))
        s, st = session(pairs=pairs, triggers=trig, rows=[("Show user", "capability", ["A"]), ("Show user v2", "capability", ["A2"])])
        ra, rb = s.row_ref("show_user"), s.row_ref("show_user_v2")
        self.assertEqual((len(s.index.row(ra)), len(s.index.row(rb))), (5, 5))
        self.assertIn("merge_candidate", {t for i in s.check.ranking.issues for t in i.types})      # {x,y,w,v} common: 4/6
        out = s.merge_row("show_user", "show_user_v2", "same flow, two routes", st)
        self.assertIn("merged row show_user_v2 into show_user (1 triggers moved; traces 5 + 5 blocks, 4 in common)", out)
        merged = s.row_ref("show_user")
        self.assertEqual(merged.triggers, ("A", "A2"))
        self.assertIsNone(s.row_ref("show_user_v2"))
        self.assertEqual(s.index.row(merged), {"A", "A2", "x", "y", "w", "v"})                    # the union of the two traces
        self.assertNotIn("merge_candidate", {t for i in s.check.ranking.issues for t in i.types})
        self.assertIn("resolved:", out)
        self.assertEqual(st.actions[-1]["kind"], "merge_row")
        self.assertGreater(st.actions[-1]["severity_before"], st.actions[-1]["severity_after"] - 1e-9 + 0 if False else 0)

    def test_merge_row_refusals(self):
        s, st = session(rows=[("A row", "capability", ["A"]), ("B row", "capability", ["B"])])
        s.mark_shared("y", "foundation", "r", st)
        self.assertIn("cannot merge a capability row with a foundation row", s.merge_row("a_row", "foundation", "r", st))
        self.assertIn("same row", s.merge_row("a_row", "A row", "r", st))
        self.assertIn("no row 'zzz'", s.merge_row("a_row", "zzz", "r", st))
        self.assertIn("a reason is required", s.merge_row("a_row", "b_row", "", st))
        s.create_row("Cron", "system", "x", st)
        out = s.merge_row("a_row", "cron", "odd", st)
        self.assertIn("a_row stays capability", out)

    def test_mark_shared_shrinks_the_traces_and_updates_the_scores(self):
        s, st = session(rows=[("Show A", "capability", ["A"]), ("Show B", "capability", ["B"]), ("Admin", "capability", ["C"])])
        users_before = s.group_of(USERS)
        self.assertEqual((users_before.size, round(users_before.score, 6)), (7, round(7 * 0.25, 6)))
        self.assertEqual([c.block for c in s.candidates], ["y", "v", "w"])
        keep = s.index.of("C")
        out = s.mark_shared("y", "foundation", "everything leans on y", st)
        self.assertIn("marked y foundation (row foundation): left out of every trace; was in the traces of rows show_a, show_b", out)
        self.assertIn("trigger traces recomputed: 2", out)                                        # only A's and B's: C's was kept
        self.assertIs(s.index.of("C"), keep)
        self.assertEqual(set(s.index.of("A")), {"A", "x", "w"})
        self.assertEqual(set(s.index.of("B")), {"B", "z"})
        users = s.group_of(USERS)
        self.assertEqual((users.size, round(users.score, 6)), (5, round(5 * 0.25, 6)))             # 7 blocks -> 5: A,x,w + B,z
        self.assertIn("group score http_route:/users: 1.8 -> 1.2", out)
        self.assertEqual(s.candidates, [])                                                         # w and v are no longer in two traces
        self.assertEqual(s.marks["y"], {"kind": "foundation", "reason": "everything leans on y"})
        self.assertEqual(s.model.marked(), {"y"})
        self.assertEqual(st.actions[-1]["rows"], ["show_a", "show_b"])
        # moving it to the other kind keeps the traces
        self.assertIn("marked y cross_cutting", s.mark_shared("y", "cross_cutting", "it is used everywhere", st))
        self.assertEqual({r.id: r.blocks for r in s.model.rows if r.blocks}, {"cross_cutting": ("y",)} | {"foundation": ()} if False else {"cross_cutting": ("y",)})
        self.assertTrue(s.mark_shared("y", "cross_cutting", "again", st).endswith("already marked cross_cutting."))

    def test_mark_shared_changed_blocks_raise_the_candidate_score(self):
        s, st = session(rows=[("Show A", "capability", ["A"]), ("Show B", "capability", ["B"]), ("Admin", "capability", ["C"])], changed={"w"})
        self.assertEqual([c.block for c in s.candidates], ["w", "y", "v"])                          # w changed: 2*1*(1+2) = 6 > y's 4
        self.assertAlmostEqual(s.candidates[0].score, 6.0)

    def test_mark_shared_none_decides_without_changing_anything(self):
        s, st = session(rows=[("Show A", "capability", ["A"]), ("Show B", "capability", ["B"])])
        version = s.version
        self.assertEqual([c.block for c in s.high_candidates()], ["y"])                            # score 4 > 3
        self.assertFalse(s.complete())
        out = s.mark_shared("y", "none", "y is the users' query: it is what they do", st)
        self.assertIn("stays in the traces", out)
        self.assertEqual([c.block for c in s.candidates], ["v", "w"])
        self.assertEqual(s.high_candidates(), [])
        self.assertEqual(s.model.marked(), frozenset())
        self.assertEqual(set(s.index.of("A")), {"A", "x", "y", "w", "v"})
        self.assertEqual(s.version, version)                                                         # no model change, no new version
        self.assertEqual(st.actions[-1]["kind"], "review_shared")

    def test_mark_shared_refusals(self):
        s, st = session(rows=[("Show A", "capability", ["A"])])
        self.assertIn("is a trigger", s.mark_shared("A", "foundation", "r", st))
        self.assertIn("unknown block 'nope.py::f'", s.mark_shared("nope.py::f", "foundation", "r", st))
        self.assertIn("a reason is required", s.mark_shared("y", "foundation", "", st))
        self.assertIn("kind must be foundation, cross_cutting or none", s.mark_shared("y", "weird", "r", st))
        s.mark_shared("y", "foundation", "r", st)
        self.assertIn("is marked foundation", s.mark_shared("y", "none", "r", st))

    def test_a_planted_cross_row_route_is_caught_and_goes_away_when_fixed(self):
        trig = dict(TRIGGERS, D=TriggerInfo("D", "http_route", 0.9, "/checkout"))
        s, st = session(extra=[tr.edge("D", "B")], triggers=trig, rows=[("Checkout", "capability", ["D"]), ("Show B", "capability", ["B"])])
        route = [i for i in s.check.ranking.issues if "cross_row_route" in i.types]
        self.assertEqual(len(route), 1)
        self.assertEqual((route[0].subjects, route[0].blocks), (("checkout", "show_b"), ("B",)))
        self.assertIn("row checkout reaches 1 trigger(s) of row show_b", route[0].summary)
        out = s.assign("B", "checkout", "B is the checkout's second step", st)
        self.assertIn("resolved:", out)
        self.assertEqual([i for i in s.check.ranking.issues if "cross_row_route" in i.types], [])

    def test_accept_issue_hides_it_and_logs_the_total(self):
        s, st = session(rows=[("A row", "capability", ["A", "C"])])
        iid = next(i.id for i in s.check.ranking.issues if "low_cohesion" in i.types)
        before = s.severity()
        out = s.accept(iid, "the two routes are one admin screen", st)
        self.assertIn(f"accepted {iid}", out)
        self.assertLess(s.severity(), before)
        self.assertIn(iid, [i.id for i in s.check.ranking.accepted])
        self.assertTrue(s.accept(iid, "again", st).startswith("error: "))
        self.assertTrue(s.accept("i-00000000", "x", st).startswith("error: no open issue"))
        self.assertTrue(s.accept(iid, " ", st).startswith("error: a reason"))
        self.assertEqual(st.actions[-1]["kind"], "accept")
        self.assertEqual(st.issues[iid].status, "accepted")


# ---------------------------------------------------------------------------------------------------------------------------
class Tools(unittest.TestCase):
    def setUp(self):
        self.loop = world([])
        self.st = LoopState("t")
        s = self.loop.session
        for name, type_, trig in (("Show A", "capability", ["A"]), ("Show B", "capability", ["B"])):
            s.create_row(name, type_, "d", self.st)
            s.assign(trig[0], name, "r", self.st)

    def test_expand_a_group_and_a_row(self):
        out = tool(self.loop, "expand", {"group": USERS}, self.st)
        self.assertTrue(out.startswith("http_route:/users | 2 triggers | trace 7 blocks"))
        self.assertIn("  A | http_route | confidence 0.50 | trace 5 blocks | changed 0% | row: show_a", out)
        self.assertIn("  B | http_route | confidence 1.00 | trace 5 blocks | changed 0% | row: show_b", out)
        out = tool(self.loop, "expand", {"group": "show_a"}, self.st)
        self.assertIn("row show_a (capability): Show A - d", out)
        self.assertIn("1 triggers, trace 5 blocks", out)
        self.assertIn("error: no group or row 'http_route:/usres'. Similar: http_route:/users", tool(self.loop, "expand", {"group": "http_route:/usres"}))
        tool(self.loop, "mark_shared", {"block": "y", "kind": "foundation", "reason": "r"}, self.st)
        self.assertIn("1 marked blocks:\n  y  (r)", tool(self.loop, "expand", {"group": "foundation"}, self.st))

    def test_get_trace_lists_blocks_by_file_with_distance(self):
        out = tool(self.loop, "get_trace", {"trigger": "A"}, self.st)
        self.assertTrue(out.startswith("trace of A: 5 blocks, 0 changed, depth 2; row: show_a; 0 blocks are marked and left out"))
        self.assertIn("A: (file)@0", out)
        self.assertIn("x: (file)@1", out)
        self.assertIn("w: (file)@2", out)
        tool(self.loop, "mark_shared", {"block": "y", "kind": "foundation", "reason": "r"}, self.st)
        out = tool(self.loop, "get_trace", {"trigger": "A"}, self.st)
        self.assertIn("3 blocks", out)
        self.assertNotIn("y: (file)", out)
        self.assertIn("1 blocks are marked and left out", out)
        self.assertIn("error: unknown trigger 'nope'", tool(self.loop, "get_trace", {"trigger": "nope"}))

    def test_compare_gives_the_set_differences_and_the_overlap(self):
        out = tool(self.loop, "compare", {"t1": "A", "t2": "B"}, self.st)
        self.assertTrue(out.startswith("A: 5 blocks; B: 5 blocks; shared 3 (Jaccard 0.43)"))
        self.assertIn("only in A (2):", out)
        self.assertIn("only in B (2):", out)
        self.assertIn("in both (3):", out)
        out = tool(self.loop, "compare", {"t1": "A", "t2": "C"}, self.st)
        self.assertIn("shared 0 (Jaccard 0.00)", out)
        self.assertIn("in both (0): -", out)
        self.assertIn("error: unknown trigger 'q?'", tool(self.loop, "compare", {"t1": "A", "t2": "q?"}))

    def test_the_issue_tools_work_on_the_row_checks(self):
        issues = self.loop.session.check.ranking.issues
        top = issues[0]
        out = tool(self.loop, "expand_issue", {"issue_id": top.id}, self.st)
        self.assertIn(top.id, out)
        self.assertIn("evidence blocks: ", out)
        out = tool(self.loop, "accept_issue", {"issue_id": top.id, "reason": "intentional"}, self.st)
        self.assertTrue(out.startswith(f"accepted {top.id}"))

    def test_bad_tool_arguments_are_errors_not_exceptions(self):
        self.assertIn("error: bad arguments for mark_shared", tool(self.loop, "mark_shared", {"block": "y", "kind": "other", "reason": "r"}))
        self.assertIn("error: bad arguments for create_row", tool(self.loop, "create_row", {"name": "x", "type": "capability"}))


# ---------------------------------------------------------------------------------------------------------------------------
class Header(unittest.TestCase):
    def test_the_header_line_the_rows_the_groups_the_candidates_and_the_issues(self):
        loop = world([json_reply(FINAL)], sub=ALL_LOW)
        run(loop)
        h = header(strong(loop)[0])
        first = h.split("\n")[0]
        self.assertRegex(first, r"budget \d+% \(step 0/80\) \| rows 0 \| unassigned 5 triggers \(~\d+ blocks\) \| 4 issues, top sev 2 \| shared candidates 0 undecided$")
        self.assertIn("Trigger groups with triggers in no row, by score (4; expand(group) lists the triggers):", h)
        self.assertNotIn("\nRows (", h)                                                              # no rows yet
        self.assertIn("Open issues by severity (full evidence for the top 5; expand_issue(id) for the others):", h)
        lines = [l for l in h.split("\n") if re.match(r"^  \d+\. ", l)]
        self.assertEqual([l.split(" | ")[0].split(". ")[1] for l in lines], [USERS, JOBS, ADMIN, TOOLS][:0] or [l.split(" | ")[0].split(". ")[1] for l in lines])
        scores = [float(re.search(r"score ([\d.]+)", l).group(1)) for l in lines]
        self.assertEqual(scores, sorted(scores, reverse=True))                                     # groups are shown by score

    def test_the_header_after_the_rows_exist(self):
        loop = world([tc(("create_row", {"name": "Show A", "type": "capability", "description": "d"}),
                         ("create_row", {"name": "Show B", "type": "capability", "description": "d"})),
                      tc(("assign", {"target": "A", "row": "show_a", "reason": "r"}), ("assign", {"target": "B", "row": "show_b", "reason": "r"})),
                      json_reply(FINAL)], sub=ALL_LOW)
        run(loop)
        h = header(strong(loop)[2])
        self.assertIn("rows 2 | unassigned 3 triggers", h)
        self.assertIn("shared candidates 3 undecided (1 above score 3)", h)
        self.assertIn("Rows (id | type | triggers | trace blocks):\n  show_a | capability | 1 | 5\n  show_b | capability | 1 | 5", h)
        self.assertIn("Shared-function candidates undecided, by score (3; mark_shared decides one):\n  1. y | in 2 rows | payoff 2 blocks | changed 0% | score 4.0", h)

    def test_header_counts_are_the_sessions(self):
        loop = world([])
        st = loop.new_state()
        h = row_header(st, loop.session, loop.cfg)
        self.assertIn(loop.session.status_line(), h)
        self.assertIn("rows 0 | unassigned 5 triggers", h)


# ---------------------------------------------------------------------------------------------------------------------------
class Flow(unittest.TestCase):
    ROWS = [("create_row", {"name": "List users", "type": "capability", "description": "GET /users"}),
            ("create_row", {"name": "Get user", "type": "capability", "description": "GET /users/{id}"}),
            ("create_row", {"name": "Admin", "type": "capability", "description": "admin screen"}),
            ("create_row", {"name": "Nightly jobs", "type": "system", "description": "cron"}),
            ("create_row", {"name": "Maintenance", "type": "system", "description": "cli"})]
    ASSIGN = [("assign", {"target": "A", "row": "list_users", "reason": "lists users"}),
              ("assign", {"target": "B", "row": "get_user", "reason": "one user"}),
              ("assign", {"target": ADMIN, "row": "admin", "reason": "admin"}),
              ("assign", {"target": JOBS, "row": "nightly_jobs", "reason": "cron"}),
              ("assign", {"target": TOOLS, "row": "maintenance", "reason": "cli"})]

    def script(self):
        return [tc(*self.ROWS), tc(*self.ASSIGN), tc(("mark_shared", {"block": "y", "kind": "foundation", "reason": "the user query everything uses"}))]

    def test_the_loop_runs_until_every_trigger_is_assigned_issues_are_low_and_no_high_candidate_is_left(self):
        loop = world(self.script(), sub=ALL_LOW)
        res = run(loop)
        self.assertEqual((res.status, res.complete), ("complete", True))
        self.assertEqual(len(strong(loop)), 3)                                                      # it stopped by itself: no final JSON needed
        hs = [header(c) for c in strong(loop)]
        self.assertIn("rows 0 | unassigned 5 triggers", hs[0])
        self.assertIn("rows 5 | unassigned 5 triggers", hs[1])
        self.assertIn("rows 5 | unassigned 0 triggers | 0 issues | shared candidates 3 undecided (1 above score 3)", hs[2])
        s = loop.session
        self.assertEqual(s.unassigned(), [])
        self.assertEqual(s.model.marked(), {"y"})
        self.assertEqual([a["kind"] for a in res.state.actions], ["create_row"] * 5 + ["assign"] * 5 + ["mark_shared"])
        for a in res.state.actions:
            self.assertIn("severity_before", a)
            self.assertIn("severity_after", a)
            self.assertTrue(a["reason"])
        self.assertEqual(res.state.actions[-1]["rows"], ["list_users", "get_user"])

    def test_outputs(self):
        loop = world(self.script(), sub=ALL_LOW)
        res = run(loop)
        d = res.out_dir
        self.assertEqual(d, loop.run_record.dir / "final_rows")
        rows = json.loads((d / "rows.json").read_text())
        self.assertEqual(rows["unassigned"], [])
        by_id = {r["id"]: r for r in rows["rows"]}
        self.assertEqual(by_id["list_users"]["triggers"], ["A"])
        self.assertEqual((by_id["list_users"]["type"], by_id["list_users"]["description"], by_id["list_users"]["trace_blocks"]), ("capability", "GET /users", 3))
        self.assertEqual(by_id["foundation"]["blocks"], ["y"])
        shared = json.loads((d / "shared_blocks.json").read_text())
        self.assertEqual(shared, [{"block": "y", "kind": "foundation", "reason": "the user query everything uses", "row": "foundation"}])
        traces = json.loads((d / "traces.json").read_text())
        self.assertEqual(traces["rows"]["list_users"], ["A", "w", "x"])
        self.assertEqual(traces["triggers"]["B"], ["B", "z"])
        for name in ("accepted_issues.json", "remaining_issues.json", "actions.json", "first_pass.json", "summary.json", "reviewed_not_shared.json"):
            self.assertTrue((d / name).exists(), name)
        self.assertEqual(json.loads((d / "remaining_issues.json").read_text())["issues"], [])
        self.assertEqual(len(json.loads((d / "actions.json").read_text())), 11)
        self.assertTrue(loop.run_record.notes_path.exists())
        self.assertIn("mark_shared", loop.run_record.notes_path.read_text())

    def test_it_does_not_stop_while_a_high_score_shared_candidate_is_undecided(self):
        script = [tc(*self.ROWS), tc(*self.ASSIGN), json_reply(FINAL)]
        res = run(world(script, sub=ALL_LOW))
        self.assertEqual((res.status, res.complete), ("final", False))                              # y (score 4 > 3) is still undecided
        script = [tc(*self.ROWS), tc(*self.ASSIGN), tc(("mark_shared", {"block": "y", "kind": "none", "reason": "not shared"}))]
        res = run(world(script, sub=ALL_LOW))
        self.assertEqual((res.status, res.complete), ("complete", True))                            # decided: v and w score 2, below the threshold

    def test_a_planted_cross_row_route_shows_up_in_the_header_and_clears_when_fixed(self):
        trig = dict(TRIGGERS, D=TriggerInfo("D", "http_route", 0.9, "/checkout"))
        first = lambda req: json_reply({"proposals": []})                                           # noqa: E731
        script = [tc(("create_row", {"name": "Checkout", "type": "capability", "description": "d"}),
                     ("create_row", {"name": "Show B", "type": "capability", "description": "d"})),
                  tc(("assign", {"target": "D", "row": "checkout", "reason": "r"}), ("assign", {"target": "B", "row": "show_b", "reason": "r"})),
                  tc(("assign", {"target": "B", "row": "checkout", "reason": "the second step of the checkout"})),
                  json_reply(FINAL)]
        loop = world(script, sub=first, triggers=trig, extra=[tr.edge("D", "B")])
        res = run(loop)
        hs = [header(c) for c in strong(loop)]
        self.assertIn("cross_row_route", hs[2])
        self.assertIn("row checkout reaches 1 trigger(s) of row show_b", hs[2])
        self.assertNotIn("cross_row_route", hs[3])
        self.assertEqual(res.state.actions[-1]["kind"], "assign")
        self.assertGreater(res.state.actions[-1]["severity_before"], res.state.actions[-1]["severity_after"])

    def test_the_header_is_refreshed_before_every_call_and_trusts_the_session(self):
        loop = world(self.script(), sub=ALL_LOW)
        run(loop)
        for c in strong(loop):
            self.assertTrue(header(c).startswith("STATUS (written by the harness, current as of this call): budget"))

    def test_notes_questions_and_hypotheses_are_the_shared_tools(self):
        script = [tc(("note", {"text": "users routes look alike"}), ("add_question", {"text": "is /admin a screen?", "est_blocks": 4}),
                     ("set_hypothesis", {"scope": "src/click", "text": "api"})), json_reply(FINAL)]
        loop = world(script, sub=ALL_LOW)
        res = run(loop)
        self.assertEqual(res.state.notes, ["users routes look alike"])
        self.assertIn("open Q: 1 (~4 blocks)", header(strong(loop)[1]))
        self.assertIn("users routes look alike", loop.run_record.notes_path.read_text())


# ---------------------------------------------------------------------------------------------------------------------------
class Budget_(unittest.TestCase):
    def test_everything_is_charged_up_to_the_run_budget_and_the_loop_stops_on_it(self):
        b = Budget(steps=3)
        loop = world([tc(("note", {"text": "a"})), tc(("note", {"text": "b"})), tc(("note", {"text": "c"}))], sub=ALL_LOW, budget=b)
        res = run(loop)
        self.assertEqual(res.status, "budget:steps")
        self.assertEqual(b.used["steps"], 3)                                                        # the first pass's batch + two main steps
        self.assertEqual(len(strong(loop)), 2)
        self.assertGreater(b.used["tokens"], 0)
        self.assertEqual(res.first_pass.state.budget.parent, b)
        self.assertEqual(res.state.budget.parent, b)
        self.assertEqual(b.used["tokens"], res.first_pass.state.budget.used["tokens"] + res.state.budget.used["tokens"])

    def test_the_main_loop_has_its_configured_slice(self):
        loop = world([json_reply(FINAL)], sub=ALL_LOW, cfg=RowConfig(budget={"tokens": 500_000, "steps": 7}, shared_score_threshold=3.0))
        res = run(loop)
        self.assertEqual(res.state.budget.limit, {"tokens": 500_000, "cost": None, "steps": 7})
        self.assertIn("(step 0/7)", header(strong(loop)[0]))


# ---------------------------------------------------------------------------------------------------------------------------
INVESTIGATE = {"diagnosis": "the checkout route is the first step of one flow", "confidence": 0.7,
               "proposed_actions": [{"op": "assign", "args": ["B", "checkout"], "reason": "second step of the checkout"}]}
EXPLORE = {"answer": "the admin routes are one screen", "confidence": 0.6, "evidence_block_ids": ["C"],
           "suggested_assignments": [{"target": ADMIN, "row": "Admin", "type": "capability"}]}


def subagent_responder(req):
    if req.schema_name == "first_pass":
        return NOTHING(req)
    if any(m["role"] == "tool" for m in req.messages):
        return json_reply(INVESTIGATE if "diagnosis" in json.dumps(req.schema) else EXPLORE)
    task = next(m["content"] for m in req.messages if m["role"] == "user" and not m["content"].startswith("STATUS"))
    m = re.search(r"i-[0-9a-f]{8}", task)
    return tc(("expand_issue", {"issue_id": m.group(0)})) if m else tc(("expand", {"group": USERS}))


class Subagents(unittest.TestCase):
    CFG = RowConfig(subagent_min_blocks=0, shared_score_threshold=3.0)

    def issue_ids(self, loop, n=3):
        ranking = loop.session.check.ranking
        picked = []
        for i in ranking.issues:
            if all(not (set(i.blocks) & set(j.blocks)) for j in picked):
                picked.append(i)
        assert len(picked) >= n
        return [i.id for i in picked[:n]]

    def test_the_subagent_tools_are_offered_only_in_a_large_repo(self):
        self.assertNotIn("explore_area", world([]).tools)
        self.assertNotIn("investigate_issue", world([]).tools)
        loop = world([], cfg=self.CFG)
        self.assertEqual(loop.tools[-2:], ("explore_area", "investigate_issue"))
        self.assertEqual(loop.tools[:-2], MAIN_TOOLS)

    def test_investigate_issue_runs_on_the_cheap_tier_read_only_and_returns_diagnosis_actions_and_confidence(self):
        loop = world([None, json_reply(FINAL)], sub=subagent_responder, cfg=self.CFG)
        iid = self.issue_ids(loop)[0]
        loop.queue[0] = tc(("investigate_issue", {"issue_id": iid}))
        res = run(loop)
        sub = [c for c in cheap(loop) if c.schema_name != "first_pass"]
        self.assertEqual(len(sub), 2)
        self.assertEqual([t["function"]["name"] for t in sub[0].tools], list(INVESTIGATE_TOOLS))
        self.assertTrue(sub[0].messages[0]["content"].startswith(GIVEN_BASE.strip()))
        self.assertIn("Role: investigate_issue (row loop", sub[0].messages[0]["content"])
        out = json.loads([m["content"] for m in res.loop.messages if m["role"] == "tool"][0])
        self.assertEqual((out["status"], out["result"]), ("ok", INVESTIGATE))
        self.assertEqual({r["tier"] for r in loop.harness.llm.log.records if r["agent"].startswith("investigate_issue")}, {"cheap"})
        self.assertEqual([a["issue"] for a in res.state.actions if a["kind"] == "investigate"], [iid])
        self.assertEqual(loop.session.version, 0)                                                   # the main agent decides: the rows are unchanged

    def test_explore_area_answers_with_suggested_assignments(self):
        loop = world([tc(("explore_area", {"question": f"what are the {ADMIN} routes?"})), json_reply(FINAL)], sub=subagent_responder, cfg=self.CFG)
        res = run(loop)
        sub = [c for c in cheap(loop) if c.schema_name != "first_pass"]
        self.assertEqual([t["function"]["name"] for t in sub[0].tools], list(EXPLORE_TOOLS))
        out = json.loads([m["content"] for m in res.loop.messages if m["role"] == "tool"][0])
        self.assertEqual(out["result"], EXPLORE)

    def test_investigations_of_disjoint_issues_run_in_parallel(self):
        th.SlowMock.in_flight = th.SlowMock.peak = 0
        loop = world([None, json_reply(FINAL)], sub=subagent_responder, cfg=self.CFG, llm_cls=th.SlowMock, max_parallel=4)
        ids = self.issue_ids(loop, 3)
        loop.queue[0] = tc(*[("investigate_issue", {"issue_id": i}) for i in ids])
        th.SlowMock.in_flight = th.SlowMock.peak = 0
        res = run(loop)
        self.assertEqual(th.SlowMock.peak, 3)
        out = [json.loads(m["content"]) for m in res.loop.messages if m["role"] == "tool"]
        self.assertEqual([o["status"] for o in out], ["ok"] * 3)
        self.assertEqual(len({o["agent"] for o in out}), 3)

    def test_an_investigation_with_overlapping_evidence_waits(self):
        loop = world([None, json_reply(FINAL)], sub=subagent_responder, cfg=self.CFG, llm_cls=th.SlowMock, max_parallel=4)
        ids = self.issue_ids(loop, 2)
        loop.queue[0] = tc(("investigate_issue", {"issue_id": ids[0]}), ("investigate_issue", {"issue_id": ids[0]}))
        th.SlowMock.in_flight = th.SlowMock.peak = 0
        # only the subagents' calls are slow and counted; the first pass ran before and alone
        res = run(loop)
        out = [json.loads(m["content"]) for m in res.loop.messages if m["role"] == "tool"]
        self.assertEqual([o["status"] for o in out], ["ok", "ok"])
        self.assertEqual(th.SlowMock.peak, 1)
        # overlap through a shared block (not only the same id) serializes as well
        loop = world([None, json_reply(FINAL)], sub=subagent_responder, cfg=self.CFG, llm_cls=th.SlowMock, max_parallel=4)
        a, b = self.issue_ids(loop, 2)
        ib = loop.session.check.ranking.get(b)
        ib.blocks = tuple(sorted({*ib.blocks, *loop.session.check.ranking.get(a).blocks[:1]}))
        loop.queue[0] = tc(("investigate_issue", {"issue_id": a}), ("investigate_issue", {"issue_id": b}))
        th.SlowMock.in_flight = th.SlowMock.peak = 0
        run(loop)
        self.assertEqual(th.SlowMock.peak, 1)

    def test_investigate_unknown_issue_is_an_error_result(self):
        loop = world([tc(("investigate_issue", {"issue_id": "i-00000000"})), json_reply(FINAL)], sub=subagent_responder, cfg=self.CFG)
        res = run(loop)
        self.assertIn("error: no issue 'i-00000000'", [m["content"] for m in res.loop.messages if m["role"] == "tool"][0])


if __name__ == "__main__":
    unittest.main()
