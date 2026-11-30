"""Phase 17: Phase B (fix issues) of the column loop, with the mock client. No network, no real model.

Three layers: ``apply_patch`` (components/patch.py) on its own; ``ModelSession`` (edit / accept / revert / reopen) on a small fake
repository whose numbers are easy to reason about; and the loop (``Fix``) on the Phase 12 test repo with scripted answers.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import re
import sys
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_harness as th  # noqa: E402
import test_survey as ts  # noqa: E402
from column import FIX_TOOLS, INVESTIGATE_TOOLS, Fix, FixConfig, ModelSession, Survey, column_base, fix_header  # noqa: E402
from components import ComponentModel, ModelError, ModelStore, apply_patch  # noqa: E402
from harness import LoopState, MockLLM, json_reply  # noqa: E402

tc, hyps, TOPS = ts.tc, ts.hyps, ts.TOPS


# ---- apply_patch -------------------------------------------------------------------------------------------------------------------
def base_model() -> ComponentModel:
    return ComponentModel.from_dict({
        "components": [{"id": "A", "name": "Alpha", "description": "first"}, {"id": "B", "name": "Beta"}, {"id": "U", "name": "Util", "kind": "shared"}],
        "expected_mappings": [{"from": "A", "to": "U"}, {"from": "B", "to": "U"}],
        "rules": [{"component": "A", "type": "dir", "pattern": "a"}, {"component": "B", "type": "dir", "pattern": "b"},
                  {"component": "U", "type": "dir", "pattern": "u"}]})


class Patch(unittest.TestCase):
    def test_rules_are_added_edited_and_removed_and_ids_stay_stable(self):
        m, notes = apply_patch(base_model(), {"remove_rules": ["r1"], "edit_rules": [{"id": "r2", "pattern": "bb"}],
                                              "add_rules": [{"component": "A", "type": "file", "pattern": "x/*.py"}]})
        self.assertEqual([(r.id, r.component, r.type, r.pattern) for r in m.rules],
                         [("r2", "B", "dir", "bb"), ("r3", "U", "dir", "u"), ("r4", "A", "file", "x/*.py")])
        m2, _ = apply_patch(m, {"add_rules": [{"component": "B", "type": "sym", "pattern": "Foo"}]})
        self.assertEqual(m2.rules[-1].id, "r5")                       # highest number + 1, never a reused id
        m3, _ = apply_patch(m2, {"remove_rules": ["r5"], "add_rules": [{"component": "B", "type": "sym", "pattern": "Bar"}]})
        self.assertEqual(m3.rules[-1].id, "r6")
        self.assertEqual(notes, [])

    def test_components_are_added_edited_and_removed(self):
        m, _ = apply_patch(base_model(), {"add_components": [{"id": "C", "name": "Gamma", "description": "third"}],
                                          "edit_components": [{"id": "A", "name": "Alpha 2", "kind": "shared"}, {"id": "B", "description": "second"}]})
        c = {x.id: x for x in m.components}
        self.assertEqual((c["C"].name, c["C"].description, c["C"].kind), ("Gamma", "third", "normal"))
        self.assertEqual((c["A"].name, c["A"].description, c["A"].kind), ("Alpha 2", "first", "shared"))      # unmentioned fields stay
        self.assertEqual((c["B"].name, c["B"].description), ("Beta", "second"))

    def test_removing_a_component_takes_its_rules_and_mappings_with_it(self):
        m, notes = apply_patch(base_model(), {"remove_components": ["B"]})
        self.assertEqual([c.id for c in m.components], ["A", "U"])
        self.assertEqual([r.id for r in m.rules], ["r1", "r3"])
        self.assertEqual(m.mappings, (("A", "U"),))
        self.assertEqual(notes, ["removed component B with its rules r2 and mappings B->U"])

    def test_mappings_are_added_and_removed(self):
        m, _ = apply_patch(base_model(), {"add_mappings": [{"from": "A", "to": "B"}], "remove_mappings": [{"from": "B", "to": "U"}]})
        self.assertEqual(set(m.mappings), {("A", "U"), ("A", "B")})
        m2, _ = apply_patch(base_model(), {"add_mappings": ["B -> A", ["A", "B"]]})
        self.assertEqual(set(m2.mappings), {("A", "U"), ("B", "U"), ("B", "A"), ("A", "B")})

    def test_a_component_and_its_rule_can_be_added_in_one_patch(self):
        m, _ = apply_patch(base_model(), {"add_components": [{"id": "C", "name": "C"}], "add_rules": [{"component": "C", "type": "dir", "pattern": "c"}],
                                          "add_mappings": [{"from": "C", "to": "U"}]})
        self.assertEqual((m.rules[-1].component, m.rules[-1].id), ("C", "r4"))
        self.assertTrue(m.allows("C", "U"))

    def test_the_input_model_is_not_changed_and_version_and_step_carry_over(self):
        old = base_model()
        new, _ = apply_patch(old, {"remove_rules": ["r1"]})
        self.assertEqual(len(old.rules), 3)
        self.assertEqual(len(new.rules), 2)
        self.assertEqual((new.version, new.step), (old.version, old.step))

    def test_every_problem_is_reported_at_once_and_nothing_is_applied(self):
        with self.assertRaises(ModelError) as cm:
            apply_patch(base_model(), {"remove_rules": ["r9"], "edit_rules": [{"id": "r8", "pattern": "x"}], "add_components": [{"id": "A", "name": "dup"}],
                                       "edit_components": [{"id": "Z"}], "remove_components": ["Y"], "add_mappings": [{"from": "A", "to": "U"}],
                                       "remove_mappings": [{"from": "U", "to": "A"}], "bogus": 1})
        text = "\n".join(cm.exception.problems)
        for want in ("unknown patch keys: bogus", "no rule 'r9'", "no rule 'r8'", "component 'A' already exists", "no component 'Z'",
                     "no component 'Y'", "A -> U already exists", "no expected mapping"):
            self.assertIn(want, text)

    def test_the_result_is_validated_like_any_model(self):
        for patch, want in [({"add_rules": [{"component": "nope", "type": "dir", "pattern": "x"}]}, "unknown component 'nope'"),
                            ({"add_rules": [{"component": "A", "type": "dir", "pattern": "a/[b"}]}, "rule r4"),
                            ({"add_mappings": [{"from": "A", "to": "A"}]}, "always depend on itself"),
                            ({"edit_components": [{"id": "A", "kind": "weird"}]}, "kind 'weird'")]:
            with self.assertRaises(ModelError) as cm:
                apply_patch(base_model(), patch)
            self.assertIn(want, "\n".join(cm.exception.problems))

    def test_an_empty_or_malformed_patch_is_refused(self):
        for patch in ({}, {"add_rules": []}, {"add_rules": "x"}, {"add_rules": [{"component": "A"}]}, [1]):
            with self.assertRaises(ModelError):
                apply_patch(base_model(), patch)

    def test_removing_the_rule_of_a_removed_component_says_so(self):
        with self.assertRaises(ModelError) as cm:
            apply_patch(base_model(), {"remove_components": ["B"], "remove_rules": ["r2"]})
        self.assertIn("it went with a removed component", "\n".join(cm.exception.problems))


# ---- a small fake repository --------------------------------------------------------------------------------------------------------------
E = namedtuple("E", "source target_block status w")
FILES = {"a/m.py": 10, "b/m.py": 10, "c/x.py": 5, "c/y.py": 3, "u/m.py": 6}


def bid(path: str, i: int) -> str:
    return f"{path}::f{i}"


def fake_repo(extra_edges=()):
    records = {p: SimpleNamespace(blocks=[{"id": bid(p, i), "name_path": f"f{i}"} for i in range(1, n + 1)]) for p, n in FILES.items()}
    edges = []
    for p in ("a/m.py", "b/m.py"):
        edges += [E(bid(p, i), bid(p, j), "known", 1.0) for i, j in itertools.combinations(range(1, 11), 2)]
    edges += [E(bid("c/x.py", i), bid("c/x.py", j), "known", 1.0) for i, j in itertools.combinations(range(1, 6), 2)]
    edges += [E(bid("a/m.py", i), bid("b/m.py", i), "known", 1.0) for i in range(1, 6)]                          # a -> b
    edges += [E(bid(p, i), bid("u/m.py", 1), "known", 1.0) for p in ("a/m.py", "b/m.py") for i in range(1, 7)]       # everyone uses u
    edges += [E(bid("c/x.py", i), bid("u/m.py", 2), "known", 1.0) for i in range(1, 4)]
    edges += [E(bid("u/m.py", i), bid("u/m.py", i + 1), "known", 1.0) for i in range(1, 6)]
    edges += list(extra_edges)
    graph = SimpleNamespace(edges=edges, strength=lambda e: e.w)
    return SimpleNamespace(index=SimpleNamespace(records=records), graph=graph)


def comps(*ids, shared=("U",)):
    return [{"id": c, "name": c, "kind": "shared" if c in shared else "normal"} for c in ids]


# every folder mapped, every direction expected: the checker has (almost) nothing to say
GOOD = {"components": comps("A", "B", "C", "U"),
        "expected_mappings": [{"from": "A", "to": "B"}, {"from": "A", "to": "U"}, {"from": "B", "to": "U"}, {"from": "C", "to": "U"}],
        "rules": [{"component": c, "type": "dir", "pattern": c.lower()} for c in ("A", "B", "C", "U")]}
# folder c has no rule: one unmapped issue of 8 blocks (c/x.py + c/y.py), and a -> b is not expected
OPEN = {"components": comps("A", "B", "U"),
        "expected_mappings": [{"from": "A", "to": "U"}, {"from": "B", "to": "U"}],
        "rules": [{"component": c, "type": "dir", "pattern": c.lower()} for c in ("A", "B", "U")]}
# adds folder c as its own component: resolves the unmapped issue, the severity falls
MAP_C = {"add_components": [{"id": "C", "name": "C"}], "add_rules": [{"component": "C", "type": "dir", "pattern": "c"}],
         "add_mappings": [{"from": "C", "to": "U"}]}
MAP_CX = {"add_components": [{"id": "C", "name": "C"}], "add_rules": [{"component": "C", "type": "file", "pattern": "c/x.py"}],
          "add_mappings": [{"from": "C", "to": "U"}]}


def make_session(model, checker_cfg=None):
    s = ModelSession(fake_repo(), th.new_run(), checker_cfg)
    st = LoopState("t", "B")
    out = s.write(model, "base model", st)
    assert out.startswith("saved component model v1"), out
    return s, st


def ids_in(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"i-[0-9a-f]{8}", text)))


class Session(unittest.TestCase):
    def test_a_patch_is_applied_the_checker_rerun_and_the_severity_falls(self):
        s, st = make_session(OPEN)
        before = s.severity()
        unmapped = next(i for i in s.result.ranking.issues if i.types.get("unmapped"))
        self.assertEqual(len(unmapped.blocks), 8)
        out = s.edit(MAP_C, "folder c is its own component", st, max_increase_pct=10)
        self.assertTrue(out.startswith("patch applied: model v2"), out)
        after = s.severity()
        self.assertLess(after, before)
        self.assertNotIn(unmapped.id, [i.id for i in s.result.ranking.issues])
        self.assertIn(f"resolved: {unmapped.id}", out)
        self.assertIn(f"total severity {before:.1f} -> {after:.1f}", out)
        self.assertEqual(s.model.version, 2)
        self.assertEqual(ModelStore(s.run.dir / "components").versions(), [1, 2])
        self.assertEqual(s.applied.counts()["unmapped"], 0)
        self.assertEqual(st.severity_total(), after)                          # the loop state follows the checker
        self.assertEqual(sorted(st.issues), sorted(i.id for i in s.result.ranking.issues))
        self.assertIn("folder c is its own component", s.run.notes_path.read_text())

    def test_the_checker_really_reruns_on_the_new_rules(self):
        s, st = make_session(OPEN)
        self.assertIn("unmapped", {p.type for p in s.result.problems})
        s.edit(MAP_C, "c is its own component", st)
        self.assertNotIn("unmapped", {p.type for p in s.result.problems})
        self.assertEqual(s.applied.component_of(bid("c/x.py", 1)), "C")

    def test_every_action_is_logged_with_the_severity_before_and_after(self):
        s, st = make_session(OPEN)
        s0 = s.severity()
        s.edit(MAP_C, "c is its own component", st)
        s1 = s.severity()
        top = s.result.ranking.issues[0]
        s.accept(top.id, "intentional", st)
        s2 = s.severity()
        kinds = [a["kind"] for a in st.actions]
        self.assertEqual(kinds, ["write_model", "edit", "accept"])
        self.assertEqual([(a["severity_before"], a["severity_after"]) for a in st.actions], [(0.0, round(s0, 4)), (round(s0, 4), round(s1, 4)), (round(s1, 4), round(s2, 4))])
        self.assertEqual([a["model_version"] for a in st.actions], [1, 2, 2])
        self.assertTrue(st.actions[1]["kept"])
        self.assertEqual(st.actions[1]["reason"], "c is its own component")
        lines = [json.loads(x) for x in (s.run.dir / "actions.jsonl").read_text().splitlines()]
        self.assertEqual([x["kind"] for x in lines], kinds)
        self.assertIn("action 3: accept", s.run.notes_path.read_text())

    def test_a_patch_that_raises_the_severity_too_much_is_reverted(self):
        s, st = make_session(GOOD)
        before = s.severity()
        out = s.edit({"remove_rules": ["r1"]}, "drop A's folder rule", st, max_increase_pct=10)           # dir a no longer maps: 10 unmapped blocks
        after_if = [a for a in st.actions if a["kind"] == "edit"][0]["severity_after"]
        self.assertGreater(after_if, before * 1.1)
        self.assertTrue(out.startswith("patch NOT applied (reverted)"), out)
        self.assertIn("The model is unchanged (v1)", out)
        self.assertIn("New or worse issues:", out)
        self.assertEqual(s.model.version, 1)
        self.assertEqual(ModelStore(s.run.dir / "components").versions(), [1])
        self.assertEqual(len(s.model.rules), 4)
        self.assertEqual(s.severity(), before)                              # model, applied rules, ranking: all as before
        self.assertEqual(s.applied.counts()["unmapped"], 0)
        self.assertEqual(st.severity_total(), before)
        a = st.actions[-1]
        self.assertEqual((a["kind"], a["kept"], a["reverted"], a["model_version"]), ("edit", False, True, 1))
        self.assertEqual(a["severity_before"], round(before, 4))
        self.assertIn("NOT applied", s.run.notes_path.read_text())

    def test_the_limit_is_configurable_and_can_be_off(self):
        s, st = make_session(GOOD)
        self.assertTrue(s.edit({"remove_rules": ["r1"]}, "x", st, max_increase_pct=None).startswith("patch applied"))
        s, st = make_session(GOOD)
        self.assertTrue(s.edit({"remove_rules": ["r1"]}, "x", st, max_increase_pct=100000).startswith("patch applied"))
        s, st = make_session(GOOD)
        self.assertTrue(s.edit({"remove_rules": ["r1"]}, "x", st, max_increase_pct=0).startswith("patch NOT applied"))

    def test_a_bad_patch_is_kept_when_the_agent_accepts_the_new_issues_with_a_reason(self):
        s, st = make_session(GOOD)
        before = s.severity()
        first = s.edit({"remove_rules": ["r1"]}, "drop A's folder rule", st, max_increase_pct=10)
        new_ids = ids_in(first.split("New or worse issues:")[1])
        self.assertTrue(new_ids)
        out = s.edit({"remove_rules": ["r1"]}, "drop A's folder rule", st, max_increase_pct=10,
                     accept=[{"issue_id": i, "reason": "a is deliberately unmapped for now"} for i in new_ids])
        self.assertTrue(out.startswith("patch applied: model v2"), out)
        self.assertEqual(s.model.version, 2)
        self.assertLessEqual(s.severity(), before * 1.1 + 1e-9)
        hidden = {i.id for i in s.result.ranking.accepted}
        self.assertEqual(hidden, set(new_ids))
        self.assertEqual({a["id"]: a["note"] for a in map(lambda r: r, s.accepted.records.values())}, {i: "a is deliberately unmapped for now" for i in new_ids})
        self.assertEqual({i.id: i.status for i in st.issues.values() if i.status == "accepted"}.keys(), set(new_ids))
        self.assertEqual([a["kind"] for a in st.actions if a["kind"] == "edit"], ["edit", "edit"])
        self.assertEqual([a["kept"] for a in st.actions if a["kind"] == "edit"], [False, True])
        self.assertEqual(st.actions[-1]["accepted"], new_ids)

    def test_accepting_does_not_save_when_the_patch_is_still_reverted_and_unknown_ids_are_errors(self):
        s, st = make_session(GOOD)
        out = s.edit({"remove_rules": ["r1"]}, "x", st, max_increase_pct=10, accept=[{"issue_id": "i-00000000", "reason": "why"}])
        self.assertTrue(out.startswith("error: the patch was not applied: accept of i-00000000 would not be open after this patch"), out)
        self.assertEqual((s.model.version, s.accepted.records), (1, {}))
        first = s.edit({"remove_rules": ["r1"]}, "x", st, max_increase_pct=10)
        ids = ids_in(first.split("New or worse issues:")[1])
        self.assertGreaterEqual(len(ids), 2)
        one = ids[-1]                                                                      # the smallest of the new issues
        out = s.edit({"remove_rules": ["r1"]}, "x", st, max_increase_pct=0, accept=[{"issue_id": one, "reason": "only one"}])    # not enough
        self.assertTrue(out.startswith("patch NOT applied"))
        self.assertEqual((s.model.version, s.accepted.records), (1, {}))                  # the tentative accept was rolled back
        out = s.edit({"remove_rules": ["r1"]}, "x", st, accept=[{"issue_id": one, "reason": "  "}])
        self.assertIn("gives no reason", out)

    def test_accepting_an_issue_hides_it_and_it_returns_when_its_evidence_changes(self):
        s, st = make_session(OPEN)
        unm = next(i for i in s.result.ranking.issues if i.types.get("unmapped"))
        before = s.severity()
        out = s.accept(unm.id, "folder c is vendored on purpose", st)
        self.assertIn(f"accepted {unm.id}", out)
        self.assertNotIn(unm.id, [i.id for i in s.result.ranking.issues])                  # filtered
        self.assertAlmostEqual(s.severity(), before - unm.severity)
        self.assertEqual(st.issues[unm.id].status, "accepted")
        self.assertNotIn(unm.id, [i.id for i in st.open_issues()])
        self.assertEqual(s.accepted.records[unm.id]["note"], "folder c is vendored on purpose")
        # a change that does not touch its evidence keeps it hidden
        s.edit({"edit_components": [{"id": "A", "description": "alpha"}]}, "describe A", st)
        self.assertNotIn(unm.id, [i.id for i in s.result.ranking.issues])
        self.assertIn(unm.id, [i.id for i in s.result.ranking.accepted])
        # a change that shrinks the unmapped folder from 8 blocks to 3 changes the evidence: the issue is back, flagged
        s.edit(MAP_CX, "c/x.py is its own component", st, max_increase_pct=None)
        back = s.result.ranking.get(unm.id)
        self.assertIn(back, s.result.ranking.issues)
        self.assertTrue(back.reopened)
        self.assertEqual(len(back.blocks), 3)
        self.assertEqual(st.issues[unm.id].status, "open")
        self.assertIn("reopened", st.issues[unm.id].summary)

    def test_accepted_issues_survive_a_new_session_on_the_same_run(self):
        s, st = make_session(OPEN)
        unm = next(i for i in s.result.ranking.issues if i.types.get("unmapped"))
        s.accept(unm.id, "intentional", st)
        s2 = ModelSession(fake_repo(), s.run)
        st2 = LoopState("t2", "B")
        s2.load_latest(st2)
        self.assertEqual(s2.model.version, 1)
        self.assertNotIn(unm.id, [i.id for i in s2.result.ranking.issues])
        self.assertEqual(st2.issues[unm.id].status, "accepted")

    def test_accept_issue_errors(self):
        s, st = make_session(OPEN)
        top = s.result.ranking.issues[0]
        self.assertIn("no open issue 'i-nope'", s.accept("i-nope", "why", st))
        self.assertTrue(s.accept(top.id, "  ", st).startswith("error: a reason is required"))
        self.assertEqual(s.accepted.records, {})
        s.accept(top.id, "fine", st)
        self.assertEqual(s.accept(top.id, "again", st), f"error: {top.id} is already accepted.")
        self.assertEqual(len(st.actions), 2)                                              # write_model + the one accept

    def test_an_invalid_patch_changes_nothing(self):
        s, st = make_session(OPEN)
        sev, n = s.severity(), len(st.actions)
        for patch in ({"remove_rules": ["r99"]}, {"add_rules": [{"component": "ghost", "type": "dir", "pattern": "x"}]}, {}):
            out = s.edit(patch, "x", st)
            self.assertTrue(out.startswith("error: the patch was not applied."), out)
        self.assertEqual((s.model.version, s.severity(), len(st.actions)), (1, sev, n))
        self.assertTrue(s.edit({"remove_rules": ["r1"]}, "   ", st).startswith("error: a reason is required"))

    def test_edit_needs_a_model(self):
        s = ModelSession(fake_repo(), th.new_run())
        self.assertIn("no component model yet", s.edit({"remove_rules": ["r1"]}, "x", LoopState("t")))
        self.assertIn("no component model yet", s.accept("i-x", "y", LoopState("t")))

    def test_the_abstraction_state_follows_the_model(self):
        s, st = make_session(OPEN)
        self.assertEqual(st.abstraction, "shared 18% of blocks")                            # u: 6 of 34 blocks
        self.assertTrue(s.edit({"edit_components": [{"id": "A", "kind": "shared"}]}, "make A shared", st, max_increase_pct=None).startswith("patch applied"))
        self.assertEqual(st.abstraction, f"shared {100 * 16 / 34:.0f}% of blocks")                      # u and a: 16 of 34

    def test_block_map_names_component_conflict_or_unmapped(self):
        s, st = make_session(OPEN)
        m = s.block_map()
        self.assertEqual((m[bid("a/m.py", 1)], m[bid("u/m.py", 6)], m[bid("c/x.py", 1)]), ("A", "U", "unmapped"))
        s.edit({"add_components": [{"id": "C", "name": "C"}], "add_rules": [{"component": "C", "type": "dir", "pattern": "c"}, {"component": "A", "type": "dir", "pattern": "c"}]}, "tie", st, max_increase_pct=None)
        self.assertEqual(s.block_map()[bid("c/x.py", 1)], "conflict(A|C)")
        self.assertEqual(len(s.block_map()), sum(FILES.values()))


# ---- the loop ----------------------------------------------------------------------------------------------------------------------------
def fix_world(main, sub=None, fix_cfg=None, survey_cfg=None, model=ts.MODEL, llm_cls=MockLLM, budget=None, write_first=True, **kw):
    """A Survey (for the harness) whose Phase A model is already written, and a Fix on it. ``main``: replies/callables for the strong tier."""
    s = ts.survey(main, sub, survey_cfg, llm_cls, budget, **kw)
    if write_first and model is not None:
        out = s.session.write(model, "first model", s.new_state())
        assert out.startswith("saved component model v1"), out
    return s, Fix(s, fix_cfg or FixConfig())


def run_fix(f: Fix, prev=None):
    return asyncio.run(f.run(prev))


def hdr(call) -> str:
    return call.messages[1]["content"]


def accept_all_above(threshold=1.0, reason="intentional structure"):
    """A scripted 'agent': accept every open issue (up to 8 per step) whose severity in the header is above the threshold."""
    def reply(req):
        seen = {}
        for iid, sev in re.findall(r"(i-[0-9a-f]{8}) sev ([0-9.]+)", hdr(req)):
            seen.setdefault(iid, float(sev))
        ids = [i for i, v in seen.items() if v > threshold][:8]
        return tc(*[("accept_issue", {"issue_id": i, "reason": reason}) for i in ids]) if ids else json_reply(ts.FINAL)
    return reply


FULL = {"components": [{"id": "shop", "name": "Shop"}, {"id": "tools", "name": "Tooling", "kind": "shared"}],
        "expected_mappings": [{"from": "shop", "to": "tools"}],
        "rules": [{"component": "shop", "type": "dir", "pattern": p} for p in ("app", "api", "ts")]
        + [{"component": "tools", "type": "dir", "pattern": p} for p in ("py", "scripts", "tools")]}


class Prompt(unittest.TestCase):
    def test_phase_b_text_is_appended_to_the_role_file(self):
        role = ts.column_role()
        tail = role.split("Phase B — fix issues:\n")[1]
        self.assertTrue(tail.startswith("- The status header lists open issues by severity; full evidence is shown only\n  for the top few. Use expand_issue for others.\n"))
        self.assertIn("  (b) accept it with a reason (accept_issue) if it is real structure, not a\n      mistake (e.g. an intentional dependency).\n", tail.replace("a mistake", "a\n      mistake") if "a\n      mistake" not in tail else tail)
        self.assertTrue(tail.rstrip().endswith("Stop Phase B when no open issue has severity above the threshold in the header,\nor the budget is used up."))
        self.assertEqual(len(tail.splitlines()), 14)

    def test_phase_b_uses_the_same_system_prompt_as_phase_a(self):
        s, f = fix_world([json_reply(ts.FINAL)], fix_cfg=FixConfig(severity_threshold=-1))
        run_fix(f)
        sys_msg = ts.main_calls(s)[0].messages[0]["content"]
        self.assertEqual(sys_msg, column_base().strip() + "\n\n" + ts.column_role().strip() + "\n\n# Initial context\n" + s.harness.initial_context.strip() + "\n")
        self.assertIn("Phase B — fix issues:", sys_msg)


class Header(unittest.TestCase):
    def test_the_header_shows_issues_severity_threshold_and_abstraction_then_the_list(self):
        s, f = fix_world([json_reply(ts.FINAL)], fix_cfg=FixConfig(severity_threshold=1.0))
        res = run_fix(f)
        h = hdr(ts.main_calls(s)[0])
        first, rest = h.split("\n", 1)
        n = len(res.state.open_issues())
        self.assertRegex(first, r"^STATUS \(written by the harness, current as of this call\): budget 0% \(step 0/80\) \| Phase B \| "
                                rf"{n} open issues \| \d+ above threshold 1 \| top severity [\d.]+ \| abstraction: shared \d+% of blocks( \(above 25%[^|]*\))? \| model: v1$")
        self.assertIn("Open issues by severity (full evidence for the top 5; expand_issue(id) for the others):", rest)
        top = res.check.ranking.issues
        self.assertIn(top[0].line(), rest)
        self.assertIn("evidence blocks: ", rest)                                              # full evidence for the top ones
        self.assertEqual(rest.count("evidence blocks: "), sum(1 for i in top[:5] if i.blocks))        # an absence issue has no blocks
        if len(top) > 5:
            self.assertIn(f"6. {top[5].line()}", rest)                                      # the rest: one line each

    def test_the_header_is_capped_and_counts_the_rest(self):
        s, f = fix_world([json_reply(ts.FINAL)], fix_cfg=FixConfig(header_issues=3, header_top_k=1, severity_threshold=1.0))
        res = run_fix(f)
        h = hdr(ts.main_calls(s)[0])
        n = len(res.state.open_issues())
        self.assertGreater(n, 3)
        self.assertIn(f"... +{n - 3} more open issues (lower severity)", h)
        self.assertEqual(len(ids_in(h.split("\n", 1)[1])) >= 3, True)

    def test_the_header_warns_when_shared_is_large(self):
        shared_heavy = {**FULL, "components": [{"id": "shop", "name": "Shop"}, {"id": "tools", "name": "Tooling", "kind": "shared"}],
                        "rules": [{"component": "tools", "type": "dir", "pattern": p} for p in ("app", "api", "ts", "py", "scripts", "tools")]
                        + [{"component": "shop", "type": "dir", "pattern": "nothing"}]}
        s, f = fix_world([json_reply(ts.FINAL)], model=shared_heavy, fix_cfg=FixConfig(severity_threshold=-1))
        run_fix(f)
        self.assertRegex(hdr(ts.main_calls(s)[0]), r"abstraction: shared 100% of blocks \(above 25%: structure is being hidden\)")
        small = {**FULL, "rules": [{"component": "shop", "type": "dir", "pattern": p} for p in ("app", "api", "ts", "py", "scripts")]
                 + [{"component": "tools", "type": "dir", "pattern": "tools"}]}
        s, f = fix_world([json_reply(ts.FINAL)], model=small, fix_cfg=FixConfig(severity_threshold=-1))
        run_fix(f)
        self.assertRegex(hdr(ts.main_calls(s)[0]), r"abstraction: shared 7% of blocks \|")
        self.assertNotIn("structure is being hidden", hdr(ts.main_calls(s)[0]))

    def test_the_header_follows_edits_and_accepts(self):
        s, f = fix_world([tc(("edit_component_model", {"patch": {"add_rules": [{"component": "shop", "type": "dir", "pattern": "ts"}]}, "reason": "ts is the shop's client"})),
                          json_reply(ts.FINAL)])
        res = run_fix(f)
        h0, h1 = [hdr(c) for c in ts.main_calls(s)]
        m0, m1 = (int(re.search(r"\| (\d+) open issues", h).group(1)) for h in (h0, h1))
        self.assertLess(m1, m0)
        self.assertTrue(h0.split("\n")[0].endswith("model: v1"))
        self.assertTrue(h1.split("\n")[0].endswith("model: v2"))
        self.assertEqual(res.model.version, 2)

    def test_fix_header_without_issues_has_no_list(self):
        s, f = fix_world([json_reply(ts.FINAL)], model=None, write_first=False)
        st = LoopState("x", "B")
        text = fix_header(st, s.session, FixConfig())
        self.assertIn("Phase B | 0 open issues | 0 above threshold 1 | model: not written", text)
        self.assertNotIn("Open issues by severity", text)


class Tools(unittest.TestCase):
    def test_the_main_tools_are_phase_a_s_plus_the_three_new_ones(self):
        s, f = fix_world([json_reply(ts.FINAL)])
        run_fix(f)
        names = [t["function"]["name"] for t in ts.main_calls(s)[0].tools]
        self.assertEqual(names, list(FIX_TOOLS))
        for n in ("expand_issue", "accept_issue", "edit_component_model"):
            self.assertIn(n, names)
        self.assertNotIn("write_component_model", names)
        self.assertNotIn("investigate_issue", names)                                          # small repo
        self.assertTrue({"expand_folder", "file_outline", "get_block", "neighbors", "grep", "read_doc", "list_entry_points", "set_hypothesis",
                         "add_question", "note"} <= set(names))

    def test_investigate_issue_is_offered_only_in_a_large_repo(self):
        s, f = fix_world([json_reply(ts.FINAL)], fix_cfg=FixConfig(investigate_min_blocks=68))
        run_fix(f)
        self.assertEqual([t["function"]["name"] for t in ts.main_calls(s)[0].tools], [*FIX_TOOLS, "investigate_issue"])
        s, f = fix_world([json_reply(ts.FINAL)], fix_cfg=FixConfig(investigate_min_blocks=69))
        run_fix(f)
        self.assertNotIn("investigate_issue", [t["function"]["name"] for t in ts.main_calls(s)[0].tools])

    def test_expand_issue_lists_all_the_evidence_and_works_for_accepted_issues(self):
        s, f = fix_world([json_reply(ts.FINAL)])
        top = s.session.result.ranking.issues[0]
        s2, f2 = fix_world([tc(("expand_issue", {"issue_id": top.id}), ("accept_issue", {"issue_id": top.id, "reason": "ok"})),
                            tc(("expand_issue", {"issue_id": top.id}), ("expand_issue", {"issue_id": "i-nope"})), json_reply(ts.FINAL)])
        top = s2.session.result.ranking.issues[0]
        res = run_fix(f2)
        t = [m["content"] for m in res.loop.messages if m["role"] == "tool"]
        self.assertIn(top.line(), t[0])
        self.assertIn(", ".join(top.blocks), t[0])
        self.assertIn("(accepted: hidden from the list)", t[2])
        self.assertTrue(t[3].startswith("no issue 'i-nope'"))

    def test_edit_and_accept_through_the_tool_interface_with_argument_checks(self):
        s, f = fix_world([tc(("edit_component_model", {"patch": {"add_rules": [{"component": "shop", "type": "dir"}]}, "reason": "x"}),
                             ("edit_component_model", {"patch": {"nonsense": []}, "reason": "x"}),
                             ("edit_component_model", {"patch": {}, "reason": "x"}),
                             ("accept_issue", {"issue_id": "i-x"}),
                             ("edit_component_model", {"patch": {"add_rules": [{"component": "ghost", "type": "dir", "pattern": "z"}]}, "reason": "x"})),
                          json_reply(ts.FINAL)])
        res = run_fix(f)
        t = [m["content"] for m in res.loop.messages if m["role"] == "tool"]
        self.assertIn("bad arguments for edit_component_model", t[0])
        self.assertIn("bad arguments", t[1])                                                  # additionalProperties: false
        self.assertTrue(t[2].startswith("error: the patch was not applied."))
        self.assertIn("missing required 'reason'", t[3])
        self.assertIn("unknown component 'ghost'", t[4])
        self.assertEqual(res.model.version, 1)


class Stop(unittest.TestCase):
    def test_phase_b_ends_when_no_open_issue_is_above_the_threshold(self):
        s, f = fix_world([accept_all_above(1.0)])
        res = run_fix(f)
        self.assertEqual((res.status, res.complete), ("complete", True))
        self.assertEqual([i for i in res.remaining if i.severity > 1.0], [])
        self.assertTrue(res.accepted)
        self.assertTrue(all(a["reason"] == "intentional structure" for a in res.accepted))
        self.assertGreater(len(ts.main_calls(s)), 0)
        self.assertEqual(res.state.severity_total(), s.session.severity())

    def test_no_call_is_made_when_nothing_is_above_the_threshold(self):
        s, f = fix_world([], fix_cfg=FixConfig(severity_threshold=1e9))
        res = run_fix(f)
        self.assertEqual((res.status, res.complete, res.state.step), ("complete", True, 0))
        self.assertEqual(len(ts.main_calls(s)), 0)

    def test_the_threshold_is_strictly_above(self):
        s, f = fix_world([], fix_cfg=FixConfig(severity_threshold=1e9))
        st = f.new_state()
        top = st.open_issues()[0].severity
        self.assertTrue(not st.open_issues(above=top))
        self.assertEqual(len(st.open_issues(above=top - 1e-6)) >= 1, True)

    def test_phase_b_ends_on_budget(self):
        s, f = fix_world([tc(("note", {"text": "a"})), tc(("note", {"text": "b"})), tc(("note", {"text": "c"}))], fix_cfg=FixConfig(budget={"steps": 2}))
        res = run_fix(f)
        self.assertEqual((res.status, res.complete, len(ts.main_calls(s))), ("budget:steps", False, 2))
        self.assertTrue((res.out_dir / "summary.json").exists())                             # the outputs are written either way

    def test_the_model_can_stop_early_with_its_final_json(self):
        s, f = fix_world([json_reply(ts.FINAL)])
        res = run_fix(f)
        self.assertEqual((res.status, res.complete, res.final), ("final", False, ts.FINAL))


class BadPatchInTheLoop(unittest.TestCase):
    def test_a_bad_patch_is_reverted_and_one_within_the_limit_is_kept(self):
        bad = {"remove_rules": ["r4"]}                                                    # py/ unmapped: 41.1 -> 68.0
        good = {"add_components": [{"id": "api", "name": "API"}], "edit_rules": [{"id": "r2", "component": "api"}],
                "add_mappings": [{"from": "api", "to": "shop"}]}
        s, f = fix_world([tc(("edit_component_model", {"patch": bad, "reason": "drop the py rule"})),
                          tc(("edit_component_model", {"patch": good, "reason": "api is its own component"})), json_reply(ts.FINAL)],
                         model=FULL, fix_cfg=FixConfig(max_increase_pct=10))
        res = run_fix(f)
        t = [m["content"] for m in res.loop.messages if m["role"] == "tool"]
        self.assertTrue(t[0].startswith("patch NOT applied (reverted)"), t[0])
        self.assertTrue(t[1].startswith("patch applied: model v2"), t[1])
        self.assertEqual(res.model.version, 2)
        self.assertEqual([(a["kind"], a["kept"]) for a in res.actions if a["kind"] == "edit"], [("edit", False), ("edit", True)])
        self.assertEqual(len(res.model.rules), 6)                                           # the reverted removal left the rules alone
        self.assertEqual(len(res.model.components), 3)
        before, after_bad = res.actions[0]["severity_before"], res.actions[0]["severity_after"]
        self.assertGreater(after_bad, before * 1.1)
        self.assertEqual(res.actions[1]["severity_before"], before)                           # the reverted patch left the severity as it was
        self.assertLessEqual(res.actions[1]["severity_after"], before * 1.1)                  # a small rise is within the limit and kept


class Flow(unittest.TestCase):
    def test_a_patch_resolves_issues_and_the_header_shows_less_severity(self):
        patch = {"add_components": [{"id": "api", "name": "API"}], "edit_rules": [{"id": "r2", "component": "api"}],
                 "add_mappings": [{"from": "api", "to": "shop"}]}                                      # app and api were two parts glued into "shop"
        s, f = fix_world([tc(("edit_component_model", {"patch": patch, "reason": "api is its own component"})), json_reply(ts.FINAL)])
        before = s.session.severity()
        res = run_fix(f)
        tot = [float(x) for x in (re.search(r"total severity ([\d.]+) -> ([\d.]+)", [m["content"] for m in res.loop.messages if m["role"] == "tool"][0]).groups())]
        self.assertEqual(tot[0], round(before, 1))
        self.assertLess(tot[1], tot[0])
        self.assertLess(s.session.severity(), before)
        edit = [a for a in res.actions if a["kind"] == "edit"][0]
        self.assertEqual((edit["severity_before"], edit["severity_after"]), (round(before, 4), round(s.session.severity(), 4)))
        self.assertTrue(edit["kept"])
        self.assertIsInstance(edit["worse"], list)
        sev = lambda c: float(re.search(r"top severity ([\d.]+)", hdr(c)).group(1))               # noqa: E731
        calls = ts.main_calls(s)
        self.assertLess(sev(calls[1]), sev(calls[0]))                                              # the 29-point split issue shrank

    def test_outputs_model_block_map_accepted_issues_remaining_issues_and_notes(self):
        s, f = fix_world([tc(("edit_component_model", {"patch": {"add_rules": [{"component": "shop", "type": "dir", "pattern": "ts"}]}, "reason": "ts is the client"})),
                          accept_all_above(1.0, "this is how the shop is built")])
        res = run_fix(f)
        d = res.out_dir
        self.assertEqual(d, s.run_record.dir / "final")
        model = json.loads((d / "model.json").read_text())
        self.assertEqual(model["version"], res.model.version)
        self.assertEqual(ComponentModel.from_dict(model).to_dict(), res.model.to_dict())
        bm = json.loads((d / "block_map.json").read_text())
        self.assertEqual(len(bm), 69)
        self.assertEqual(bm["app/pricing.py::total_price"], "shop")
        self.assertIn(set(bm.values()) - {"shop", "tools"}, [set(), {"unmapped"}])
        acc = json.loads((d / "accepted_issues.json").read_text())
        self.assertEqual({a["reason"] for a in acc}, {"this is how the shop is built"})
        self.assertEqual({a["id"] for a in acc}, {a["id"] for a in res.accepted})
        rem = json.loads((d / "remaining_issues.json").read_text())
        self.assertEqual(rem["threshold"], 1.0)
        self.assertEqual({i["id"] for i in rem["issues"]}, {i.id for i in res.remaining})
        self.assertTrue(all(i["severity"] <= 1.0 for i in rem["issues"]))
        actions = json.loads((d / "actions.json").read_text())
        self.assertEqual([a["kind"] for a in actions], [a["kind"] for a in res.actions])
        self.assertEqual({"edit", "accept"}, {a["kind"] for a in actions})
        summ = json.loads((d / "summary.json").read_text())
        self.assertEqual((summ["status"], summ["complete"]), ("complete", True))
        notes = s.run_record.notes_path.read_text()
        self.assertIn("ts is the client", notes)
        self.assertIn("this is how the shop is built", notes)
        self.assertIn("accept", notes)

    def test_phase_a_then_phase_b_on_one_harness(self):
        s = ts.survey([*ts.all_hyps(), tc(("add_question", {"text": "what is dist?", "est_blocks": 2})), ts.write(),
                       tc(("note", {"text": "phase b begins"})), accept_all_above(1.0)])
        a = asyncio.run(s.run())
        self.assertEqual((a.status, a.complete), ("complete", True))
        f = Fix(s, FixConfig())
        # the queue now holds Phase B's replies: the strong-tier script is shared
        b = asyncio.run(f.run(prev=a.state))
        self.assertEqual((b.status, b.complete), ("complete", True))
        self.assertEqual(set(b.state.hypotheses), set(TOPS))                                  # carried over from Phase A
        self.assertEqual(list(b.state.questions), ["Q1"])
        self.assertEqual(b.state.phase, "B")
        self.assertEqual(b.state.actions[0]["kind"], "write_model")                          # Phase A's action is in the list too
        self.assertEqual(b.model.version, 1)
        self.assertEqual(s.harness.budget.used["tokens"], sum(r["tokens_in"] + r["tokens_out"] for r in s.harness.llm.log.records))

    def test_phase_b_can_start_from_a_model_saved_by_an_earlier_run(self):
        s, f = fix_world([json_reply(ts.FINAL)], fix_cfg=FixConfig(severity_threshold=-1))
        run_fix(f)
        llm = MockLLM([tc(("edit_component_model", {"patch": {"add_rules": [{"component": "shop", "type": "dir", "pattern": "ts"}]}, "reason": "ts"})),
                       json_reply(ts.FINAL)], cfg=th.CFG)
        s2 = Survey(llm, th.setup_repo()["ctx"], s.run_record)                               # the same run directory
        f2 = Fix(s2, FixConfig(severity_threshold=-1))
        res = asyncio.run(f2.run())
        self.assertEqual(res.model.version, 2)
        self.assertEqual(ModelStore(s.run_record.dir / "components").versions(), [1, 2])
        self.assertIn("model: v1", hdr(llm.calls[0]))


# ---- subagents ----------------------------------------------------------------------------------------------------------------------------
PROPOSED = {"add_rules": [{"component": "shop", "type": "dir", "pattern": "ts"}]}
DIAG = {"diagnosis": "ts/ is the shop's client code; no rule covers it", "proposed_patch": PROPOSED, "confidence": 0.7}


def investigate_responder(req):
    """The cheap tier: expand the issue named in the task, then answer."""
    if any(m["role"] == "tool" for m in req.messages):
        return json_reply(DIAG)
    task = next(m["content"] for m in req.messages if m["role"] == "user" and m["content"].startswith("Investigate issue"))
    return tc(("expand_issue", {"issue_id": ids_in(task)[0]}))


class Investigate(unittest.TestCase):
    CFG = FixConfig(investigate_min_blocks=10)

    def disjoint(self, s, n=2):
        issues = list(s.session.result.ranking.issues)
        picked = []
        for i in issues:
            if all(not (set(i.blocks) & set(j.blocks)) for j in picked):
                picked.append(i)
        self.assertGreaterEqual(len(picked), n)
        return picked[:n]

    def test_the_subagent_is_cheap_read_only_and_returns_diagnosis_patch_and_confidence(self):
        s, f = fix_world([None, json_reply(ts.FINAL)], sub=investigate_responder, fix_cfg=self.CFG)
        iid = self.disjoint(s)[0].id
        s.queue[0] = tc(("investigate_issue", {"issue_id": iid}))
        res = run_fix(f)
        sub = [c for c in s.harness.llm.calls if c.tier == "cheap"]
        self.assertEqual(len(sub), 2)
        self.assertEqual([t["function"]["name"] for t in sub[0].tools], list(INVESTIGATE_TOOLS))
        self.assertEqual(list(INVESTIGATE_TOOLS), ["expand_folder", "file_outline", "get_block", "neighbors", "grep", "read_doc", "expand_issue"])
        for banned in ("accept_issue", "edit_component_model", "write_component_model", "set_hypothesis", "add_question", "investigate_issue", "explore_area"):
            self.assertNotIn(banned, INVESTIGATE_TOOLS)
        self.assertTrue(sub[0].messages[0]["content"].startswith(column_base().strip()))
        self.assertIn("Role: investigate_issue (Phase B", sub[0].messages[0]["content"])
        expanded = next(m["content"] for m in sub[1].messages if m["role"] == "tool")
        self.assertIn(iid, expanded)
        self.assertIn("evidence blocks: ", expanded)                                        # expand_issue works inside the subagent
        out = json.loads([m["content"] for m in res.loop.messages if m["role"] == "tool"][0])
        self.assertEqual(out["status"], "ok")
        self.assertEqual(set(out["result"]), {"diagnosis", "proposed_patch", "confidence"})
        self.assertEqual(out["result"], DIAG)
        self.assertEqual({r["tier"] for r in s.harness.llm.log.records if r["agent"] != "main"}, {"cheap"})
        self.assertEqual([a for a in res.actions if a["kind"] == "investigate"][0]["issue"], iid)

    def test_the_main_agent_applies_or_rejects_the_proposed_patch(self):
        s, f = fix_world([None, None, json_reply(ts.FINAL)], sub=investigate_responder, fix_cfg=self.CFG)
        iid = next(i.id for i in s.session.result.ranking.issues if i.types.get("unmapped") and any(b.startswith("ts/") for b in i.blocks))
        before = s.session.severity()
        s.queue[0] = tc(("investigate_issue", {"issue_id": iid}))
        s.queue[1] = tc(("edit_component_model", {"patch": PROPOSED, "reason": "the explorer found ts is the shop's client"}))
        res = run_fix(f)
        self.assertEqual(res.model.version, 2)                                               # only the main agent's edit changed the model
        self.assertLess(s.session.severity(), before)
        self.assertEqual([a["kind"] for a in res.actions], ["investigate", "edit"])
        self.assertEqual(res.actions[0]["severity_before"], res.actions[0]["severity_after"])

    def test_several_investigations_of_disjoint_issues_run_in_parallel(self):
        ts.SlowMock.in_flight = ts.SlowMock.peak = 0
        s, f = fix_world([None, json_reply(ts.FINAL)], sub=investigate_responder, fix_cfg=self.CFG, llm_cls=ts.SlowMock, max_parallel=4)
        picked = self.disjoint(s, 3)
        s.queue[0] = tc(*[("investigate_issue", {"issue_id": i.id}) for i in picked])
        res = run_fix(f)
        self.assertEqual(ts.SlowMock.peak, 3)                                                # all three subagents in flight at once
        out = [json.loads(m["content"]) for m in res.loop.messages if m["role"] == "tool"]
        self.assertEqual([o["status"] for o in out], ["ok"] * 3)
        self.assertEqual(len({o["agent"] for o in out}), 3)
        self.assertEqual(len([a for a in res.actions if a["kind"] == "investigate"]), 3)

    def test_an_investigation_that_overlaps_one_in_flight_waits_for_it(self):
        ts.SlowMock.in_flight = ts.SlowMock.peak = 0
        s, f = fix_world([None, json_reply(ts.FINAL)], sub=investigate_responder, fix_cfg=self.CFG, llm_cls=ts.SlowMock, max_parallel=4)
        a, b = self.disjoint(s, 2)
        s.queue[0] = tc(("investigate_issue", {"issue_id": a.id}), ("investigate_issue", {"issue_id": a.id}))       # same evidence twice
        res = run_fix(f)
        self.assertEqual(ts.SlowMock.peak, 1)                                                # one at a time
        out = [json.loads(m["content"]) for m in res.loop.messages if m["role"] == "tool"]
        self.assertEqual([o["status"] for o in out], ["ok", "ok"])
        # evidence overlap (not only the same id) serializes too
        ts.SlowMock.in_flight = ts.SlowMock.peak = 0
        s, f = fix_world([None, json_reply(ts.FINAL)], sub=investigate_responder, fix_cfg=self.CFG, llm_cls=ts.SlowMock, max_parallel=4)
        a, b = self.disjoint(s, 2)
        b_issue = s.session.result.ranking.get(b.id)
        b_issue.blocks = tuple(sorted({*b_issue.blocks, a.blocks[0]}))                       # b now shares one block with a
        s.queue[0] = tc(("investigate_issue", {"issue_id": a.id}), ("investigate_issue", {"issue_id": b.id}))
        run_fix(f)
        self.assertEqual(ts.SlowMock.peak, 1)

    def test_unknown_issue_ids_and_budgets(self):
        s, f = fix_world([tc(("investigate_issue", {"issue_id": "i-nope"}), ("investigate_issue", {"issue_id": "i-nope2", "max_steps": 3})), json_reply(ts.FINAL)],
                         sub=investigate_responder, fix_cfg=self.CFG)
        res = run_fix(f)
        t = [m["content"] for m in res.loop.messages if m["role"] == "tool"]
        self.assertTrue(t[0].startswith("error: no issue 'i-nope'. Open: i-"))
        s, f = fix_world([None, json_reply(ts.FINAL)], sub=investigate_responder,
                         fix_cfg=FixConfig(investigate_min_blocks=10, investigate_budget={"tokens": 9000, "steps": 5}))
        s.queue[0] = tc(("investigate_issue", {"issue_id": s.session.result.ranking.issues[0].id, "max_steps": 3}),
                        ("investigate_issue", {"issue_id": [i for i in s.session.result.ranking.issues if not (set(i.blocks) & set(s.session.result.ranking.issues[0].blocks))][0].id}))
        res = run_fix(f)
        out = [json.loads(m["content"]) for m in res.loop.messages if m["role"] == "tool"]
        self.assertEqual(out[0]["usage"]["limit"], {"tokens": 9000, "cost": None, "steps": 3})
        self.assertEqual(out[1]["usage"]["limit"], {"tokens": 9000, "cost": None, "steps": 5})
        logged = sum(r["tokens_in"] + r["tokens_out"] for r in s.harness.llm.log.records)
        self.assertEqual(res.state.budget.used["tokens"], logged)                              # charged to Phase B

    def test_a_subagent_result_is_checked_against_its_shape(self):
        calls = []

        def sub(req):
            calls.append(1)
            return json_reply({**DIAG, "confidence": 5} if len(calls) == 1 else DIAG)
        s, f = fix_world([None, json_reply(ts.FINAL)], sub=sub, fix_cfg=self.CFG)
        s.queue[0] = tc(("investigate_issue", {"issue_id": s.session.result.ranking.issues[0].id}))
        res = run_fix(f)
        out = json.loads([m["content"] for m in res.loop.messages if m["role"] == "tool"][0])
        self.assertEqual(out["result"], DIAG)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
