"""Phase 26: the correction loop over the doc model (docfix/), with the mock client. No network, no real model.

The doc is the phase 25 test doc, laid out so that it is clean (no check fires) and every test plants one problem:

    R1 Create order     columns  db, api        R1/db   save_order
                                                R1/api  stock_level, validate_stock, dispatch (sliced, shared with R2/api), big (annotated here), create_order
    R2 Refund order     columns  db, api        R2/db   save_order (reference)
                                                R2/api  refund_order, dispatch (slice), big (reference)

    create_order uses validate_stock, save_order, dispatch, big; validate_stock uses stock_level; refund_order uses save_order.

Strong-tier calls are the main agent or the critic (told apart by the system prompt); cheap-tier calls are the EARS writer.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_harness as th  # noqa: E402
import test_requirements as trq  # noqa: E402
import test_slices as tsl  # noqa: E402
from docfix import (CHECKS, DocFix, DocFixConfig, DocModel, DocSession, FixError, correction_prompt, critic_prompt, doc_header, edit_hld, load_model,  # noqa: E402
                    marginal_gain, model_from_result, move_block, reorder_columns, reslice, review_cells, run_check)
from docfix.critic import allowed, rank_cells  # noqa: E402
from docfix.session import prune  # noqa: E402
from harness import Budget, MockLLM, Reply, json_reply  # noqa: E402
from requirements import CellSpec  # noqa: E402
from requirements.model import Edge  # noqa: E402
from requirements.writer import TopOut  # noqa: E402
from slices import SlicesConfig  # noqa: E402

CO, VS, SL, SO, RO = trq.CO, trq.VS, trq.SL, trq.SO, trq.RO
DP, BG = "src/d.py::dispatch", "src/big.py::big"
FILES = {**trq.FILES, "src/d.py": tsl.DISPATCH, "src/big.py": "def big(ctx):\n" + tsl.stmts("a", 35, "    ")}
FINAL = {"summary": "done", "open_risks": []}
CFG = DocFixConfig(slices=SlicesConfig(max_reveals=6))             # six reveals fit: ``big`` is sliced (and not a fallback) unless a test lowers the limit
CFG4 = DocFixConfig(slices=SlicesConfig(max_reveals=4))            # ``big`` has six reveals: it falls back to annotation


def col(i: str, n: str, p: int) -> dict:
    return {"id": i, "name": n, "position": p}


HLD = {"rows": [{"id": "R1", "name": "Create order", "type": "capability", "position": 1, "overview": "A customer places an order.",
                 "columns": [col("db", "Orders DB", 1), col("api", "Orders API", 2)]},
                {"id": "R2", "name": "Refund order", "type": "capability", "position": 2, "overview": "Support refunds an order.",
                 "columns": [col("db", "Orders DB", 1), col("api", "Orders API", 2)]}],
       "columns": trq.HLD["columns"]}
SH = ["R1/api", "R2/api"]
RECS = {DP: {"block": DP, "file": "src/d.py", "start": 1, "end": 32, "home": "R1/api", "column": "api", "llm": {"calls": 0}, "skipped": None,
             "sections": [tsl.sec(1, 3, SH), tsl.sec(4, 15, ["R1/api"]), tsl.sec(16, 27, ["R2/api"]), tsl.sec(28, 32, SH)]},
        BG: {"block": BG, "file": "src/big.py", "start": 1, "end": 36, "home": "R1/api", "column": "api", "llm": {"calls": 0}, "skipped": None,
             "sections": [tsl.sec(1 + 6 * i, 6 + 6 * i, [SH[i % 2]]) for i in range(6)]}}
MEMBERS = {"R1/db": [(SO, True)], "R1/api": [(SL, True), (VS, True), (DP, True), (BG, True), (CO, True)], "R2/db": [(SO, False)],
           "R2/api": [(RO, True), (DP, False), (BG, False)]}


class Writer(trq.Writer):
    """The phase 25 mock writer (cheap tier) plus a critic (strong tier, system prompt 'You review one cell...'): ``findings(cell name, first requirement id)``."""

    def __init__(self, findings=None):
        super().__init__()
        self.findings, self.reviewed, self.reviewer_tiers, self.main = findings, [], [], None
        self.llm = MockLLM(responder=self.respond, cfg=th.CFG)

    def respond(self, req):
        system = req.messages[0]["content"]
        if system.startswith("You review one cell"):
            user = next(m for m in reversed(req.messages) if m["role"] == "user")["content"]
            cell = re.search(r"^Cell: (.+)$", user, re.M).group(1)
            self.reviewed.append(cell)
            self.reviewer_tiers.append(req.tier)
            first = re.search(r"^(R\d+\.C\d+\.\d+) \[", user, re.M)
            out = self.findings(cell, first.group(1) if first else None, user) if self.findings else []
            return Reply(content=json.dumps(out))
        if req.tier == "strong" and self.main is not None:
            return self.main(req)
        return self._respond(req)


def build(cfg: DocFixConfig = CFG, nat=None) -> tuple[DocModel, Writer]:
    inp = trq.world()
    blocks = {**inp.blocks, DP: trq.doc(DP, 1, 32, "dispatch"), BG: trq.doc(BG, 1, 36, "big")}
    cells = [CellSpec(c, c.split("/")[0], c.split("/")[1], "x", "y", tuple(MEMBERS[c])) for c in MEMBERS]
    edges = inp.edges + [Edge(CO, DP, "call", 2, False), Edge(CO, BG, "call", 3, False)]
    inp = dataclasses.replace(inp, hld=HLD, cells=cells, blocks=blocks, text=FILES.get, edges=edges)
    m0 = DocModel(inp, copy.deepcopy(HLD), copy.deepcopy(MEMBERS), {}, TopOut(), nat or {}, copy.deepcopy(RECS))
    writer = Writer()
    res, writer = trq.run(m0.derive(cfg).inp, writer)
    return model_from_result(inp, res, nat or {}, copy.deepcopy(RECS)), writer


def checks(model: DocModel, cfg: DocFixConfig = CFG) -> dict[str, list]:
    d = model.derive(cfg)
    return {n: run_check(n, model, d, cfg) for n in CHECKS}


def fired(model: DocModel, name: str, cfg: DocFixConfig = CFG) -> list:
    return checks(model, cfg)[name]


def run(coro):
    return asyncio.run(coro)


def session(model: DocModel | None = None, writer: Writer | None = None, cfg: DocFixConfig = CFG, critic: bool = False) -> tuple[DocSession, Writer]:
    if model is None:
        model, writer = build(cfg)
    writer = writer or Writer()
    s = DocSession(writer.llm, model, th.new_run(), dataclasses.replace(cfg, critic=critic))
    s.start()
    return s, writer


def swap_columns(model: DocModel, row: str = "R1") -> None:
    r = next(r for r in model.hld["rows"] if r["id"] == row)
    for c in r["columns"]:
        c["position"] = 3 - c["position"]


# ---- the prompts -------------------------------------------------------------------------------------------------------------------------
class Prompts(unittest.TestCase):
    def test_the_critic_prompt_is_the_one_in_the_spec(self):
        self.assertEqual(critic_prompt(), (
            "You review one cell of a design doc: its requirements and the code they cite.\n"
            "Find statements that do not match the code (wrong behavior, missing condition,\n"
            "wrong trigger, describes code not cited), and important behavior in the code no\n"
            "statement covers. Return JSON: [{requirement_id | null, problem, evidence:\n"
            "{id, lines}, severity: low|medium|high}]. Report only real mismatches.\n"))

    def test_the_correction_prompt_is_the_one_in_the_spec(self):
        self.assertEqual(correction_prompt(), (
            "You fix problems in a generated design doc. The status header lists open issues\n"
            "by severity. For each issue, choose the smallest fix that resolves it (move a\n"
            "block < change a slice < rewrite a cell < reorder columns < change the HLD), or\n"
            "accept it with a reason if the doc is correct as is. Prefer fixes that resolve\n"
            "several issues. Change the HLD only if the same kind of issue keeps recurring\n"
            "after smaller fixes. Every action states its reason in one line.\n"))


# ---- each check fires on a planted problem -----------------------------------------------------------------------------------------------
class Checks(unittest.TestCase):
    def test_the_clean_doc_has_no_problem(self):
        model, _ = build()
        self.assertEqual({k: [(p.type, p.summary) for p in v] for k, v in checks(model).items()}, {k: [] for k in CHECKS})

    def test_coverage_a_changed_block_that_is_nobodys_home(self):
        model, _ = build()
        model.members["R1/db"] = []
        ps = fired(model, "coverage")
        self.assertEqual([(p.type, p.blocks, p.impact * p.confidence) for p in ps], [("coverage_unowned", (SO,), 4.0)])

    def test_coverage_a_changed_block_that_is_home_of_two_cells(self):
        model, _ = build()
        model.members["R2/db"] = [(SO, True)]
        ps = fired(model, "coverage")
        self.assertEqual([(p.type, p.subjects, p.blocks) for p in ps], [("coverage_multi", ("R1/db", "R2/db"), (SO,))])

    def test_coverage_a_slice_that_is_not_owned_exactly_once(self):
        model, _ = build()
        d = model.derive(CFG)
        real = d.slices.blocks[DP]
        broken = SimpleNamespace(decision="sliced", start=1, end=32, views={}, reveals=[SimpleNamespace(start=1, end=15, cell="R1/api"),
                                                                                         SimpleNamespace(start=14, end=32, cell="R9/api")])
        fake = dataclasses.replace(d, slices=SimpleNamespace(blocks={DP: broken}, annotated=lambda: []))
        ps = run_check("coverage", model, fake, CFG)
        self.assertEqual([p.type for p in ps], ["coverage_slice"])
        self.assertIn("lines 14-15 are not owned exactly once", ps[0].summary)
        self.assertIn("R9/api", ps[0].summary)
        self.assertEqual(real.decision, "sliced")

    def test_not_in_hld_a_block_whose_cell_the_hld_lacks(self):
        model, _ = build(nat={SO: {"missing": ["R3/db"], "placed": True}, RO: {"missing": ["R3/api"], "placed": False}})
        model.members["R2/api"] = [(DP, False), (BG, False)]                     # refund_order is now placed nowhere
        ps = {p.blocks[0]: p for p in fired(model, "not_in_hld")}
        self.assertEqual((ps[SO].impact, ps[SO].confidence), (2.0, 0.5))          # placed elsewhere: lower confidence
        self.assertEqual((ps[RO].impact, ps[RO].confidence), (2.0, 1.0))          # placed nowhere
        self.assertEqual(ps[RO].subjects, ("R3/api",))

    def test_order_something_used_before_it_is_introduced(self):
        model, _ = build()
        model.members["R1/api"] = [(CO, True), (SL, True), (VS, True), (DP, True), (BG, True)]       # create_order first, before what it uses
        ps = fired(model, "order")
        self.assertEqual([(p.key, p.subjects) for p in ps], [("order:R1/api:inside", ("R1/api",))])
        self.assertIn(CO, ps[0].blocks)

    def test_order_across_cells_follows_the_doc_order(self):
        model, _ = build()
        swap_columns(model)                                                        # R1: api before db, create_order uses save_order, which is in R1/db
        ps = fired(model, "order")
        self.assertEqual([(p.key, p.subjects) for p in ps], [("order:R1/api>R1/db", ("R1/api", "R1/db"))])

    def test_row_coherence_a_block_with_no_edge_path_to_its_row(self):
        model, _ = build()
        model.static = dataclasses.replace(model.static, edges=[e for e in model.static.edges if (e.source, e.target) != (CO, DP)])
        ps = fired(model, "row_coherence")
        self.assertEqual([(p.blocks, p.subjects) for p in ps], [((DP,), ("R1",))])

    def test_slice_checks_a_block_that_fell_back_to_annotation(self):
        model, _ = build(CFG4)
        ps = fired(model, "slice", CFG4)
        self.assertEqual([(p.type, p.blocks) for p in ps], [("slice_fallback", (BG,))])
        self.assertIn("6 reveals, more than the limit of 4", ps[0].summary)

    def test_link_checks_a_phase_25_check_that_fails(self):
        model, _ = build()
        model.stmts["R1/db"] = dataclasses.replace(model.stmts["R1/db"], statements=[], source="model")
        ps = fired(model, "link")
        self.assertEqual([(p.type, p.subjects, p.detail["kind"]) for p in ps], [("link_check", ("R1/db",), "no_requirements")])

    def test_critic_findings_are_problems(self):
        model, _ = build()
        model.critic["R1/api"] = {"hash": "x", "model": "m", "findings": [
            {"requirement_id": None, "problem": "the trigger is wrong", "evidence": {"id": CO, "lines": "2-3"}, "severity": "high"},
            {"requirement_id": None, "problem": "a minor thing", "evidence": {"id": VS, "lines": "8-9"}, "severity": "low"}]}
        ps = fired(model, "critic")
        self.assertEqual(sorted((p.blocks, round(p.sev, 2)) for p in ps), [((CO,), 2.8), ((VS,), 0.7)])

    def test_problems_merge_into_issues_by_shared_evidence(self):
        model, _ = build()
        model.members["R1/db"] = []                                                # unowned save_order ...
        model.stmts["R1/db"] = dataclasses.replace(model.stmts["R1/db"], statements=[], source="model")   # ... and a cell with no requirement
        s, _ = session(model)
        types = [sorted(i.types) for i in s.ranking.issues]
        self.assertIn(["coverage_unowned"], types)
        self.assertTrue(all(i.severity > 0 for i in s.ranking.issues))


# ---- the critic ----------------------------------------------------------------------------------------------------------------------------
def finding(cell: str, rid, user: str) -> list[dict]:
    item = re.search(r"^### (?:slice|block) (\S+)  \S+  \S+:(\d+)-(\d+)", user, re.M)
    return [{"requirement_id": rid, "problem": f"{cell}: wrong trigger", "evidence": {"id": item.group(1), "lines": f"{item.group(2)}-{item.group(2)}"}, "severity": "high"}]


class Critic(unittest.TestCase):
    def test_it_reviews_with_the_strong_tier_and_findings_become_issues(self):
        model, w = build()
        w.findings = lambda cell, rid, user: finding(cell, rid, user) if cell.startswith("Create order × Orders DB") else []
        s = DocSession(w.llm, model, th.new_run(), CFG)
        s.start()
        st = run(s.review())
        self.assertEqual(sorted(st.reviewed), sorted(model.critic))
        self.assertEqual(len(w.reviewed), len(st.reviewed))
        self.assertEqual(set(w.reviewer_tiers), {"strong"})
        self.assertEqual([i for i in s.ranking.issues if "critic" in i.types][0].subjects, ("R1/db",))
        self.assertEqual(s.critic_counts()[0], len(st.reviewed))

    def test_cells_are_reviewed_in_rank_order(self):
        model, _ = build()
        d = model.derive(CFG)
        base = rank_cells(model, d, [])
        # R1/api has the most changed items, so it comes first; a cell with open issues moves up
        self.assertEqual(base[0], "R1/db")                                           # the changed share decides: all of its items are changed
        self.assertLess(base.index("R1/db"), base.index("R1/api"))                  # R1/api also shows an unchanged block
        issue = SimpleNamespace(subjects=("R2/api",), blocks=(RO,), severity=50.0)
        self.assertEqual(rank_cells(model, d, [issue])[0], "R2/api")
        self.assertNotIn("R2/db", base)                                              # nothing but a reference: nothing to review

    def test_the_critic_is_never_the_model_that_wrote_the_cell(self):
        model, w = build()
        model.stmts["R1/db"] = dataclasses.replace(model.stmts["R1/db"], tiers=["cheap", "strong"], source="strong")      # written by the strong tier
        s = DocSession(w.llm, model, th.new_run(), CFG)
        s.start()
        st = run(s.review())
        self.assertIn("R1/db", st.skipped)
        self.assertIn("wrote the cell", st.skipped["R1/db"])
        self.assertNotIn("Create order × Orders DB", w.reviewed)
        self.assertIsNone(allowed(w.llm, dataclasses.replace(CFG, allow_same_model=True), model.stmts["R1/db"]))
        self.assertIn("wrote the cell", allowed(w.llm, CFG, model.stmts["R1/db"]))

    def test_findings_that_do_not_check_out_are_dropped(self):
        model, w = build()

        def bad(cell, rid, user):
            return [{"requirement_id": "R9.C9.9", "problem": "no such requirement", "evidence": {"id": CO, "lines": "1-2"}, "severity": "high"},
                    {"requirement_id": None, "problem": "no such item", "evidence": {"id": "nope", "lines": "1-2"}, "severity": "high"},
                    {"requirement_id": None, "problem": "lines outside the item", "evidence": {"id": SO, "lines": "40-50"}, "severity": "high"}]
        w.findings = bad
        s = DocSession(w.llm, model, th.new_run(), CFG)
        s.start()
        st = run(s.review(cells=["R1/db"]))
        self.assertEqual(model.critic["R1/db"]["findings"], [])
        self.assertEqual(st.dropped, 3)

    def test_a_cell_is_not_reviewed_again_until_it_changes(self):
        model, w = build()
        s = DocSession(w.llm, model, th.new_run(), CFG)
        s.start()
        run(s.review())
        n = len(w.reviewed)
        run(s.review())
        self.assertEqual(len(w.reviewed), n)

    def test_the_critic_stops_when_its_budget_is_gone(self):
        model, w = build()
        s = DocSession(w.llm, model, th.new_run(), dataclasses.replace(CFG, critic_parallel=1), critic_budget=Budget(tokens=1, label="critic"))
        s.start()
        run(s.review())
        self.assertLess(len(w.reviewed), len(rank_cells(model, model.derive(CFG), [])))

    def test_stubs_and_empty_cells_are_not_reviewed(self):
        model, w = build()
        model.stmts["R1/db"] = dataclasses.replace(model.stmts["R1/db"], source="stub")
        d = model.derive(CFG)
        st = run(review_cells(w.llm, model, d, ["R1/db"], CFG))
        self.assertEqual((st.reviewed, st.calls), ([], 0))


# ---- fixes, the ladder, revert, accept ------------------------------------------------------------------------------------------------------
class Fixes(unittest.TestCase):
    def test_move_block_changes_the_home_and_the_checks_follow(self):
        model, _ = build()
        model.members["R1/db"] = []
        s, _ = session(model)
        self.assertTrue(any("coverage_unowned" in i.types for i in s.ranking.issues))
        before = s.severity()
        out = run(s.move_block(SO, "R1/db", "save_order lives with the order DB"))
        self.assertTrue(out.startswith("applied"), out)
        self.assertLess(s.severity(), before)
        self.assertEqual(s.model.homes(SO), ["R1/db"])
        self.assertNotIn("coverage_unowned", [t for i in s.ranking.issues for t in i.types])

    def test_move_block_refuses_what_it_cannot_do(self):
        model, _ = build()
        with self.assertRaisesRegex(FixError, "not a cell of the HLD"):
            move_block(model, SO, "R9/zzz")
        with self.assertRaisesRegex(FixError, "unknown block"):
            move_block(model, "nope", "R1/db")

    def test_a_fix_is_made_on_a_copy(self):
        model, _ = build()
        fix = move_block(model, VS, "R1/db")
        self.assertEqual(model.homes(VS), ["R1/api"])
        self.assertEqual(fix.model.homes(VS), ["R1/db"])

    def test_reslice_annotates_a_fallback_away(self):
        model, _ = build(CFG4)
        s, _ = session(model, cfg=CFG4)
        self.assertEqual(len(s.by_check["slice"]), 1)
        out = run(s.reslice(BG, "annotate", "six reveals are too many to read"))
        self.assertTrue(out.startswith("applied"), out)
        self.assertEqual(s.by_check["slice"], [])
        self.assertEqual(s.derived.slices.blocks[BG].reason_code, "forced")

    def test_reslice_the_other_way(self):
        model, _ = build(CFG4)
        fix = reslice(model, DP, "annotate")
        self.assertEqual(fix.model.force, {DP: "annotate"})
        self.assertEqual(fix.model.derive(CFG4).slices.blocks[DP].decision, "annotated")
        with self.assertRaisesRegex(FixError, "mode"):
            reslice(model, DP, "melt")

    def test_reorder_columns_validates_the_order(self):
        model, _ = build()
        with self.assertRaisesRegex(FixError, "exactly the columns"):
            reorder_columns(model, "R1", ["api"])
        with self.assertRaisesRegex(FixError, "already in this order"):
            reorder_columns(model, "R1", ["db", "api"])
        fix = reorder_columns(model, "R1", ["api", "db"])
        self.assertEqual([c["id"] for c in sorted(fix.model.hld["rows"][0]["columns"], key=lambda c: c["position"])], ["api", "db"])

    def test_only_the_affected_checks_run_again(self):
        model, _ = build()
        swap_columns(model)
        s, _ = session(model)
        base = dict(s.check_runs)
        self.assertEqual(base, {n: 1 for n in CHECKS})
        out = run(s.reorder_columns("R1", ["db", "api"], "the db column holds what create_order uses", why_not_smaller="the blocks are in the right cells"))
        self.assertTrue(out.startswith("applied"), out)
        ran = {n: s.check_runs[n] - base[n] for n in CHECKS}
        self.assertEqual(ran, {"coverage": 1, "not_in_hld": 0, "order": 1, "row_coherence": 0, "slice": 1, "link": 1, "critic": 1})
        self.assertEqual(s.by_check["order"], [])

    def test_a_move_only_rechecks_the_links_of_the_cells_it_touches(self):
        model, _ = build()
        s, _ = session(model)
        calls = []
        orig = s._run

        def spy(name, m, d, cells=None):
            calls.append((name, None if cells is None else sorted(cells)))
            return orig(name, m, d, cells)
        s._run = spy
        run(s.move_block(SL, "R1/db", "stock_level is a lookup the db column owns"))
        links = [c for n, c in calls if n == "link"]
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0], ["R1/api", "R1/db"])

    def test_a_fix_that_raises_the_total_severity_is_reverted(self):
        model, _ = build()
        s, _ = session(model)
        before = s.severity()
        out = run(s.move_block(VS, "R2/db", "validate_stock belongs with the refund flow"))
        self.assertIn("NOT applied (reverted)", out)
        self.assertEqual(s.severity(), before)
        self.assertEqual(s.model.homes(VS), ["R1/api"])                           # nothing changed
        last = s.run.dir / "doc_actions.jsonl"
        rec = json.loads(last.read_text().splitlines()[-1])
        self.assertEqual((rec["kind"], rec["kept"], rec["reverted"]), ("move_block", False, True))
        self.assertGreater(rec["severity_after"], rec["severity_before"])
        self.assertEqual(rec["reason"], "validate_stock belongs with the refund flow")

    def test_a_worse_fix_is_kept_when_the_new_issues_are_accepted_with_a_reason(self):
        model, _ = build()
        s, _ = session(model)
        out = run(s.move_block(VS, "R2/db", "validate_stock belongs with the refund flow"))
        ids = re.findall(r"^  (\S+) sev ", out, re.M)
        self.assertTrue(ids)
        out2 = run(s.move_block(VS, "R2/db", "validate_stock belongs with the refund flow", accept=[{"issue_id": i, "reason": "refunds validate stock too"} for i in ids]))
        self.assertTrue(out2.startswith("applied"), out2)
        self.assertEqual(s.model.homes(VS), ["R2/db"])
        self.assertEqual({r["note"] for r in s.accepted.records.values()}, {"refunds validate stock too"})
        self.assertEqual(s.ranking.accepted and len(s.ranking.accepted) > 0, True)

    def test_accepting_an_issue_that_is_not_there_changes_nothing(self):
        model, _ = build()
        s, _ = session(model)
        before = s.model.homes(VS)
        out = run(s.move_block(VS, "R2/db", "x", accept=[{"issue_id": "nope", "reason": "y"}]))
        self.assertIn("error", out)
        self.assertEqual(s.model.homes(VS), before)
        self.assertEqual(s.accepted.records, {})

    def test_every_action_states_its_reason(self):
        model, _ = build()
        s, _ = session(model)
        self.assertIn("a reason is required", run(s.move_block(SL, "R1/db", "  ")))
        self.assertIn("a reason is required", s.accept("x", ""))

    def test_accept_issue_hides_it_and_logs_the_reason(self):
        model, _ = build()
        model.members["R1/db"] = []
        s, _ = session(model)
        iid = s.ranking.issues[0].id
        before = s.severity()
        out = s.accept(iid, "save_order is a helper nobody owns on purpose")
        self.assertIn("accepted", out)
        self.assertLess(s.severity(), before)
        self.assertIn(iid, [i.id for i in s.ranking.accepted])
        rec = json.loads((s.run.dir / "doc_actions.jsonl").read_text().splitlines()[-1])
        self.assertEqual((rec["kind"], rec["reason"], rec["severity_before"] > rec["severity_after"]), ("accept", "save_order is a helper nobody owns on purpose", True))
        self.assertIn("already accepted", s.accept(iid, "again"))


class Ladder(unittest.TestCase):
    """Smallest fix first: reorder_columns (rung 4) is refused for an order issue until move_block (rung 1) was tried."""

    def planted(self):
        model, w = build()
        swap_columns(model)
        s, _ = session(model, w)
        self.assertEqual([i.types for i in s.ranking.issues if "order" in i.types][0], {"order": 1})
        return s

    def test_a_bigger_fix_is_refused_while_a_smaller_one_was_not_tried(self):
        s = self.planted()
        before = s.severity()
        out = run(s.reorder_columns("R1", ["db", "api"], "put db first"))
        self.assertTrue(out.startswith("not applied"), out)
        self.assertIn("move_block", out)
        self.assertEqual(s.severity(), before)
        self.assertEqual(s.fix_log, [])                                           # a refusal is not a try

    def test_the_smaller_fix_goes_first_and_then_the_bigger_one_is_allowed(self):
        s = self.planted()
        out = run(s.move_block(SO, "R2/db", "save_order might fit the refund db cell"))            # a try on the order issue's blocks: it makes things worse
        self.assertIn("NOT applied (reverted)", out)
        self.assertEqual([f["rung"] for f in s.fix_log], [1])                       # tried, and that counts although it was reverted
        self.assertEqual(len(s.by_check["order"]), 1)
        out = run(s.reorder_columns("R1", ["db", "api"], "put db first"))
        self.assertTrue(out.startswith("applied"), out)
        self.assertEqual(s.by_check["order"], [])
        self.assertEqual([f["rung"] for f in s.fix_log], [1, 4])

    def test_a_bigger_fix_is_not_held_back_by_an_issue_it_is_not_about(self):
        s = self.planted()
        out = run(s.move_block(SO, "R1/api", "keep save_order next to its only caller", keep_reference=True))      # resolves the order issue, adds a link issue
        self.assertTrue(out.startswith("applied"), out)
        self.assertEqual([sorted(i.types) for i in s.ranking.issues], [["link_check"]])
        again = run(s.reorder_columns("R1", ["db", "api"], "db first"))                    # the only issue in row R1 is a link issue: the rung 4 guard has nothing to hold
        self.assertTrue(again.startswith("applied"), again)

    def test_why_not_smaller_lifts_the_guard_and_is_logged(self):
        s = self.planted()
        out = run(s.reorder_columns("R1", ["db", "api"], "put db first", why_not_smaller="the block is not misplaced, the column is"))
        self.assertTrue(out.startswith("applied"), out)
        rec = json.loads((s.run.dir / "doc_actions.jsonl").read_text().splitlines()[-1])
        self.assertEqual((rec["rung"], rec["why_not_smaller"]), (4, "the block is not misplaced, the column is"))

    def test_rewrite_is_refused_before_the_smaller_fixes_of_a_slice_issue(self):
        model, w = build(CFG4)
        s, _ = session(model, w, cfg=CFG4)
        iid = s.ranking.issues[0].id
        self.assertEqual(s.ranking.get(iid).types, {"slice_fallback": 1})
        out = run(s.rewrite_cell("R1/api", [iid], "rewrite it"))
        self.assertTrue(out.startswith("not applied"), out)
        self.assertIn("reslice", out)


class HldEdits(unittest.TestCase):
    def planted(self):
        nat = {b: {"missing": ["R2/cache"], "placed": True} for b in (SL, VS, RO)}
        model, w = build(nat=nat)
        s, _ = session(model, w)
        self.assertEqual([sorted(i.types) for i in s.ranking.issues], [["not_in_hld"]])
        return s

    def test_the_hld_is_not_changed_for_a_first_issue(self):
        s = self.planted()
        out = run(s.edit_hld({"add_columns": [{"row": "R2", "column": "cache", "name": "Cache"}]}, "a cache column for the three blocks"))
        self.assertTrue(out.startswith("not applied"), out)
        self.assertIn("keeps recurring", out)
        self.assertEqual([c["id"] for c in s.model.hld["rows"][1]["columns"]], ["db", "api"])

    def test_the_hld_changes_after_the_same_kind_of_issue_keeps_recurring(self):
        s = self.planted()
        for blk, to in ((SL, "R1/db"), (SL, "R1/api")):          # stock_level is the one block here with no cite to lose
            out = run(s.move_block(blk, to, f"{blk} might fit another cell"))
            self.assertTrue(out.startswith("applied"), out)
        self.assertEqual(s.recurring(), {"not_in_hld": 2})
        self.assertEqual([sorted(i.types) for i in s.ranking.issues], [["not_in_hld"]])           # still open after two smaller fixes
        out = run(s.edit_hld({"add_columns": [{"row": "R2", "column": "cache", "name": "Cache"}]}, "the same missing cell keeps coming back"))
        self.assertTrue(out.startswith("applied"), out)
        self.assertEqual([c["id"] for c in s.model.hld["rows"][1]["columns"]], ["db", "api", "cache"])
        self.assertEqual(s.ranking.issues, [])
        self.assertIn("R2/cache", [c.id for c in s.derived.doc.cells])

    def test_hld_patch_validation_lists_every_problem(self):
        model, _ = build()
        with self.assertRaisesRegex(FixError, "unknown row 'R9'"):
            edit_hld(model, {"add_columns": [{"row": "R9", "column": "x", "name": "X"}]})
        with self.assertRaisesRegex(FixError, "unknown patch keys"):
            edit_hld(model, {"explode": 1})
        with self.assertRaisesRegex(FixError, "list every row once"):
            edit_hld(model, {"reorder_rows": ["R1"]})

    def test_merge_split_and_reorder_rows(self):
        model, _ = build()
        fix = edit_hld(model, {"reorder_rows": ["R2", "R1"]})
        self.assertEqual([r["id"] for r in sorted(fix.model.hld["rows"], key=lambda r: r["position"])], ["R2", "R1"])
        fix = edit_hld(model, {"merge_rows": [{"from": "R2", "into": "R1"}]})
        self.assertEqual([r["id"] for r in fix.model.hld["rows"]], ["R1"])
        self.assertIn(RO, [b for b, _ in fix.model.members["R1/api"]])
        self.assertNotIn("R2/api", fix.model.members)
        fix = edit_hld(model, {"split_row": [{"row": "R1", "new_row": {"id": "R3", "name": "Stock"}, "blocks": [SL]}]})
        self.assertEqual([b for b, _ in fix.model.members["R3/api"]], [SL])
        self.assertNotIn(SL, [b for b, _ in fix.model.members["R1/api"]])
        self.assertEqual([r["id"] for r in sorted(fix.model.hld["rows"], key=lambda r: r["position"])], ["R1", "R3", "R2"])       # the new row follows the one it came from
        with self.assertRaisesRegex(FixError, "homed in a cell of row R1"):
            edit_hld(model, {"split_row": [{"row": "R1", "new_row": {"id": "R3"}, "blocks": [RO]}]})


class Rewrite(unittest.TestCase):
    def test_rewriting_a_cell_calls_the_writer_with_the_issue_and_the_critic_reviews_it(self):
        model, w = build()
        model.stmts["R1/db"] = dataclasses.replace(model.stmts["R1/db"], statements=[], source="model")
        s, _ = session(model, w, critic=True)
        issue = next(i for i in s.ranking.issues if "link_check" in i.types)
        n_writer = len(w.users)
        out = run(s.rewrite_cell("R1/db", [issue.id], "the cell has no requirement"))
        self.assertTrue(out.startswith("applied"), out)
        self.assertEqual(len(w.users) - n_writer, 1)
        self.assertIn("no_requirements", w.users[-1])                              # the issue's text is in the writer's prompt
        self.assertEqual([c for c in w.seen if c[0] == "cell"][-1][1], "Create order × Orders DB")
        self.assertTrue(s.model.stmts["R1/db"].statements)
        self.assertEqual(s.by_check["link"], [])
        self.assertEqual(w.reviewed, ["Create order × Orders DB"])                  # the critic reviewed the rewritten cell, only that
        self.assertIn("R1/db", s.model.critic)

    def test_unknown_issue_and_cells(self):
        model, w = build()
        s, _ = session(model, w)
        self.assertIn("no issue 'nope'", run(s.rewrite_cell("R1/db", ["nope"], "x")))


class Prune(unittest.TestCase):
    def test_a_moved_block_leaves_no_stale_cite(self):
        model, _ = build()
        new = move_block(model, VS, "R1/db").model
        d = new.derive(CFG)
        changed = prune(new, d)
        self.assertIn("R1/api", changed)
        ids = {i.id for i in d.docs["R1/api"].items}
        self.assertTrue(all(c["id"] in ids for st in new.stmts["R1/api"].statements for c in st["cites"]))


# ---- the loop ----------------------------------------------------------------------------------------------------------------------------
def tc(*calls) -> Reply:
    return Reply(tool_calls=tuple(calls))


class Script:
    """The main agent's replies, in order; every tool result it saw is kept."""

    def __init__(self, *replies):
        self.queue, self.results = list(replies), []

    def __call__(self, req):
        tools = [m["content"] for m in req.messages if m["role"] == "tool"]
        if tools and (not self.results or tools[-1] != self.results[-1]):
            self.results.append(tools[-1])
        if not self.queue:
            raise AssertionError("the main agent was called more often than scripted")
        r = self.queue.pop(0)
        return r(req) if callable(r) else r


def loop(model=None, writer=None, script=None, cfg=None, budget=None):
    if model is None:
        model, writer = build(cfg or CFG)
    writer = writer or Writer()
    writer.main = script
    cfg = cfg or dataclasses.replace(CFG, critic=False)
    fix = DocFix(writer.llm, th.setup_repo()["ctx"], th.new_run(), model, cfg, budget=budget or Budget(label="run"), initial_context="(repo context)")
    return fix, writer


class Loop(unittest.TestCase):
    def test_a_clean_doc_ends_at_once_without_calling_the_main_agent(self):
        fix, _ = loop(script=Script())
        res = run(fix.run())
        self.assertEqual((res.status, res.complete, len(res.state.actions)), ("complete", True, 0))

    def test_the_status_header(self):
        model, _ = build()
        swap_columns(model)
        model.members["R2/api"] = [(DP, False), (BG, False)]                         # refund_order is nobody's home
        fix, w = loop(model, script=Script(json_reply(FINAL)))
        state = fix.new_state()
        fix.session.start(state)
        head = doc_header(state, fix.session, fix.cfg).splitlines()
        self.assertRegex(head[0], r"^budget \d+% \| \d+ open issues \| top sev [\d.]+ \| coverage \d+% \| order violations 1 \| critic reviewed 0/\d+ cells$")
        self.assertIn("Open issues by severity", head[1])
        self.assertTrue(any("coverage_unowned" in ln for ln in head))

    def test_the_ladder_in_the_loop_a_smaller_fix_is_applied_before_a_bigger_one(self):
        model, w = build()
        swap_columns(model)
        reorder = ("reorder_columns", {"row": "R1", "order": ["db", "api"], "reason": "db first"})
        script = Script(tc(reorder),                                                                                    # refused: a smaller fix comes first
                        tc(("move_block", {"block": SO, "to_cell": "R2/db", "reason": "save_order might fit the refund db cell"})),     # tried (and reverted)
                        tc(reorder), json_reply(FINAL))                                                                  # now allowed
        fix, _ = loop(model, w, script)
        res = run(fix.run())
        self.assertTrue(script.results[0].startswith("not applied: a smaller fix has not been tried"), script.results[0])
        self.assertIn("move_block", script.results[0])
        self.assertIn("NOT applied (reverted)", script.results[1])
        acts = res.state.actions
        self.assertEqual([(a["kind"], a["rung"], a["kept"]) for a in acts], [("move_block", 1, False), ("reorder_columns", 4, True)])
        self.assertTrue(all(a["reason"] and "severity_before" in a and "severity_after" in a for a in acts))
        self.assertGreater(acts[0]["severity_after"], acts[0]["severity_before"])
        self.assertGreater(acts[1]["severity_before"], acts[1]["severity_after"])
        self.assertEqual((res.status, res.complete), ("complete", True))

    def test_a_bad_fix_is_reverted_in_the_loop(self):
        model, w = build()
        model.members["R1/db"] = []                                                  # save_order is nobody's home: an issue above the threshold
        script = Script(tc(("move_block", {"block": VS, "to_cell": "R2/db", "reason": "refunds validate stock"})),
                        tc(("accept_issue", {"issue_id": "nope", "reason": "x"})), json_reply(FINAL))
        fix, _ = loop(model, w, script)
        res = run(fix.run())
        self.assertIn("NOT applied (reverted)", script.results[0])
        self.assertEqual(res.session.model.homes(VS), ["R1/api"])
        a = res.state.actions[0]
        self.assertEqual((a["kind"], a["kept"], a["reverted"]), ("move_block", False, True))
        self.assertGreater(a["severity_after"], a["severity_before"])
        self.assertAlmostEqual(res.session.severity(), a["severity_before"])           # the doc is as it was

    def test_the_hld_is_edited_only_after_repeated_issues(self):
        nat = {b: {"missing": ["R2/cache"], "placed": True} for b in (SL, VS, RO)}
        model, w = build(nat=nat)
        patch = {"add_columns": [{"row": "R2", "column": "cache", "name": "Cache"}]}
        script = Script(tc(("edit_hld", {"patch": patch, "reason": "add the cache column"})),
                        tc(("move_block", {"block": SL, "to_cell": "R1/db", "reason": "try another cell"})),
                        tc(("move_block", {"block": SL, "to_cell": "R1/api", "reason": "try the first cell again"})),
                        tc(("edit_hld", {"patch": patch, "reason": "the same issue keeps recurring"})), json_reply(FINAL))
        fix, _ = loop(model, w, script)
        res = run(fix.run())
        self.assertTrue(script.results[0].startswith("not applied"), script.results[0])
        self.assertEqual([a["kind"] for a in res.state.actions], ["move_block", "move_block", "edit_hld"])
        self.assertEqual(res.status, "complete")
        self.assertEqual(res.session.ranking.issues, [])

    def test_remaining_issues_are_exported(self):
        model, w = build()
        swap_columns(model)
        model.members["R2/api"] = [(DP, False), (BG, False)]                         # refund_order is nobody's home
        script = Script(tc(("accept_issue", {"issue_id": "x", "reason": "x"})), json_reply(FINAL))
        fix, _ = loop(model, w, script)
        res = run(fix.run())
        out = Path(res.out_dir)
        self.assertEqual(out.name, "final_doc")
        for name in ("open_issues.json", "open_issues.md", "accepted_issues.json", "actions.json", "summary.json", "requirements.json", "links.json", "hld.json",
                     "cells.json", "slices.json", "critic.json"):
            self.assertTrue((out / name).exists(), name)
        left = json.loads((out / "open_issues.json").read_text())
        self.assertEqual(len(left["issues"]), len(res.session.ranking.issues))
        self.assertTrue(left["issues"])
        self.assertIn("order violations 1", left["status"])
        self.assertTrue(all("cells" in i and "rows" in i and "above_threshold" in i for i in left["issues"]))
        self.assertIn("# Open issues", (out / "open_issues.md").read_text())
        self.assertEqual(json.loads((out / "summary.json").read_text())["open_issues"], len(left["issues"]))

    def test_accepted_issues_are_exported_with_their_reasons(self):
        model, w = build()
        model.members["R1/db"] = []
        fix, _ = loop(model, w, None)
        fix.session.start(fix.new_state())
        iid = fix.session.ranking.issues[0].id
        script = Script(tc(("accept_issue", {"issue_id": iid, "reason": "intended"})), json_reply(FINAL))
        w.main = script
        res = run(fix.run())
        acc = json.loads((Path(res.out_dir) / "accepted_issues.json").read_text())
        self.assertEqual([(a["id"], a["reason"], a["hidden_now"]) for a in acc], [(iid, "intended", True)])

    def test_the_loop_stops_when_the_last_actions_gained_nothing(self):
        model, w = build()
        model.members["R1/db"] = []
        moves = [tc(("move_block", {"block": VS, "to_cell": "R2/db", "reason": f"try {n}"})) for n in range(4)]
        script = Script(*moves, json_reply(FINAL))
        fix, _ = loop(model, w, script, cfg=dataclasses.replace(CFG, critic=False, stop_window=4, min_gain=0.5))
        res = run(fix.run())
        self.assertEqual(res.status, "marginal_gain")
        self.assertEqual(len(res.state.actions), 4)

    def test_marginal_gain(self):
        a = lambda b, c, kept=True: {"severity_before": b, "severity_after": c, "kept": kept}       # noqa: E731
        self.assertIsNone(marginal_gain([a(5, 4)], 3))
        self.assertEqual(marginal_gain([a(9, 8), a(8, 6), a(6, 5), a(5, 5)], 3), 3.0)
        self.assertEqual(marginal_gain([a(5, 7, kept=False), a(5, 9, kept=False)], 2), 0.0)       # a reverted fix gained nothing

    def test_the_loop_stops_on_budget(self):
        model, w = build()
        model.members["R1/db"] = []
        script = Script(*[tc(("accept_issue", {"issue_id": "nope", "reason": "x"})) for _ in range(10)])
        fix, _ = loop(model, w, script, budget=Budget(steps=3, label="run"))
        res = run(fix.run())
        self.assertTrue(res.status.startswith("budget"), res.status)
        self.assertTrue((Path(res.out_dir) / "open_issues.json").exists())

    def test_the_critic_runs_before_the_main_loop_and_its_findings_are_issues(self):
        model, w = build()
        w.findings = lambda cell, rid, user: finding(cell, rid, user) if cell.endswith("Orders DB") and cell.startswith("Create") else []
        fix, _ = loop(model, w, Script(json_reply(FINAL)), cfg=dataclasses.replace(CFG, critic=True))
        res = run(fix.run())
        self.assertTrue(w.reviewed)
        self.assertEqual(res.session.critic_counts()[0], len(w.reviewed))
        self.assertTrue(any("critic" in i.types for i in res.session.ranking.issues))
        crit = json.loads((Path(res.out_dir) / "critic.json").read_text())
        self.assertIn("R1/db", crit["cells"])

    def test_the_tools_the_main_agent_sees(self):
        fix, _ = loop(script=Script())
        spec = fix.spec()
        for t in ("expand_issue", "accept_issue", "move_block", "reslice", "rewrite_cell", "reorder_columns", "edit_hld", "get_block", "neighbors", "file_outline"):
            self.assertIn(t, spec.tools)
        self.assertEqual(spec.tier, "strong")
        self.assertTrue(all(t in fix.harness.registry for t in spec.tools), [t for t in spec.tools if t not in fix.harness.registry])


class Outputs(unittest.TestCase):
    maxDiff = None

    def test_a_written_doc_loads_again(self):
        model, w = build()
        fix, _ = loop(model, w, Script(json_reply(FINAL)))
        res = run(fix.run())
        out = Path(res.out_dir)
        again = load_model(out, model.static)
        self.assertEqual(again.members, {k: v for k, v in model.members.items()})
        self.assertEqual({k: v.statements for k, v in again.stmts.items()}, {k: v.statements for k, v in model.stmts.items()})
        self.assertEqual({k: v.texts for k, v in [("top", again.top)]}, {k: v.texts for k, v in [("top", model.top)]})
        self.assertEqual(again.section_recs.keys(), model.section_recs.keys())

    def test_the_final_requirements_are_assembled_by_phase_25(self):
        model, w = build()
        fix, _ = loop(model, w, Script(json_reply(FINAL)))
        res = run(fix.run())
        reqs = json.loads((Path(res.out_dir) / "requirements.json").read_text())
        self.assertEqual({c["cell"] for c in reqs["cells"]}, set(MEMBERS))
        self.assertEqual(len(json.loads((Path(res.out_dir) / "cells.json").read_text())["cells"]), 4)


if __name__ == "__main__":
    unittest.main()
