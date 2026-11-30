"""Phase 25: requirements in EARS form and the links (requirements/), with the mock client. No network, no real model.

A hand-built change: row R1 "Create order" and row R2 "Refund order", columns ``api`` and ``db``, five blocks in four cells (plus a reference):

    R1/api  create_order (src/orders.py 1-5), validate_stock (7-10), stock_level (src/stock.py, unchanged)
    R1/db   save_order (src/db.py 1-4), also shown in R2/db as a reference (annotated, not sliced)
    R2/api  refund_order (src/refunds.py 1-4)
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_changes as tch  # noqa: E402
import test_harness as th  # noqa: E402
import test_mapper as tm  # noqa: E402
from harness import Budget, MockLLM, Reply  # noqa: E402
from requirements import (BlockDoc, CellSpec, Edge, RequirementsConfig, RequirementsInput, build_cell_docs, check_cell, inputs_from_run, interfaces,  # noqa: E402
                          mark_stale, names_in, report_text, reverse_index, run_requirements, template_problem)
from requirements.ears import parse_lines  # noqa: E402
from requirements.links import item_hashes  # noqa: E402
from requirements.load import commits_of, hunks_by_file  # noqa: E402
from requirements.prompts import ears_top_prompt, ears_writer_prompt  # noqa: E402
from requirements.writer import cell_prompt, rank_cells, stub_statements  # noqa: E402

ORDERS = ("def create_order(cart):\n"                         # 1
          "    order = build_order(cart)\n"                   # 2
          "    validate_stock(order)\n"                       # 3
          "    save_order(order)\n"                           # 4
          "    return order\n"                                # 5
          "\n"                                                # 6
          "def validate_stock(order):\n"                      # 7
          "    if order.qty > stock_level(order.sku):\n"      # 8
          "        raise OutOfStock(order.sku)\n"             # 9
          "    return True\n")                                # 10
DB = "def save_order(order):\n    row = to_row(order)\n    session.add(row)\n    return row\n"
REFUNDS = "def refund_order(order_id):\n    order = load_order(order_id)\n    save_order(order)\n    return order\n"
STOCK = "def stock_level(sku):\n    return counts[sku]\n"
TESTS = "def test_create():\n    assert create_order(cart)\n"
FILES = {"src/orders.py": ORDERS, "src/db.py": DB, "src/refunds.py": REFUNDS, "src/stock.py": STOCK, "tests/test_orders.py": TESTS}

CO, VS, SL = "src/orders.py::create_order", "src/orders.py::validate_stock", "src/stock.py::stock_level"
SO, RO, TC, LOG = "src/db.py::save_order", "src/refunds.py::refund_order", "tests/test_orders.py::test_create", "src/log.py::log"


def doc(bid: str, start: int, end: int, name: str, status: str = "changed", sig: str | None = None) -> BlockDoc:
    return BlockDoc(bid, bid.split("::")[0], start, end, name, "function", sig or f"def {name}(...)", status)


HLD = {"rows": [{"id": "R1", "name": "Create order", "type": "capability", "position": 1, "overview": "A customer places an order.", "columns": []},
                {"id": "R2", "name": "Refund order", "type": "capability", "position": 2, "overview": "Support refunds an order.", "columns": []}],
       "columns": [{"id": "api", "name": "Orders API", "kind": "normal", "responsibility": "Handles the order requests."},
                   {"id": "db", "name": "Orders DB", "kind": "normal", "responsibility": "Stores orders."}]}


def world(**kw) -> RequirementsInput:
    cells = [CellSpec("R1/api", "R1", "api", "Create order", "Orders API", ((CO, True), (VS, True), (SL, True))),
             CellSpec("R1/db", "R1", "db", "Create order", "Orders DB", ((SO, True),)),
             CellSpec("R2/api", "R2", "api", "Refund order", "Orders API", ((RO, True),)),
             CellSpec("R2/db", "R2", "db", "Refund order", "Orders DB", ((SO, False),))]
    blocks = {CO: doc(CO, 1, 5, "create_order", sig="def create_order(cart)"), VS: doc(VS, 7, 10, "validate_stock", sig="def validate_stock(order)"),
              SL: doc(SL, 1, 2, "stock_level", "context"), SO: doc(SO, 1, 4, "save_order", sig="def save_order(order)"), RO: doc(RO, 1, 4, "refund_order")}
    ann = {SO: {"block": SO, "home": "R1/db", "notes": [], "references": [{"cell": "R2/db", "notes": ["lines 2-3 run only for the refund flow → §R1.save_order"]}]}}
    edges = [Edge(CO, VS, "call", 3, False), Edge(CO, SO, "call", 4, False), Edge(VS, SL, "call", 8, False), Edge(RO, SO, "call", 3, False),
             Edge(CO, LOG, "call", 2, True), Edge(TC, CO, "call", 2, False)]
    kw.setdefault("annotations", ann)
    kw.setdefault("edges", edges)
    kw.setdefault("block_column", {CO: "api", VS: "api", SL: "api", SO: "db", RO: "api", LOG: "db"})
    kw.setdefault("tests", frozenset({TC}))
    kw.setdefault("signatures", {LOG: "def log(msg)"})
    kw.setdefault("hunks", {"src/orders.py": [{"old_start": 2, "old_lines": 1, "new_start": 2, "new_lines": 2}], "src/db.py": [{"old_start": 3, "old_lines": 0, "new_start": 3, "new_lines": 1}]})
    kw.setdefault("commits", {CO: [{"sha": "a" * 40, "subject": "add stock check"}]})
    return RequirementsInput(HLD, cells, blocks, lambda f: FILES.get(f), **kw)


# ---- the mock writer -------------------------------------------------------------------------------------------------------------------
HEAD = re.compile(r"^### (slice|block) (\S+)  (\S+)  (\S+):(\d+)-(\d+)  (CHANGED|unchanged)$", re.M)


def good_cell(user: str) -> list[dict]:
    """A valid answer for a cell prompt: one event statement per changed item (or per first item), citing it and naming it."""
    heads = [h for h in HEAD.findall(user) if h[0] != "reference"]
    changed = [h for h in heads if h[6] == "CHANGED"] or heads[:1]
    return [{"id": f"x{n}", "template": "event", "text": f"When the flow runs, the system shall run `{h[2]}`.", "cites": [{"id": h[1], "lines": f"{h[4]}-{h[5]}"}]}
            for n, h in enumerate(changed, 1)]


class Writer:
    """A mock model. ``tamper(cell_name, attempt, tier, statements) -> statements`` damages the answers; ``top`` does the same for rows/columns."""

    def __init__(self, tamper=None, top=None):
        self.tamper, self.top = tamper, top
        self.seen: list[tuple[str, str, str]] = []             # (kind, key, tier)
        self.attempts: dict[str, int] = {}
        self.users: list[str] = []
        self.llm = MockLLM(responder=self._respond, cfg=th.CFG)

    def _respond(self, req):
        user = next(m for m in reversed(req.messages) if m["role"] == "user")["content"]
        first = next(m for m in req.messages if m["role"] == "user")["content"]
        self.users.append(user)
        if "Part to write: ROW REQUIREMENTS" in first:
            rows = re.findall(r"^Row (\S+): (.+?)  \(type", first, re.M)
            n = self.attempts["rows"] = self.attempts.get("rows", 0) + 1
            self.seen.append(("rows", "", req.tier))
            data = [{"row": r, "text": f"When the {name} flow starts, the system shall complete it."} for r, name in rows]
            return Reply(content=json.dumps(self.top("rows", n, data) if self.top else data))
        if "Part to write: COLUMN RESPONSIBILITIES" in first:
            cols = re.findall(r"^Column (\S+): (.+?)  \(kind", first, re.M)
            n = self.attempts["cols"] = self.attempts.get("cols", 0) + 1
            self.seen.append(("cols", "", req.tier))
            data = [{"column": c, "statements": [f"The {name} shall do its part."]} for c, name in cols]
            return Reply(content=json.dumps(self.top("cols", n, data) if self.top else data))
        cell = re.search(r"^Cell: (.+)$", first, re.M).group(1)
        n = self.attempts[cell] = self.attempts.get(cell, 0) + 1
        self.seen.append(("cell", cell, req.tier))
        data = good_cell(first)
        return Reply(content=json.dumps(self.tamper(cell, n, req.tier, data) if self.tamper else data))


def run(inp=None, writer=None, cfg=None, **kw):
    writer = writer or Writer()
    res = asyncio.run(run_requirements(writer.llm, inp or world(), cfg or RequirementsConfig(), **kw))
    return res, writer


def reqs_of(res, cell: str) -> list[dict]:
    return next(c for c in res.requirements["cells"] if c["cell"] == cell)["requirements"]


CELL_API = "Create order × Orders API"


# ---- the prompt, templates, names ------------------------------------------------------------------------------------------------------
class Prompt(unittest.TestCase):
    def test_the_writer_prompt_is_the_one_in_the_spec(self):
        self.assertEqual(ears_writer_prompt(), (
            "You write requirements for one cell of a design doc (one product flow × one\n"
            "component), in EARS form:\n"
            "  The <x> shall <y>. | When <trigger>, the <x> shall <y>. |\n"
            "  While <state>, the <x> shall <y>. | If <condition>, then the <x> shall <y>. |\n"
            "  Where <feature>, the <x> shall <y>.\n"
            "You get: the row requirement, the column responsibility, the cell's blocks and\n"
            "slices in order (code, signatures, annotations), and which are changed.\n"
            "Write 1-8 statements covering what this cell's code does in this flow. Every\n"
            "statement cites the block/slice ids that implement it, plus a line range for\n"
            "the key evidence. Every changed block/slice must be cited at least once.\n"
            "Use names that appear in the cited code. Don't describe code you weren't given.\n"
            "Return JSON: [{id, template, text, cites: [{id, lines}]}].\n"))
        self.assertIn("ONE event-driven statement per row", ears_top_prompt())

    def test_template_has_to_match_the_text(self):
        ok = {"ubiquitous": "The api shall log.", "event": "When a cart arrives, the system shall save it.", "state": "While stock is low, the api shall warn.",
              "unwanted": "If the stock is short, then the api shall raise.", "optional": "Where gifts are on, the api shall wrap."}
        for t, text in ok.items():
            self.assertIsNone(template_problem(t, text), t)
        self.assertIn("starts with 'When'", template_problem("event", "The api shall log."))
        self.assertIn("starts with 'If'", template_problem("unwanted", "When x, then the api shall y."))
        self.assertIn("then the", template_problem("unwanted", "If x the api shall y."))
        self.assertIn("no 'shall'", template_problem("ubiquitous", "The api logs."))
        self.assertIn("not one of", template_problem("maybe", "The api shall log."))
        self.assertIn("When <", template_problem("event", "When a cart arrives the api shall save."))

    def test_names_are_the_identifier_looking_words(self):
        self.assertEqual(names_in("When the cart is saved, the system shall call `save_order` and validateStock()."), ["save_order", "validateStock"])
        self.assertEqual(names_in("The module shall raise OutOfStock when stock is low."), ["OutOfStock"])   # CamelCase is a name
        self.assertEqual(names_in("The module shall raise an error when Stock is low."), [])                 # a single capitalised word is not
        self.assertEqual(names_in("The Orders API shall use `Order.qty`."), ["Order", "qty"])
        self.assertEqual(names_in("The system shall use order_id and getOrder()."), ["order_id", "getOrder"])

    def test_line_ranges(self):
        self.assertEqual([parse_lines(s) for s in ("3", "3-5", "L3-L5", " 4 - 6 ", "5-3", "x")], [(3, 3), (3, 5), (3, 5), (4, 6), None, None])


# ---- the cell documents --------------------------------------------------------------------------------------------------------------
class Documents(unittest.TestCase):
    def test_items_come_from_the_cells_blocks_in_order(self):
        docs = build_cell_docs(world())
        a = docs["R1/api"]
        self.assertEqual([(i.id, i.kind, i.changed, i.required) for i in a.items], [(CO, "block", True, True), (VS, "block", True, True), (SL, "block", False, False)])
        self.assertEqual(a.items[0].code, ORDERS.splitlines()[0] + "\n" + "\n".join(ORDERS.splitlines()[1:5]))
        self.assertEqual([i.id for i in a.required], [CO, VS])
        r = docs["R2/db"].items
        self.assertEqual([(i.id, i.kind, i.required, i.notes) for i in r], [(SO, "reference", False, ["lines 2-3 run only for the refund flow → §R1.save_order"])])

    def test_a_sliced_block_gives_slices_here_and_links_there(self):
        sid1, sid2 = f"{CO}#aaaaaaaa", f"{CO}#bbbbbbbb"
        views = {"R1/api": [{"kind": "expanded", "slice": sid1, "start": 1, "end": 3, "context": []},
                            {"kind": "link", "slice": sid2, "start": 4, "end": 5, "revealed_in": "R1/db", "text": "…save, see §R1.create_order"}],
                 "R1/db": [{"kind": "expanded", "slice": sid2, "start": 4, "end": 5, "context": [{"start": 2, "end": 2, "names": ["order"]}]}]}
        inp = world(slices={CO: {"block": CO, "cells_view": views}})
        inp.cells[1] = CellSpec("R1/db", "R1", "db", "Create order", "Orders DB", ((SO, True), (CO, False)))
        docs = build_cell_docs(inp)
        a, d = docs["R1/api"], docs["R1/db"]
        self.assertEqual([(i.id, i.kind, i.start, i.end) for i in a.items if i.block == CO], [(sid1, "slice", 1, 3)])
        self.assertEqual(a.links, ["…save, see §R1.create_order"])
        sl = next(i for i in d.items if i.id == sid2)
        self.assertEqual((sl.kind, sl.start, sl.end, sl.changed, sl.required), ("slice", 4, 5, True, True))
        self.assertEqual(sl.context[0]["names"], ["order"])
        self.assertIn("save_order(order)", sl.code)
        self.assertIn("…save, see §R1.create_order", cell_prompt(a, "When x, the system shall y.", "The api shall z.", RequirementsConfig()))

    def test_only_changed_lines_of_a_block_make_a_slice_changed(self):
        inp = world()
        inp.blocks[CO].changed_lines = frozenset({4})
        sid1, sid2 = f"{CO}#aaaaaaaa", f"{CO}#bbbbbbbb"
        inp.slices[CO] = {"cells_view": {"R1/api": [{"kind": "expanded", "slice": sid1, "start": 1, "end": 3, "context": []},
                                                    {"kind": "expanded", "slice": sid2, "start": 4, "end": 5, "context": []}]}}
        items = {i.id: i for i in build_cell_docs(inp)["R1/api"].items}
        self.assertEqual((items[sid1].changed, items[sid2].changed), (False, True))

    def test_the_prompt_lists_what_must_be_cited_and_numbers_the_lines(self):
        a = build_cell_docs(world())["R1/api"]
        p = cell_prompt(a, "When an order is placed, the system shall store it.", "The Orders API shall take requests.", RequirementsConfig())
        self.assertIn(f"Changed items you must cite at least once: {CO}, {VS}", p)
        self.assertIn("Row requirement R1: When an order is placed", p)
        self.assertIn("Column responsibility api: The Orders API shall take requests.", p)
        self.assertIn(f"### block {VS}  validate_stock  src/orders.py:7-10  CHANGED", p)
        self.assertIn("    8|     if order.qty > stock_level(order.sku):", p)
        self.assertIn("signature: def validate_stock(order)", p)
        small = cell_prompt(a, "When x, the system shall y.", "The api shall z.", RequirementsConfig(max_item_lines=2))
        self.assertIn("more lines, up to line 5", small)

    def test_cells_are_ranked_by_changed_blocks(self):
        docs = build_cell_docs(world())
        self.assertEqual([d.cell.id for d in rank_cells(docs)], ["R1/api", "R1/db", "R2/api", "R2/db"])


# ---- the checks ------------------------------------------------------------------------------------------------------------------------
def stmt(cites, text="When the cart is saved, the system shall call `create_order`.", template="event"):
    return {"id": "x", "template": template, "text": text, "cites": [{"id": i, "lines": ln} for i, ln in cites]}


class Checks(unittest.TestCase):
    def setUp(self):
        self.docs = build_cell_docs(world())
        self.owner = {i.id: c for c, d in self.docs.items() for i in d.items if i.kind != "reference"}
        self.doc = self.docs["R1/api"]
        self.cfg = RequirementsConfig()

    def kinds(self, statements):
        return sorted(p.kind for p in check_cell(statements, self.doc, self.owner, self.cfg))

    def good(self):
        return [stmt([(CO, "1-5")]), stmt([(VS, "7-10")], "When stock is short, the system shall raise `OutOfStock` in `validate_stock`.")]

    def test_a_correct_answer_passes(self):
        self.assertEqual(check_cell(self.good(), self.doc, self.owner, self.cfg), [])

    def test_an_uncited_changed_block_is_caught(self):
        ps = check_cell(self.good()[:1], self.doc, self.owner, self.cfg)
        self.assertEqual([(p.kind, p.statement) for p in ps], [("uncited_changed", None)])
        self.assertIn(VS, ps[0].message)
        self.assertEqual(self.kinds([stmt([(CO, "1-5"), (SL, "1-2")])]), ["uncited_changed"])        # citing the unchanged block does not help

    def test_an_unchanged_block_need_not_be_cited(self):
        self.assertEqual(check_cell(self.good() + [stmt([(SL, "1-2")], "The api shall use `stock_level`.", "ubiquitous")], self.doc, self.owner, self.cfg), [])

    def test_a_citation_to_another_cell_is_caught(self):
        ps = check_cell(self.good() + [stmt([(SO, "1-4")], "When the order is saved, the system shall call `save_order`.")], self.doc, self.owner, self.cfg)
        self.assertEqual([p.kind for p in ps], ["foreign_cite"])
        self.assertIn("R1/db", ps[0].message)
        self.assertEqual(self.kinds([stmt([("src/nowhere.py::ghost", "1-2")]), *self.good()]), ["unknown_cite"])

    def test_a_reference_shown_in_this_cell_may_be_cited_but_need_not_be(self):
        doc = self.docs["R2/db"]
        self.assertEqual(check_cell([stmt([(SO, "1-4")], "When the order is saved, the system shall call `save_order`.")], doc, self.owner, self.cfg), [])
        ps = check_cell([stmt([(RO, "1-4")], "When x, the system shall call `refund_order`.")], doc, self.owner, self.cfg)
        self.assertEqual([p.kind for p in ps], ["foreign_cite"])               # refund_order is shown in R2/api only

    def test_an_invented_name_is_caught(self):
        bad = self.good()
        bad[0] = stmt([(CO, "1-5")], "When the cart arrives, the system shall call `charge_wallet` for the order.")
        ps = check_cell(bad, self.doc, self.owner, self.cfg)
        self.assertEqual([(p.kind, p.statement) for p in ps], [("unknown_name", 0)])
        self.assertIn("charge_wallet", ps[0].message)
        # a name that is in the cited item's signature or name path counts; one only in another item of the cell does not
        self.assertEqual(check_cell([stmt([(CO, "1-5")], "When x, the system shall use `stock_level`."), self.good()[1]], self.doc, self.owner, self.cfg)[0].kind, "unknown_name")
        self.assertEqual(self.kinds([stmt([(CO, "1-5")], "When x, the system shall call `build_order` and `create_order`."), self.good()[1]]), [])

    def test_template_cites_lines_and_counts_are_checked(self):
        self.assertEqual(self.kinds([stmt([(CO, "1-5")], "The system saves.", "event"), self.good()[1]]), ["template"])
        self.assertEqual(self.kinds([stmt([], "When x, the system shall y."), *self.good()]), ["no_cites"])
        self.assertEqual(self.kinds([stmt([(CO, "1-9")]), self.good()[1]]), ["bad_lines"])
        self.assertEqual(self.kinds([stmt([(CO, "1-5")]), stmt([(VS, "7-10")], "When stock is short, the system shall raise.", "event")] * 5), ["count"])
        self.assertEqual(self.kinds([]), ["count", "uncited_changed", "uncited_changed"])


# ---- the run ---------------------------------------------------------------------------------------------------------------------------
class Hierarchy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="requirements-test-")
        cls.res, cls.w = run(out_dir=cls.tmp)

    def test_ids_parents_and_statements(self):
        r = self.res.requirements
        self.assertEqual([(x["id"], x["hld_id"], x["template"], x["tier"]) for x in r["rows"]], [("R1", "R1", "event", "strong"), ("R2", "R2", "event", "strong")])
        self.assertEqual(r["rows"][0]["text"], "When the Create order flow starts, the system shall complete it.")
        self.assertEqual([(x["id"], x["hld_id"], x["tier"], x["statements"]) for x in r["columns"]],
                         [("C1", "api", "strong", ["The Orders API shall do its part."]), ("C2", "db", "strong", ["The Orders DB shall do its part."])])
        a = reqs_of(self.res, "R1/api")
        self.assertEqual([x["id"] for x in a], ["R1.C1.1", "R1.C1.2"])
        self.assertEqual({(x["parents"]["row"], x["parents"]["column"], x["tier"], x["status"], x["template"]) for x in a}, {("R1", "C1", "cheap", "ok", "event")})
        self.assertEqual([x["id"] for x in reqs_of(self.res, "R1/db")], ["R1.C2.1"])
        self.assertEqual([x["id"] for x in reqs_of(self.res, "R2/api")], ["R2.C1.1"])
        self.assertEqual(reqs_of(self.res, "R2/db"), [])                                    # it shows only a reference: nothing to write, no call
        self.assertNotIn(("cell", "Refund order × Orders DB", "cheap"), self.w.seen)

    def test_one_cheap_call_per_cell_and_one_strong_call_each_for_rows_and_columns(self):
        self.assertEqual(sorted(self.w.seen), sorted([("rows", "", "strong"), ("cols", "", "strong"), ("cell", CELL_API, "cheap"), ("cell", "Create order × Orders DB", "cheap"),
                                                       ("cell", "Refund order × Orders API", "cheap")]))
        self.assertEqual(self.res.coverage["cells"]["calls"], 5)

    def test_cites_carry_the_hash_lines_and_block(self):
        c = reqs_of(self.res, "R1/api")[0]["cites"][0]
        self.assertEqual(set(c), {"id", "kind", "block", "file", "lines", "hash"})
        self.assertEqual((c["id"], c["kind"], c["block"], c["file"], c["lines"]), (CO, "block", CO, "src/orders.py", "1-5"))
        self.assertEqual(c["hash"], item_hashes(self.res.docs)[CO])

    def test_the_outputs_are_written(self):
        d = Path(self.tmp)
        for name in ("requirements.json", "links.json", "interfaces.json", "coverage.json", "coverage.txt"):
            self.assertTrue((d / name).exists(), name)
        self.assertEqual(json.loads((d / "requirements.json").read_text()), json.loads(json.dumps(self.res.requirements)))
        self.assertEqual(set(json.loads((d / "links.json").read_text())),
                         {"version", "requirement_to_items", "item_to_requirements", "uses", "tests", "history", "hashes", "stale", "parents"})
        text = (d / "coverage.txt").read_text()
        self.assertTrue(text.startswith("requirements: 2 rows (0 auto), 2 columns (0 auto), 4 cells empty 1, model 3; 4 cell requirements; 5 model calls (2 for rows/columns)"), text)
        self.assertIn("changed blocks/slices cited: 4/4", text)

    def test_the_coverage_report(self):
        c = self.res.coverage
        self.assertEqual((c["requirements"], c["changed_items"], c["changed_items_cited"], c["uncited_changed"], c["problems"]), (4, 4, 4, [], []))
        self.assertEqual([(x["cell"], x["changed_items"], x["cited"], x["requirements"]) for x in c["per_cell"]],
                         [("R1/api", 2, 2, 2), ("R1/db", 1, 1, 1), ("R2/api", 1, 1, 1), ("R2/db", 0, 0, 0)])


class References(unittest.TestCase):
    def test_a_cited_reference_carries_the_hash_of_the_code_in_its_home_cell(self):
        inp = world()
        inp.cells[2] = CellSpec("R2/api", "R2", "api", "Refund order", "Orders API", ((RO, True), (SO, False)))
        inp.annotations[SO]["references"].append({"cell": "R2/api", "notes": ["lines 2-3 run only for the refund flow"]})

        def tamper(cell, n, tier, data):
            if cell == "Refund order × Orders API":
                data[0]["cites"].append({"id": SO, "lines": "1-4"})
                data[0]["text"] = "When the order is refunded, the system shall run `refund_order` and `save_order`."
            return data
        res, w = run(inp, Writer(tamper))
        (r,) = reqs_of(res, "R2/api")
        self.assertEqual([c["id"] for c in r["cites"]], [RO, SO])
        self.assertEqual((r["cites"][1]["kind"], r["cites"][1]["hash"]), ("reference", item_hashes(res.docs)[SO]))
        self.assertEqual(r["cites"][1]["hash"], reqs_of(res, "R1/db")[0]["cites"][0]["hash"])
        self.assertEqual(next(c for c in res.requirements["cells"] if c["cell"] == "R2/api")["source"], "model")


class Retries(unittest.TestCase):
    def test_a_failed_check_is_retried_once_with_the_problems_and_then_passes(self):
        def tamper(cell, n, tier, data):
            return data[:1] if cell == CELL_API and n == 1 else data
        res, w = run(writer=Writer(tamper))
        self.assertEqual([("cell", CELL_API, "cheap")] * 2, [s for s in w.seen if s[1] == CELL_API])
        feedback = next(u for u in w.users if u.startswith("Problems with your answer"))
        self.assertIn(f"the changed block {VS}", feedback)
        c = next(c for c in res.requirements["cells"] if c["cell"] == "R1/api")
        self.assertEqual((c["source"], c["calls"], c["tiers"]), ("retry", 2, ["cheap", "cheap"]))
        self.assertEqual({r["tier"] for r in c["requirements"]}, {"cheap"})

    def test_a_cite_to_another_cell_is_retried(self):
        def tamper(cell, n, tier, data):
            if cell == CELL_API and n == 1:
                data[0]["cites"] = [{"id": SO, "lines": "1-4"}]
            return data
        res, w = run(writer=Writer(tamper))
        self.assertTrue(any("belongs to cell R1/db" in u for u in w.users))
        self.assertEqual(next(c for c in res.requirements["cells"] if c["cell"] == "R1/api")["source"], "retry")

    def test_after_two_failures_the_strong_tier_is_asked(self):
        def tamper(cell, n, tier, data):
            if cell == CELL_API and tier == "cheap":
                data[0]["text"] = "When the flow runs, the system shall run `charge_wallet`."
            return data
        res, w = run(writer=Writer(tamper))
        self.assertEqual([s[2] for s in w.seen if s[1] == CELL_API], ["cheap", "cheap", "strong"])
        c = next(c for c in res.requirements["cells"] if c["cell"] == "R1/api")
        self.assertEqual((c["source"], c["tiers"]), ("strong", ["cheap", "cheap", "strong"]))
        self.assertEqual({r["tier"] for r in c["requirements"]}, {"strong"})
        self.assertIn("charge_wallet", next(u for u in w.users if "charge_wallet" in u and u.startswith("Row requirement")))   # the strong prompt lists the problems

    def test_a_cell_that_never_passes_gets_a_stub_listing_its_blocks(self):
        def tamper(cell, n, tier, data):
            return data[:1] if cell == CELL_API else data
        res, w = run(writer=Writer(tamper))
        c = next(c for c in res.requirements["cells"] if c["cell"] == "R1/api")
        self.assertEqual((c["source"], c["calls"]), ("stub", 3))
        (r,) = c["requirements"]
        self.assertEqual((r["status"], r["tier"], r["template"]), ("stub", "stub", "ubiquitous"))
        self.assertEqual([x["id"] for x in r["cites"]], [CO, VS, SL])
        self.assertIn("create_order, validate_stock, stock_level", r["text"])
        self.assertEqual([p["kind"] for p in res.coverage["problems"]], ["stub"])
        self.assertEqual(res.coverage["uncited_changed"], [])

    def test_no_retry_when_switched_off(self):
        def tamper(cell, n, tier, data):
            return data[:1] if cell == CELL_API else data
        res, w = run(writer=Writer(tamper), cfg=RequirementsConfig(retry=False))
        self.assertEqual(len([s for s in w.seen if s[1] == CELL_API]), 1)
        self.assertEqual(next(c for c in res.requirements["cells"] if c["cell"] == "R1/api")["source"], "stub")

    def test_a_reply_that_is_not_json_counts_as_a_failure(self):
        w = Writer()
        inner = w._respond
        state = {"n": 0}

        def respond(req):
            if "Cell: Refund order × Orders API" in req.messages[1]["content"] and state["n"] == 0:
                state["n"] = 1
                return Reply(content="sorry, no")
            return inner(req)
        w.llm.responder = respond
        res, w = run(writer=w)
        c = next(c for c in res.requirements["cells"] if c["cell"] == "R2/api")
        self.assertEqual((c["source"], c["calls"]), ("retry", 2))


class Budgets(unittest.TestCase):
    def test_cells_are_written_in_rank_order_until_the_budget_is_gone(self):
        res, w = run(cfg=RequirementsConfig(max_cells=1, parallel=1))
        by = {c["cell"]: c for c in res.requirements["cells"]}
        self.assertEqual({k: v["source"] for k, v in by.items()}, {"R1/api": "model", "R1/db": "stub", "R2/api": "stub", "R2/db": "empty"})
        self.assertEqual(by["R1/db"]["stub_reason"], "beyond the cell budget (max_cells)")
        (stub,) = by["R2/api"]["requirements"]
        self.assertEqual([c["id"] for c in stub["cites"]], [RO])
        self.assertEqual(stub["id"], "R2.C1.1")
        self.assertEqual([(r["rank"]) for r in (by["R1/api"], by["R1/db"], by["R2/api"])], [1, 2, 3])
        self.assertEqual(res.coverage["uncited_changed"], [])                                # a stub cites its blocks, so coverage stays complete

    def test_an_exhausted_budget_stubs_the_rest(self):
        res, w = run(writer=Writer(), budget=Budget(tokens=1))
        self.assertEqual({c["source"] for c in res.requirements["cells"]}, {"stub", "empty"})
        self.assertTrue(all(c["stub_reason"].startswith("budget exhausted") for c in res.requirements["cells"] if c["source"] == "stub"))
        self.assertEqual([r["source"] for r in res.requirements["rows"]], ["model", "model"])           # the first call went through
        self.assertEqual([r["source"] for r in res.requirements["columns"]], ["auto", "auto"])          # and spent it

    def test_stub_statements_cite_every_item_with_code(self):
        d = build_cell_docs(world())["R2/db"]
        self.assertEqual(stub_statements(d)[0]["cites"], [])


class TopLevel(unittest.TestCase):
    def test_a_row_statement_that_is_not_event_driven_is_retried_with_the_problem(self):
        def top(kind, n, data):
            if kind == "rows" and n == 1:
                data[0]["text"] = "The system shall create orders."
            return data
        res, w = run(writer=Writer(top=top))
        self.assertEqual([s for s in w.seen if s[0] == "rows"], [("rows", "", "strong")] * 2)
        self.assertEqual([r["source"] for r in res.requirements["rows"]], ["model", "model"])
        self.assertIn("R1: a row requirement reads 'When <trigger>, the system shall <outcome>'", next(u for u in w.users if u.startswith("Problems")))

    def test_a_row_that_never_gets_a_valid_statement_gets_an_auto_one_from_the_hld(self):
        def top(kind, n, data):
            if kind == "rows":
                data[0]["text"] = "Orders are created."
            if kind == "cols":
                data[1]["statements"] = ["Stores things."]
            return data
        res, w = run(writer=Writer(top=top))
        rows, cols = res.requirements["rows"], res.requirements["columns"]
        self.assertEqual((rows[0]["source"], rows[0]["text"]), ("auto", "When the Create order flow is triggered, the system shall carry it out as described: A customer places an order."))
        self.assertEqual(rows[0]["tier"], "auto")
        self.assertEqual((rows[1]["source"], cols[0]["source"]), ("model", "model"))
        self.assertEqual((cols[1]["source"], cols[1]["statements"]), ("auto", ["The Orders DB shall fulfil its responsibility as described: Stores orders."]))


# ---- the links -------------------------------------------------------------------------------------------------------------------------
class Links(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res, cls.w = run()
        cls.links = cls.res.links

    def test_the_reverse_index_is_the_inverse_of_the_cites(self):
        idx = self.links["item_to_requirements"]
        self.assertEqual(idx[CO], ["R1.C1.1"])
        self.assertEqual(idx[VS], ["R1.C1.2"])
        self.assertEqual(idx[SO], ["R1.C2.1"])
        self.assertEqual(idx[RO], ["R2.C1.1"])
        self.assertNotIn(SL, idx)                                                          # cited by nobody
        fwd = self.links["requirement_to_items"]
        for rid, cites in fwd.items():
            for c in cites:
                self.assertIn(rid, idx[c["id"]])
        for item, rids in idx.items():
            for rid in rids:
                self.assertTrue(any(c["id"] == item or c["block"] == item for c in fwd[rid]))

    def test_a_block_id_lists_the_requirements_citing_one_of_its_slices(self):
        reqs = [{"id": "R1.C1.1", "cites": [{"id": "b#1", "block": "b"}]}, {"id": "R1.C2.1", "cites": [{"id": "b#2", "block": "b"}, {"id": "c", "block": "c"}]}]
        self.assertEqual(reverse_index(reqs), {"b": ["R1.C1.1", "R1.C2.1"], "b#1": ["R1.C1.1"], "b#2": ["R1.C2.1"], "c": ["R1.C2.1"]})

    def test_uses_links_follow_edges_to_blocks_homed_in_other_cells(self):
        u = {(x["from_cell"], x["to_cell"]): x for x in self.links["uses"]}
        self.assertEqual(sorted(u), [("R1/api", "R1/db"), ("R2/api", "R1/db")])           # create_order->save_order, refund_order->save_order
        x = u[("R1/api", "R1/db")]
        self.assertEqual((x["text"], x["to_ref"]), ("uses §R1.C2", "§R1.C2"))
        self.assertEqual((x["from_requirements"], x["to_requirements"]), (["R1.C1.1"], ["R1.C2.1"]))
        self.assertEqual(x["calls"], [{"source": CO, "target": SO, "kind": "call", "line": 4}])
        self.assertEqual(u[("R2/api", "R1/db")]["from_requirements"], ["R2.C1.1"])
        # the edge inside a cell (create_order -> validate_stock), the hub and the test edge give no link

    def test_a_sliced_block_uses_only_through_the_slice_holding_the_call(self):
        inp = world()
        s1, s2 = f"{CO}#aaaaaaaa", f"{CO}#bbbbbbbb"
        inp.slices[CO] = {"cells_view": {"R1/api": [{"kind": "expanded", "slice": s1, "start": 1, "end": 3, "context": []}],
                                          "R2/api": [{"kind": "expanded", "slice": s2, "start": 4, "end": 5, "context": []}]}}
        res, _ = run(inp)
        u = {(x["from_cell"], x["to_cell"]) for x in res.links["uses"]}
        self.assertIn(("R2/api", "R1/db"), u)
        self.assertEqual(sum(1 for x in res.links["uses"] if x["from_cell"] == "R1/api"), 0)         # the call on line 4 is in the other slice

    def test_interfaces_are_the_cross_column_edges_with_the_callee_signature(self):
        pairs = self.res.interfaces
        self.assertEqual([(p["from_column"], p["to_column"], p["count"]) for p in pairs], [("C1", "C2", 2)])
        got = {(e["caller"], e["callee"]): e for e in pairs[0]["interfaces"]}
        self.assertEqual(sorted(got), sorted([(CO, SO), (RO, SO)]))
        self.assertEqual(got[(CO, SO)]["callee_signature"], "def save_order(order)")
        self.assertEqual((got[(CO, SO)]["kinds"], got[(CO, SO)]["lines"]), (["call"], [4]))

    def test_hubs_are_interfaces_only_when_asked(self):
        col = {"api": "C1", "db": "C2"}
        inp = world()
        self.assertNotIn(LOG, {e["callee"] for p in interfaces(inp, col, RequirementsConfig()) for e in p["interfaces"]})
        with_hubs = interfaces(inp, col, RequirementsConfig(interfaces_include_hubs=True))
        self.assertIn(LOG, {e["callee"] for p in with_hubs for e in p["interfaces"]})
        self.assertEqual(next(e for p in with_hubs for e in p["interfaces"] if e["callee"] == LOG)["callee_signature"], "def log(msg)")

    def test_tests_reaching_a_cells_blocks_link_to_its_requirements(self):
        t = self.links["tests"]
        self.assertEqual({k: v for k, v in t.items() if v}, {"R1.C1.1": [TC], "R1.C1.2": [TC], "R1.C2.1": [TC]})
        self.assertEqual(t["R2.C1.1"], [])
        self.assertEqual(self.res.coverage["untested_requirements"], ["R2.C1.1"])
        self.assertIn("  no test: R2.C1.1", report_text(self.res.coverage))

    def test_the_test_walk_stops_at_its_depth(self):
        res, _ = run(cfg=RequirementsConfig(test_depth=1))
        t = res.links["tests"]
        self.assertEqual(t["R1.C1.1"], [TC])                                                # create_order is one call from the test
        self.assertEqual(t["R1.C2.1"], [])                                                  # save_order is two
        self.assertEqual(t["R1.C1.2"], [])

    def test_history_lists_the_hunks_and_commits_of_the_cited_blocks(self):
        h = self.links["history"]
        self.assertEqual(h[CO]["hunks"], [{"old_start": 2, "old_lines": 1, "new_start": 2, "new_lines": 2}])
        self.assertEqual(h[VS]["hunks"], [])                                                # hunk lines 2-3 are before validate_stock (7-10)
        self.assertEqual(h[CO]["commits"], [{"sha": "a" * 40, "subject": "add stock check"}])
        self.assertEqual(h[SO]["hunks"][0]["new_start"], 3)
        self.assertEqual(h[RO], {"file": "src/refunds.py", "hunks": [], "commits": []})


# ---- staleness -------------------------------------------------------------------------------------------------------------------------
class Staleness(unittest.TestCase):
    def test_a_requirement_citing_a_block_whose_hash_changed_is_marked_possibly_stale(self):
        res, _ = run()
        old = json.loads(json.dumps(res.requirements))
        files = dict(FILES)
        files["src/orders.py"] = ORDERS.replace("save_order(order)", "save_order(order, audit=True)")
        inp = world()
        inp.text = lambda f: files.get(f)
        now = item_hashes(build_cell_docs(inp))
        flat = [r for c in old["cells"] for r in c["requirements"]]
        self.assertEqual(mark_stale(flat, now), ["R1.C1.1"])
        by = {r["id"]: r for r in flat}
        self.assertEqual((by["R1.C1.1"]["status"], by["R1.C1.1"]["stale_because"]), ("possibly_stale", [CO]))
        self.assertEqual({k: v["status"] for k, v in by.items() if k != "R1.C1.1"}, {"R1.C1.2": "ok", "R1.C2.1": "ok", "R2.C1.1": "ok"})

    def test_an_item_that_is_gone_makes_its_requirements_stale(self):
        res, _ = run()
        flat = [r for c in res.requirements["cells"] for r in c["requirements"]]
        now = item_hashes(build_cell_docs(world()))
        del now[VS]
        self.assertEqual(mark_stale(flat, now), ["R1.C1.2"])

    def test_nothing_is_stale_when_nothing_changed(self):
        res, _ = run()
        flat = [r for c in res.requirements["cells"] for r in c["requirements"]]
        self.assertEqual(mark_stale(flat, item_hashes(build_cell_docs(world()))), [])
        self.assertTrue(all(r["status"] == "ok" for r in flat))

    def test_a_rerun_lists_the_previous_requirements_that_cite_a_changed_hash(self):
        d = tempfile.mkdtemp(prefix="requirements-test-")
        run(out_dir=d)
        files = dict(FILES)
        files["src/db.py"] = DB.replace("session.add(row)", "session.merge(row)")
        inp = world()
        inp.text = lambda f: files.get(f)
        res, _ = run(inp, previous=d)
        self.assertEqual(res.links["stale"][0]["id"], "R1.C2.1")
        self.assertEqual([r["id"] for r in res.links["stale"]], ["R1.C2.1"])
        self.assertEqual(res.links["stale"][0]["status"], "possibly_stale")
        self.assertEqual(res.coverage["stale"], ["R1.C2.1"])
        self.assertTrue(all(r["status"] == "ok" for r in res.cell_requirements()))            # the fresh ones are not stale
        self.assertIn("possibly stale: R1.C2.1", report_text(res.coverage))


# ---- the loader and the git helpers ------------------------------------------------------------------------------------------------------
class Git(unittest.TestCase):
    def test_hunks_and_commits_of_a_block(self):
        repo = tch.Repo()
        try:
            repo.commit("one", {"a.py": "def f():\n    a = 1\n    b = 2\n    return a + b\n\ndef g():\n    return 1\n"})
            repo.commit("tweak f", {"a.py": "def f():\n    a = 10\n    b = 2\n    return a + b\n\ndef g():\n    return 1\n"})
            repo.commit("tweak g", {"a.py": "def f():\n    a = 10\n    b = 2\n    return a + b\n\ndef g():\n    return 2\n"})
            h = hunks_by_file(repo.path, "HEAD~2", "HEAD")
            self.assertEqual([(x["new_start"], x["new_lines"]) for x in h["a.py"]], [(2, 1), (7, 1)])
            self.assertEqual([c["subject"] for c in commits_of(repo.path, "HEAD~2", "HEAD", "a.py", 1, 4)], ["tweak f"])
            self.assertEqual([c["subject"] for c in commits_of(repo.path, "HEAD~2", "HEAD", "a.py", 6, 7)], ["tweak g"])
            self.assertEqual(commits_of(repo.path, "HEAD~2", "HEAD", "nope.py", 1, 2), [])
        finally:
            repo.cleanup()


class Phase20(unittest.TestCase):
    """The loader on a real run: the mapper test world's repo context, with the cells, annotations and HLD written by hand."""

    @classmethod
    def setUpClass(cls):
        cls.w = tm.World()
        cls.changed = "api/v1/orders.py::get_order"
        cls.res = cls.w.run(changed={cls.changed})
        cls.repo = th.setup_repo()["ctx"]
        cls.tmp = Path(tempfile.mkdtemp(prefix="requirements-test-"))
        (cls.tmp / "rows/final_rows").mkdir(parents=True)
        (cls.tmp / "rows/final_rows/rows.json").write_text(json.dumps({"rows": [{"id": "r1", "name": "Orders", "type": "capability", "description": "Order lookups"}]}))
        (cls.tmp / "hld.json").write_text(json.dumps({"rows": [{"id": "r1", "name": "Orders", "type": "capability", "position": 1, "overview": "Orders are read.", "columns": []}],
                                                      "columns": [{"id": "shop", "name": "Shop", "kind": "normal", "responsibility": "Serves orders."}]}))
        (cls.tmp / "cells.json").write_text(json.dumps({"cells": [{"id": "r1/shop", "row": "r1", "column": "shop", "row_name": "Orders", "column_name": "Shop",
                                                                   "blocks": [{"block": cls.changed, "home": True}]}]}))
        (cls.tmp / "changed.json").write_text(json.dumps({"blocks": [{"id": cls.changed, "new_id": cls.changed, "status": "modified"}]}))

    def test_the_loader_reads_the_run(self):
        inp = inputs_from_run(self.tmp, self.tmp, self.repo)
        self.assertEqual([(c.id, c.row_name, c.column_name, c.blocks) for c in inp.cells], [("r1/shop", "Orders", "Shop", ((self.changed, True),))])
        b = inp.blocks[self.changed]
        self.assertEqual((b.status, b.name, b.file), ("changed", "get_order", "api/v1/orders.py"))
        self.assertEqual(inp.rows_info["r1"]["description"], "Order lookups")
        self.assertTrue(inp.text(b.file))
        self.assertTrue(all(isinstance(e, Edge) for e in inp.edges))

    def test_the_whole_phase_on_the_real_inputs(self):
        inp = inputs_from_run(self.tmp, self.tmp, self.repo)
        text = inp.text(inp.blocks[self.changed].file)
        b = inp.blocks[self.changed]
        name = b.name

        def respond(req):
            first = next(m for m in req.messages if m["role"] == "user")["content"]
            if "ROW REQUIREMENTS" in first:
                return Reply(content=json.dumps([{"row": "r1", "text": "When an order is read, the system shall return it."}]))
            if "COLUMN RESPONSIBILITIES" in first:
                return Reply(content=json.dumps([{"column": "shop", "statements": ["The Shop shall serve orders."]}]))
            return Reply(content=json.dumps(good_cell(first)))
        llm = MockLLM(responder=respond, cfg=th.CFG)
        res = asyncio.run(run_requirements(llm, inp, RequirementsConfig(), out_dir=self.tmp))
        self.assertTrue(text)
        (r,) = res.cell_requirements()
        self.assertEqual((r["id"], r["cites"][0]["id"], r["status"]), ("R1.C1.1", self.changed, "ok"))
        self.assertIn(name, r["text"])
        self.assertEqual(json.loads((self.tmp / "links.json").read_text())["item_to_requirements"][self.changed], ["R1.C1.1"])


if __name__ == "__main__":
    unittest.main()
