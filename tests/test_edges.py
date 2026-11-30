"""Phase 7: edges between blocks (edges/), on top of the Phase 6 tables and the adapter."""
from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import edges.build as build_mod  # noqa: E402
from adapter.schema import EDGE_KINDS, STATUSES  # noqa: E402
from edges import EdgeConfig, build_edges, compute_line  # noqa: E402
from symbols import RepoSnapshot, SymbolIndex  # noqa: E402


def L(text: str, needle: str, nth: int = 1) -> int:
    """1-based line of the nth line containing `needle`."""
    hits = [i for i, ln in enumerate(text.splitlines(), 1) if needle in ln]
    return hits[nth - 1]


MODELS = '''class Base:
    def save(self):
        return 1


class Account(Base):
    def __init__(self):
        self.balance = 0

    def deposit(self, n):
        self.balance += n
        return self.balance

    def show(self):
        return self.balance


def make():
    return Account()
'''

SERVICE = '''import requests
from fastapi import APIRouter
from pkg.models import Account, make

COUNT = 0
router = APIRouter()


def helper():
    return 1


def run(acct: Account, other):
    a = Account()
    a.deposit(1)
    other.deposit(2)
    make()
    helper()
    requests.get("http://x")
    router.get("/")
    return acct


def bump():
    global COUNT
    COUNT += 1


def read():
    return COUNT
'''

SAVINGS = '''import requests
from pkg.models import Account


class Savings(Account):
    pass


class Sess(requests.Session):
    pass


class Gone(Missing):
    pass
'''

AMBIG_A = "def process():\n    return 1\n"
AMBIG_B = "def process():\n    return 2\n"
AMBIG_USER = "def go():\n    process()\n"

STORE_TS = '''export interface IStore { get(): number }
export class Store implements IStore { get() { return 1 } }
'''

APP_TS = '''import { Store, IStore } from "./store";
import { Component } from "react";
export class Local implements IStore {
  n = 0;
  load(): number { const t = new Store(); return t.get(); }
  bump() { this.n = 1; }
  peek() { return this.n; }
}
export class View extends Component implements Missing {}
export function f(s: Store): Store { return s; }
let counter = 0;
export function inc() { counter += 1; }
export function cur() { return counter; }
'''

FILES = {
    "pkg/__init__.py": "",
    "pkg/models.py": MODELS,
    "pkg/service.py": SERVICE,
    "pkg/savings.py": SAVINGS,
    "amb/a.py": AMBIG_A,
    "amb/b.py": AMBIG_B,
    "amb/user.py": AMBIG_USER,
    "src/store.ts": STORE_TS,
    "src/app.ts": APP_TS,
}


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ix = SymbolIndex.build(RepoSnapshot.from_files(FILES))
        cls.g = build_edges(cls.ix)

    def find(self, source: str, kind: str, **kw):
        """Edges from `source` of `kind` whose fields equal kw."""
        return [e for e in self.g.edges if e.source == source and e.kind == kind
                and all(getattr(e, k) == v for k, v in kw.items())]

    def one(self, source: str, kind: str, **kw):
        got = self.find(source, kind, **kw)
        self.assertEqual(len(got), 1, f"{source} {kind} {kw}: {got}")
        return got[0]


class Calls(Base):
    def test_same_file_call(self):
        e = self.one("pkg/service.py::run", "call", target_block="pkg/service.py::helper")
        self.assertEqual((e.status, e.line), ("known", L(SERVICE, "helper()", 2)))

    def test_imported_call(self):
        e = self.one("pkg/service.py::run", "call", target_block="pkg/models.py::make")
        self.assertEqual((e.status, e.line), ("known", L(SERVICE, "make()")))

    def test_method_call_via_receiver_type(self):
        # `a = Account()` gives `a` the type Account
        e = self.one("pkg/service.py::run", "call", target_block="pkg/models.py::Account.deposit")
        self.assertEqual((e.status, e.line), ("known", L(SERVICE, "a.deposit(1)")))

    def test_method_call_on_unknown_receiver_is_unknown_not_guessed(self):
        e = self.one("pkg/service.py::run", "call", target_name="deposit", receiver="other")
        self.assertEqual((e.status, e.target_block, e.candidates, e.line),
                         ("unknown", None, (), L(SERVICE, "other.deposit(2)")))

    def test_ambiguous_name_never_picks_one(self):
        e = self.one("amb/user.py::go", "call", target_name="process")
        self.assertEqual((e.status, e.target_block, e.line), ("ambiguous", None, 2))
        self.assertEqual(e.candidates, ("amb/a.py::process", "amb/b.py::process"))

    def test_call_into_external_library(self):
        e = self.one("pkg/service.py::run", "call", target_external="requests.get")
        self.assertEqual((e.status, e.target_block, e.line), ("external", None, L(SERVICE, "requests.get")))

    def test_call_on_a_variable_made_from_an_external_name(self):
        e = self.one("pkg/service.py::run", "call", target_external="fastapi.APIRouter.get")
        self.assertEqual((e.status, e.line), ("external", L(SERVICE, "router.get")))

    def test_module_level_call_belongs_to_the_file_block(self):
        e = self.one("pkg/service.py::", "call", target_external="fastapi.APIRouter")
        self.assertEqual((e.status, e.line), ("external", L(SERVICE, "router = APIRouter()")))

    def test_ts_constructed_receiver(self):
        e = self.one("src/app.ts::Local.load", "call", target_block="src/store.ts::Store.get")
        self.assertEqual((e.status, e.line), ("known", L(APP_TS, "t.get()")))


class Imports(Base):
    def test_internal_import_is_known(self):
        e = self.one("pkg/service.py::", "import", target_block="pkg/models.py::make")
        self.assertEqual((e.status, e.line), ("known", L(SERVICE, "from pkg.models")))

    def test_external_import_keeps_the_real_specifier(self):
        e = self.one("pkg/service.py::", "import", target_external="requests")
        self.assertEqual((e.status, e.line), ("external", 1))
        self.assertTrue(self.find("src/app.ts::", "import", target_external="react"))     # not Graphify's "ref_react"


class Heritage(Base):
    def test_inheritance_known_across_files(self):
        e = self.one("pkg/savings.py::Savings", "inheritance")
        self.assertEqual((e.status, e.target_block, e.line), ("known", "pkg/models.py::Account", L(SAVINGS, "class Savings")))

    def test_inheritance_same_file(self):
        e = self.one("pkg/models.py::Account", "inheritance")
        self.assertEqual((e.status, e.target_block, e.line), ("known", "pkg/models.py::Base", L(MODELS, "class Account")))

    def test_inheritance_from_external_dotted_base(self):
        e = self.one("pkg/savings.py::Sess", "inheritance")
        self.assertEqual((e.status, e.target_external, e.line), ("external", "requests.Session", L(SAVINGS, "class Sess")))

    def test_inheritance_from_unresolvable_base_is_unknown(self):
        e = self.one("pkg/savings.py::Gone", "inheritance")
        self.assertEqual((e.status, e.target_block, e.target_external, e.target_name), ("unknown", None, None, "Missing"))

    def test_interface_implementation(self):
        e = self.one("src/app.ts::Local", "implements")
        self.assertEqual((e.status, e.target_block, e.line), ("known", "src/store.ts::IStore", L(APP_TS, "class Local")))
        e = self.one("src/store.ts::Store", "implements")
        self.assertEqual((e.status, e.target_block), ("known", "src/store.ts::IStore"))

    def test_external_base_and_unresolvable_interface_in_ts(self):
        e = self.one("src/app.ts::View", "inheritance")
        self.assertEqual((e.status, e.target_external), ("external", "react.Component"))
        e = self.one("src/app.ts::View", "implements")
        self.assertEqual((e.status, e.target_block, e.target_name), ("unknown", None, "Missing"))


class TypeRefs(Base):
    def test_type_annotation_reference(self):
        e = self.one("pkg/service.py::run", "type_ref", target_block="pkg/models.py::Account")
        self.assertEqual((e.status, e.line), ("known", L(SERVICE, "def run")))

    def test_ts_type_annotation_reference(self):
        e = self.one("src/app.ts::f", "type_ref", target_block="src/store.ts::Store")
        self.assertEqual((e.status, e.line), ("known", L(APP_TS, "export function f")))


class SharedState(Base):
    def test_instance_attribute_written_in_one_method_read_in_another(self):
        key = "attr:pkg/models.py::Account.balance"
        e = self.one("pkg/models.py::Account.__init__", "shared_state", target_block="pkg/models.py::Account.show")
        self.assertEqual((e.status, e.state_key, e.line, e.target_line),
                         ("known", key, L(MODELS, "self.balance = 0"), L(MODELS, "return self.balance", 2)))
        # deposit both writes (+=) and reads, so it is a writer to show and a reader of __init__'s write
        e = self.one("pkg/models.py::Account.deposit", "shared_state", target_block="pkg/models.py::Account.show")
        self.assertEqual((e.line, e.target_line), (L(MODELS, "self.balance += n"), L(MODELS, "return self.balance", 2)))
        e = self.one("pkg/models.py::Account.__init__", "shared_state", target_block="pkg/models.py::Account.deposit")
        self.assertEqual(e.target_line, L(MODELS, "self.balance += n"))
        # never from a reader to a writer, never a block to itself
        self.assertFalse(self.find("pkg/models.py::Account.show", "shared_state"))
        self.assertFalse([e for e in self.g.edges if e.kind == "shared_state" and e.source == e.target_block])

    def test_writes_and_reads_are_recorded_separately(self):
        key = "attr:pkg/models.py::Account.balance"
        mine = sorted((a.mode, a.block.rsplit(".", 1)[-1], a.line) for a in self.g.accesses if a.key == key)
        self.assertEqual(mine, sorted([
            ("write", "__init__", L(MODELS, "self.balance = 0")),
            ("write", "deposit", L(MODELS, "self.balance += n")),
            ("read", "deposit", L(MODELS, "self.balance += n")),
            ("read", "deposit", L(MODELS, "return self.balance")),
            ("read", "show", L(MODELS, "return self.balance", 2)),
        ]))

    def test_method_calls_are_not_state(self):
        keys = {a.key for a in self.g.accesses}
        self.assertFalse([k for k in keys if k.endswith(".save") or k.endswith(".deposit")])

    def test_module_global_written_and_read_across_functions(self):
        key = "global:pkg/service.py:COUNT"
        e = self.one("pkg/service.py::bump", "shared_state", target_block="pkg/service.py::read")
        self.assertEqual((e.status, e.state_key, e.line, e.target_line),
                         ("known", key, L(SERVICE, "COUNT += 1"), L(SERVICE, "return COUNT")))
        # the module-level initialisation is a write by the file-level block
        e = self.one("pkg/service.py::", "shared_state", target_block="pkg/service.py::read")
        self.assertEqual(e.line, L(SERVICE, "COUNT = 0"))

    def test_module_level_writes_can_be_switched_off(self):
        g = build_edges(self.ix, EdgeConfig(module_level_writes=False))
        self.assertFalse([e for e in g.edges if e.kind == "shared_state" and e.source == "pkg/service.py::"])
        self.assertTrue([e for e in g.edges if e.kind == "shared_state" and e.source == "pkg/service.py::bump"])

    def test_ts_this_attribute_and_module_variable(self):
        e = self.one("src/app.ts::Local.bump", "shared_state", target_block="src/app.ts::Local.peek")
        self.assertEqual((e.state_key, e.line, e.target_line),
                         ("attr:src/app.ts::Local.n", L(APP_TS, "this.n = 1"), L(APP_TS, "return this.n")))
        e = self.one("src/app.ts::inc", "shared_state", target_block="src/app.ts::cur")
        self.assertEqual((e.state_key, e.line, e.target_line),
                         ("global:src/app.ts:counter", L(APP_TS, "counter += 1"), L(APP_TS, "return counter")))

    def test_a_local_that_shadows_a_global_is_not_a_read(self):
        files = {"m.py": "LIMIT = 1\n\n\ndef a():\n    LIMIT = 5\n    return LIMIT\n\n\ndef b():\n    return LIMIT\n"}
        g = build_edges(SymbolIndex.build(RepoSnapshot.from_files(files)))
        reads = {a.block for a in g.accesses if a.mode == "read"}
        self.assertEqual(reads, {"m.py::b"})


class Shape(Base):
    def test_every_edge_has_source_target_kind_status_and_line(self):
        block_ids = {b["id"] for r in self.ix.records.values() for b in r.blocks}
        for e in self.g.edges:
            self.assertIn(e.source, block_ids, e)
            self.assertIn(e.kind, EDGE_KINDS, e)
            self.assertIn(e.status, STATUSES, e)
            self.assertIsInstance(e.line, int, e)
            self.assertTrue(e.target_block or e.target_external or e.target_name, e)
            if e.status == "known":
                self.assertIn(e.target_block, block_ids, e)
            if e.status == "external":
                self.assertTrue(e.target_external and not e.target_block, e)
            if e.status in ("unknown", "ambiguous"):
                self.assertTrue(e.target_block is None and e.target_name, e)
            if e.status == "ambiguous":
                self.assertGreater(len(e.candidates), 1, e)

    def test_kinds_present(self):
        self.assertEqual({e.kind for e in self.g.edges}, set(EDGE_KINDS) - {"indirect_call"})

    def test_containment_covers_every_block(self):
        contained = {e.target_block for e in self.g.edges if e.kind == "containment"}
        for r in self.ix.records.values():
            for b in r.blocks:
                if b["kind"] != "file":
                    self.assertIn(b["id"], contained, b["id"])
        e = self.one("pkg/models.py::Account", "containment", target_block="pkg/models.py::Account.deposit")
        self.assertEqual((e.status, e.line), ("known", L(MODELS, "def deposit")))

    def test_deterministic(self):
        again = build_edges(SymbolIndex.build(RepoSnapshot.from_files(FILES)))
        self.assertEqual(again.edges, self.g.edges)

    def test_nested_function_edges_belong_to_the_nested_block(self):
        src = "def helper():\n    return 1\n\n\ndef outer():\n    def inner():\n        return helper()\n    return inner\n"
        g = build_edges(SymbolIndex.build(RepoSnapshot.from_files({"n.py": src})))
        calls = [e for e in g.edges if e.kind == "call"]
        self.assertEqual([(e.source.split("::")[1], e.target_block, e.line) for e in calls],
                         [(calls[0].source.split("::")[1], "n.py::helper", 7)])
        self.assertTrue(calls[0].source.endswith("inner"), calls[0].source)

    def test_missing_lines_are_computed_not_omitted(self):
        real = build_mod.adapt

        def no_lines(result):
            out = real(result)
            out.edges = [dataclasses.replace(e, line=None) if e.kind in ("call", "import", "type_ref") else e
                         for e in out.edges]
            return out
        build_mod.adapt = no_lines
        self.addCleanup(setattr, build_mod, "adapt", real)
        g = build_edges(self.ix)
        e = next(e for e in g.edges if e.source == "pkg/service.py::run" and e.target_block == "pkg/service.py::helper")
        self.assertEqual(e.line, L(SERVICE, "helper()", 2))
        e = next(e for e in g.edges if e.source == "pkg/service.py::" and e.target_block == "pkg/models.py::make")
        self.assertEqual(e.line, L(SERVICE, "from pkg.models"))
        self.assertTrue(all(isinstance(e.line, int) for e in g.edges))
        self.assertTrue(any("computed line" in d for d in g.diagnostics))

    def test_compute_line(self):
        lines = ["a", "x = foo()", "b", "foo()"]
        self.assertEqual(compute_line(lines, 3, 4, "foo"), 4)
        self.assertEqual(compute_line(lines, 1, 4, "foo"), 2)
        self.assertEqual(compute_line(lines, 3, 3, "foo"), 3)          # not found: the block's first line


class Strength(Base):
    def test_known_edges_score_their_kind_weight_everything_else_zero(self):
        w = self.g.cfg.weights
        e = self.one("pkg/service.py::run", "call", target_block="pkg/service.py::helper")
        self.assertEqual(self.g.strength(e), w["call"])
        for status_kind in (("call", "unknown"), ("call", "ambiguous"), ("call", "external")):
            e = next(x for x in self.g.edges if (x.kind, x.status) == status_kind)
            self.assertEqual(self.g.strength(e), 0.0)

    def test_default_kind_order(self):
        w = self.g.cfg.weights
        self.assertGreater(w["call"], max(w["type_ref"], w["inheritance"], w["implements"]))
        self.assertGreater(min(w["type_ref"], w["inheritance"], w["implements"]), w["shared_state"])
        self.assertGreater(w["shared_state"], w["import"])

    def test_weights_are_configurable(self):
        cfg = EdgeConfig(weights={**EdgeConfig().weights, "call": 5.0})
        g = build_edges(self.ix, cfg)
        e = next(e for e in g.edges if e.source == "pkg/service.py::run" and e.target_block == "pkg/service.py::helper")
        self.assertEqual(g.strength(e), 5.0)

    def test_edge_queries(self):
        out = self.g.outgoing("pkg/service.py::run", kinds=("call",))
        self.assertTrue(out and all(e.kind == "call" for e in out))
        inc = self.g.incoming("pkg/service.py::helper", kinds=("call",))
        self.assertEqual([e.source for e in inc], ["pkg/service.py::run"])


if __name__ == "__main__":
    unittest.main()
