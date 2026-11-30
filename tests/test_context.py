"""Phase 8: one-degree context blocks (context/), on the Phase 5 test repo.

The repo is the one from tests/test_changes.py (same base/feature texts, so the same changed blocks) plus a small
`app/` package whose call graph is written out below, so the expected context and its order can be derived by hand.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_changes as t5  # noqa: E402
from changes import Config, compute_changed_blocks  # noqa: E402
from changes import gitio  # noqa: E402
from context import ContextConfig, RipgrepSearcher, find_context  # noqa: E402
from edges import EdgeConfig, build_edges  # noqa: E402
from symbols import IndexConfig, RepoSnapshot, SymbolIndex  # noqa: E402
from symbols.resolve import SKIP_DIRS  # noqa: E402

# ---- the app/ package: base texts -------------------------------------------------------------------------------
CONFIG = "class Config:\n    def __init__(self):\n        self.rate = 0.2\n"
TAX = "def tax_for(amount):\n    return amount * 0.2\n"
ROUNDING = "def round_money(value):\n    return round(value, 2)\n"
PRICING = '''import requests
from app.config import Config
from app.rounding import round_money
from app.tax import tax_for

RATE = 0.2
LAST_TOTAL = 0


def sum_items(items):
    return sum(i.price for i in items)


def total_price(items, cfg: Config):
    global LAST_TOTAL
    subtotal = sum_items(items)
    tax = tax_for(subtotal) * RATE
    requests.get("http://audit")
    mystery(subtotal)
    LAST_TOTAL = round_money(subtotal + tax)
    return LAST_TOTAL


def last_total():
    return LAST_TOTAL
'''
CART = "from app.pricing import total_price\n\n\ndef checkout(cart):\n    return total_price(cart.items, None)\n"
INVOICE = '''from app.pricing import total_price


def make_invoice(order):
    first = total_price(order.items, None)
    second = total_price(order.extra, None)
    return first + second
'''
REPORTS = '''from app.pricing import total_price


class Report:
    def run(self, items):
        return total_price(items, None)
'''
ADMIN = "def purge_cache(store):\n    store.clear()\n\n\ndef orphan():\n    return 1\n"
NIGHTLY = "from app.admin import purge_cache\n\n\ndef main(store):\n    purge_cache(store)\n"
CHECKOUT = "from py.calc import Cart\n\n\ndef place(item):\n    cart = Cart()\n    cart.add(item)\n    return cart\n"

# ---- feature-commit versions of the files the PR touches ---------------------------------------------------------
PRICING_HEAD = PRICING.replace("tax = tax_for(subtotal) * RATE", "tax = tax_for(subtotal) * RATE * 1.0")
REPORTS_HEAD = REPORTS.replace("return total_price(items, None)", "return total_price(items, None) + 0")
ADMIN_HEAD = ADMIN.replace("store.clear()", "store.clear()\n    return True").replace("return 1", "return 2")

BASE = {
    **{"py/calc.py": t5.BASE_CALC, "py/span.py": t5.BASE_SPAN, "py/moved_from.py": t5.BASE_MOVED_FROM,
       "py/util.py": t5.BASE_UTIL, "py/imports_only.py": t5.BASE_IMPORTS, "ts/over.ts": t5.BASE_OVER,
       "ts/svc.ts": t5.BASE_SVC, "docs/guide.md": t5.BASE_GUIDE, "proto/api_pb2.py": t5.BASE_PB2,
       "tools/stub.py": t5.BASE_STUB, "tools/schema.py": t5.BASE_SCHEMA, "dist/bundle.js": t5.BASE_BUNDLE,
       "config/app.json": t5.BASE_JSON, "lib/main.go": t5.BASE_GO,
       ".gitattributes": "tools/schema.py linguist-generated\n"},
    "py/__init__.py": "", "py/checkout.py": CHECKOUT,
    "app/__init__.py": "", "app/config.py": CONFIG, "app/tax.py": TAX, "app/rounding.py": ROUNDING,
    "app/pricing.py": PRICING, "app/cart.py": CART, "app/invoice.py": INVOICE, "app/reports.py": REPORTS,
    "app/admin.py": ADMIN, "scripts/nightly.py": NIGHTLY,
}
FEATURE = {
    "py/calc.py": t5.HEAD_CALC, "py/span.py": t5.HEAD_SPAN, "py/moved_from.py": t5.HEAD_MOVED_FROM,
    "py/util.py": t5.HEAD_UTIL, "py/imports_only.py": t5.HEAD_IMPORTS, "ts/over.ts": t5.HEAD_OVER,
    "ts/svc.ts": t5.HEAD_SVC, "docs/guide.md": t5.HEAD_GUIDE, "proto/api_pb2.py": t5.HEAD_PB2,
    "tools/stub.py": t5.HEAD_STUB, "tools/schema.py": t5.HEAD_SCHEMA, "dist/bundle.js": t5.HEAD_BUNDLE,
    "config/app.json": t5.HEAD_JSON, "lib/main.go": t5.HEAD_GO,
    "app/pricing.py": PRICING_HEAD, "app/reports.py": REPORTS_HEAD, "app/admin.py": ADMIN_HEAD,
}

TOTAL = "app/pricing.py::total_price"
RUN = "app/reports.py::Report.run"
PURGE = "app/admin.py::purge_cache"
ORPHAN = "app/admin.py::orphan"
ADD = "py/calc.py::Cart.add"


_FIXTURE: dict = {}


def tearDownModule():
    if _FIXTURE:
        _FIXTURE["repo"].cleanup()


class Scenario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _FIXTURE:                                   # one repo, one index, one edge set for every test
            r = t5.Repo()
            r.commit("base", BASE)
            r.git("checkout", "-q", "-b", "feature")
            r.commit("feature", FEATURE)
            snap = RepoSnapshot.from_git(r.path, gitio.resolve_revs(r.path, "main"))
            # `scripts/` is left out of the index: the only place the ripgrep fallback can find a caller
            index = SymbolIndex.build(snap, cfg=IndexConfig(exclude_dirs=(*SKIP_DIRS, "scripts")))
            _FIXTURE.update(repo=r, snap=snap, index=index, graph=build_edges(index),
                            changes=compute_changed_blocks(r.path, Config(target_branch="main")))
        cls.repo, cls.snap, cls.index = _FIXTURE["repo"], _FIXTURE["snap"], _FIXTURE["index"]
        cls.graph, cls.changes = _FIXTURE["graph"], _FIXTURE["changes"]

    def run_context(self, **kw):
        searcher = RipgrepSearcher(self.snap, self.repo.path)
        res = find_context(self.changes.blocks, self.index, self.graph, kw.pop("cfg", None), searcher=searcher, **kw)
        return res, searcher

    @staticmethod
    def rows(bc):
        return [(c.block_id, c.direction, c.edge_kind, c.strength, c.edge_count) for c in bc.context]


class Changed(Scenario):
    def test_the_changed_blocks_this_repo_produces(self):
        ids = {b.id: b.status for b in self.changes.blocks}
        for want in (TOTAL, RUN, PURGE, ORPHAN, ADD):
            self.assertEqual(ids[want], "modified", want)
        # nothing else under app/ or scripts/: the callers and callees below are undiffed
        self.assertEqual({b.file for b in self.changes.blocks if b.file.startswith(("app/", "scripts/"))},
                         {"app/pricing.py", "app/reports.py", "app/admin.py"})


class Ranking(Scenario):
    def test_modified_function_with_several_callers_and_callees(self):
        res, _ = self.run_context()
        bc = res.of(TOTAL)
        self.assertEqual(bc.block_id, TOTAL)
        self.assertEqual(self.rows(bc), [
            # calls (1.0); ties broken by how many edges join the two blocks, then by id
            ("app/invoice.py::make_invoice", "incoming", "call", 1.0, 2),      # calls total_price twice
            ("app/cart.py::checkout", "incoming", "call", 1.0, 1),
            ("app/pricing.py::sum_items", "outgoing", "call", 1.0, 1),
            ("app/rounding.py::round_money", "outgoing", "call", 1.0, 1),
            ("app/tax.py::tax_for", "outgoing", "call", 1.0, 1),
            # type reference (0.6): the `cfg: Config` annotation
            ("app/config.py::Config", "outgoing", "type_ref", 0.6, 1),
            # shared state (0.4): the module-level writes of RATE and LAST_TOTAL, and the reader of LAST_TOTAL
            ("app/pricing.py::", "incoming", "shared_state", 0.4, 2),
            ("app/pricing.py::last_total", "outgoing", "shared_state", 0.4, 1),
        ])
        self.assertEqual((bc.total, bc.truncated, bc.hubs_skipped, bc.fallback), (8, 0, 0, None))

    def test_edge_lines_point_at_the_reference(self):
        bc = self.run_context()[0].of(TOTAL)
        line = {c.block_id: c.line for c in bc.context}
        calls = lambda needle, n=1: [i for i, ln in enumerate(PRICING_HEAD.splitlines(), 1) if needle in ln][n - 1]
        self.assertEqual(line["app/pricing.py::sum_items"], calls("sum_items(items)", 2))      # in total_price
        self.assertEqual(line["app/tax.py::tax_for"], calls("tax_for(subtotal)"))
        self.assertEqual(line["app/cart.py::checkout"], 5)                                      # in checkout
        self.assertEqual(line["app/invoice.py::make_invoice"], 5)

    def test_only_known_edges_count(self):
        bc = self.run_context()[0].of(TOTAL)
        got = {c.block_id for c in bc.context}
        # `requests.get` (external), `mystery()` (unknown) and the unresolved receiver never become context
        self.assertFalse([b for b in got if "mystery" in b or "requests" in b])
        self.assertEqual({e.status for c in bc.context for e in c.edges}, {"known"})
        self.assertTrue(all(c.strength > 0 for c in bc.context))

    def test_context_blocks_are_undiffed(self):
        res, _ = self.run_context()
        changed = {b.id for b in self.changes.blocks}
        for bc in res.blocks:
            self.assertFalse({c.block_id for c in bc.context} & changed, bc.changed_id)
        # Report.run is a caller of total_price, but it is part of the diff
        self.assertNotIn(RUN, {c.block_id for c in res.of(TOTAL).context})
        self.assertEqual(res.of(RUN).context, [])            # its only neighbour, total_price, is diffed too

    def test_import_edges_never_make_a_whole_file_context(self):
        for bc in self.run_context()[0].blocks:
            for c in bc.context:
                self.assertFalse(c.block_kind == "file" and c.edge_kind == "import", (bc.changed_id, c))

    def test_one_hop_only(self):
        bc = self.run_context()[0].of(TOTAL)
        # checkout's own callers / Config's members are two hops away
        self.assertFalse({c.block_id for c in bc.context} & {"app/config.py::Config.__init__"})

    def test_phase5_repo_methods(self):
        res, _ = self.run_context()
        # Cart.add: called through a typed receiver from py/checkout.py; reads self.items, which __init__ writes.
        # Nothing known goes out of it (`ValueError` is a builtin, `self.items.append` an unresolved receiver).
        self.assertEqual(self.rows(res.of(ADD)), [
            ("py/checkout.py::place", "incoming", "call", 1.0, 1),
            ("py/calc.py::Cart.__init__", "incoming", "shared_state", 0.4, 1),
        ])
        # Cart.names (the lambda change): the same attribute, nothing else
        self.assertEqual(self.rows(res.of("py/calc.py::Cart.names")),
                         [("py/calc.py::Cart.__init__", "incoming", "shared_state", 0.4, 1)])

    def test_deleted_and_non_code_blocks_have_no_context_and_say_why(self):
        res, _ = self.run_context()
        bc = res.of("py/calc.py::LegacyExporter")
        self.assertEqual((bc.block_id, bc.context), (None, []))
        self.assertIn("deleted", bc.note)
        bc = res.of("docs/guide.md::Guide/Usage")
        self.assertEqual((bc.block_id, bc.context), (None, []))
        self.assertIn("not an indexed block", bc.note)
        self.assertEqual(len(res.blocks), len(self.changes.blocks))

    def test_strength_uses_the_configured_weights(self):
        weights = {**EdgeConfig().weights, "call": 3.0, "shared_state": 0.9}
        graph = build_edges(self.index, EdgeConfig(weights=weights))
        res = find_context(self.changes.blocks, self.index, graph, searcher=RipgrepSearcher(self.snap, self.repo.path))
        got = {(c.block_id, c.strength) for c in res.of(TOTAL).context}
        self.assertIn(("app/cart.py::checkout", 3.0), got)
        # shared state (0.9) now outranks the type reference (0.6)
        order = [c.edge_kind for c in res.of(TOTAL).context]
        self.assertLess(order.index("shared_state"), order.index("type_ref"))


class Limit(Scenario):
    def test_default_limit_is_ten(self):
        self.assertEqual(ContextConfig().limit, 10)
        self.assertEqual(ContextConfig().max_fallback_files, 50)

    def test_cutoff_keeps_the_top_ranked(self):
        full = self.run_context()[0].of(TOTAL)
        cut = self.run_context(cfg=ContextConfig(limit=3))[0].of(TOTAL)
        self.assertEqual([c.block_id for c in cut.context], [c.block_id for c in full.context[:3]])
        self.assertEqual([c.block_id for c in cut.context],
                         ["app/invoice.py::make_invoice", "app/cart.py::checkout", "app/pricing.py::sum_items"])
        self.assertEqual((cut.total, cut.truncated), (8, 5))

    def test_limit_is_per_changed_block(self):
        res = self.run_context(cfg=ContextConfig(limit=1))[0]
        self.assertEqual(len(res.of(TOTAL).context), 1)
        self.assertEqual(len(res.of(ADD).context), 1)          # a different block, its own limit

    def test_limit_zero_keeps_nothing_but_counts(self):
        bc = self.run_context(cfg=ContextConfig(limit=0))[0].of(TOTAL)
        self.assertEqual((bc.context, bc.total, bc.truncated), ([], 8, 8))


class Hubs(Scenario):
    def test_hub_hook_is_a_no_op_by_default_and_filters_when_given(self):
        res, _ = self.run_context()
        self.assertTrue(all(b.hubs_skipped == 0 for b in res.blocks))
        res, _ = self.run_context(is_hub=lambda b: b == "app/cart.py::checkout")
        bc = res.of(TOTAL)
        self.assertNotIn("app/cart.py::checkout", [c.block_id for c in bc.context])
        self.assertEqual((bc.hubs_skipped, bc.total), (1, 7))


class RipgrepFallback(Scenario):
    def mention_less(self):
        """Names of the changed blocks (those that exist at HEAD in the index) that nothing in the index mentions."""
        meta = {b["id"]: b for rec in self.index.records.values() for b in rec.blocks}
        out = set()
        for cb in self.changes.blocks:
            b = meta.get(cb.new_id or cb.id) if cb.status != "deleted" else None
            if b and b["name"] and b["name"] not in self.index.mentions:
                out.add(b["name"])
        return out

    def test_fires_only_for_names_missing_from_the_index(self):
        res, searcher = self.run_context()
        self.assertEqual(set(searcher.calls), self.mention_less())
        self.assertEqual(sorted(searcher.calls), sorted(set(searcher.calls)))      # once per name
        self.assertEqual(res.searched, searcher.calls)
        # these names are mentioned somewhere in the index: no search
        for name in ("total_price", "add", "sum_items"):
            self.assertIn(name, self.index.mentions)
            self.assertNotIn(name, searcher.calls)
        # these are not mentioned anywhere: searched
        for name in ("purge_cache", "orphan", "run"):
            self.assertNotIn(name, self.index.mentions)
            self.assertIn(name, searcher.calls)

    def test_no_search_at_all_when_every_name_is_in_the_index(self):
        only = [b for b in self.changes.blocks if b.id in (TOTAL, ADD)]
        searcher = RipgrepSearcher(self.snap, self.repo.path)
        find_context(only, self.index, self.graph, searcher=searcher)
        self.assertEqual(searcher.calls, [])

    def test_finds_a_caller_in_a_file_the_index_never_parsed(self):
        res, _ = self.run_context()
        self.assertNotIn("scripts/nightly.py", self.index.records)
        bc = res.of(PURGE)
        self.assertEqual(self.rows(bc), [("scripts/nightly.py::main", "incoming", "call", 1.0, 1)])
        c = bc.context[0]
        self.assertEqual((c.via, c.line, c.file, c.edges[0].status), ("ripgrep", 5, "scripts/nightly.py", "known"))
        self.assertEqual(bc.fallback, "ripgrep: 1 unindexed file(s) mention 'purge_cache'")
        self.assertNotIn("scripts/nightly.py", self.index.records)       # the caller's index is not mutated

    def test_a_searched_name_with_no_callers_gives_an_empty_context(self):
        bc = self.run_context()[0].of(ORPHAN)
        self.assertEqual((bc.context, bc.fallback), ([], "ripgrep: no unindexed file mentions 'orphan'"))

    def test_edges_path_blocks_are_not_marked_ripgrep(self):
        res, _ = self.run_context()
        self.assertEqual({c.via for c in res.of(TOTAL).context}, {"edges"})
        self.assertIsNone(res.of(TOTAL).fallback)

    def test_too_many_matched_files_skips_the_parse(self):
        res, searcher = self.run_context(cfg=ContextConfig(max_fallback_files=0))
        bc = res.of(PURGE)
        self.assertEqual(bc.context, [])
        self.assertIn("skipped: 1 unindexed files", bc.fallback)
        self.assertTrue(any("fallback skipped" in d for d in res.diagnostics))
        self.assertIn("purge_cache", searcher.calls)           # it still searched; it just did not parse

    def test_ripgrep_binary_and_the_python_scan_agree(self):
        rg = RipgrepSearcher(self.snap, self.repo.path)
        py = RipgrepSearcher(self.snap, None)
        self.assertEqual(py.backend, "python-scan")
        for name in ("purge_cache", "total_price", "orphan", "no_such_name"):
            self.assertEqual(rg.files_with(name), py.files_with(name), name)
        self.assertIsNotNone(rg.binary, "ripgrep (rg) is not on PATH")
        self.assertEqual(rg.backend, "ripgrep")
        self.assertEqual(py.files_with("purge_cache"), ["app/admin.py", "scripts/nightly.py"])

    def test_searcher_only_returns_files_of_the_snapshot(self):
        Path(self.repo.path, "untracked.py").write_text("purge_cache()\n")
        self.addCleanup(Path(self.repo.path, "untracked.py").unlink)
        self.assertEqual(RipgrepSearcher(self.snap, self.repo.path).files_with("purge_cache"),
                         ["app/admin.py", "scripts/nightly.py"])

    def test_without_a_repo_path_the_snapshot_is_scanned(self):
        res = find_context(self.changes.blocks, self.index, self.graph)          # no repo, no searcher given
        self.assertEqual([c.block_id for c in res.of(PURGE).context], ["scripts/nightly.py::main"])


if __name__ == "__main__":
    unittest.main()
