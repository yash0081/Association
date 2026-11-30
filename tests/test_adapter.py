"""Adapter tests on the Phase 3 fixtures (input = golden Graphify output).

Expected values are written by hand from reading tests/fixtures/*, not copied from adapter output.
Tests named ``test_gap_*`` pin down what Graphify does NOT provide; if one starts failing, a gap closed
and the adapter/schema should be updated, not the test silenced.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import collections
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter import adapt  # noqa: E402
from fixtures_util import GOLDEN, LANGS  # noqa: E402


def load(lang):
    g = json.loads((GOLDEN / f"{lang}.json").read_text())
    return g, adapt(g)


def edge_tuples(res, kind=None):
    return {
        (e.kind, e.status, e.source, e.target_block or e.target_external, e.line)
        for e in res.edges if kind is None or e.kind == kind
    }


EXPECTED_BLOCKS = {
    "python": {
        "models.py::": "file", "models.py::fmt_money": "function", "models.py::Account": "class",
        "models.py::Account.__init__": "method", "models.py::Account.deposit": "method",
        "models.py::Account.describe": "method", "models.py::SavingsAccount": "class",
        "models.py::SavingsAccount.accrue": "method",
        "service.py::": "file", "service.py::open_account": "function",
        "service.py::monthly_report": "function", "service.py::total": "function",
    },
    "javascript": {
        "store.js::": "file", "store.js::clone": "function", "store.js::Store": "class",
        "store.js::Store.constructor": "method", "store.js::Store.subscribe": "method",
        "store.js::Store.set": "method", "store.js::Store.notify": "method",
        "store.js::LoggingStore": "class", "store.js::LoggingStore.set": "method",
        "store.js::createStore": "function",
        "app.js::": "file", "app.js::render": "function", "app.js::boot": "function",
        "app.js::App": "class", "app.js::App.constructor": "method", "app.js::App.increment": "method",
        # `export const plain = new Store(...)` is a module constant, not a block -> file-level block
    },
    "typescript": {
        "repository.ts::": "file", "repository.ts::Entity": "class_like", "repository.ts::newId": "function",
        "repository.ts::Repository": "class_like", "repository.ts::Repository.save": "method",
        "repository.ts::Repository.find": "method", "repository.ts::Repository.all": "method",
        "repository.ts::AuditedRepository": "class_like", "repository.ts::AuditedRepository.save": "method",
        "service.ts::": "file", "service.ts::User": "class_like", "service.ts::UserService": "class_like",
        "service.ts::UserService.create": "method", "service.ts::UserService.rename": "method",
        "service.ts::listNames": "function",
    },
    "tsx": {
        "Button.tsx::": "file", "Button.tsx::ButtonProps": "class_like", "Button.tsx::useToggle": "function",
        "Button.tsx::Button": "function",
        "App.tsx::": "file", "App.tsx::describe": "function", "App.tsx::Panel": "class_like",
        "App.tsx::Panel.render": "method", "App.tsx::App": "function",
    },
}

# (kind, status, source, target, line) for the cross-file / non-containment edges, read off the fixtures
EXPECTED_EDGES = {
    "python": {
        ("import", "external", "models.py::", "math", 4),
        ("import", "known", "service.py::", "models.py::", 2),
        ("import", "known", "service.py::", "models.py::", 3),
        ("import", "known", "service.py::", "models.py::Account", 3),
        ("import", "known", "service.py::", "models.py::SavingsAccount", 3),
        ("import", "known", "service.py::", "models.py::fmt_money", 3),
        ("inheritance", "known", "models.py::SavingsAccount", "models.py::Account", 27),
        ("call", "known", "models.py::Account.describe", "models.py::fmt_money", 24),
        ("call", "known", "models.py::SavingsAccount.accrue", "models.py::Account.deposit", 34),
        ("call", "known", "service.py::monthly_report", "service.py::open_account", 15),
        ("call", "known", "service.py::open_account", "models.py::SavingsAccount", 8),
        ("call", "known", "service.py::total", "models.py::fmt_money", 22),
        ("type_ref", "known", "service.py::open_account", "models.py::Account", 6),
        ("type_ref", "known", "service.py::total", "models.py::Account", 21),
        # Graphify `uses` (INFERRED import->class usage) is a type_ref since Phase 5; two of the three
        # coincide with `references` edges above, this one is new
        ("type_ref", "known", "service.py::open_account", "models.py::SavingsAccount", 8),
    },
    "javascript": {
        ("import", "known", "app.js::", "store.js::", 1),
        ("import", "known", "app.js::", "store.js::Store", 1),
        ("import", "known", "app.js::", "store.js::LoggingStore", 1),
        ("import", "known", "app.js::", "store.js::createStore", 1),
        ("import", "known", "app.js::", "store.js::clone", 1),
        ("inheritance", "known", "store.js::LoggingStore", "store.js::Store", 27),
        ("call", "known", "app.js::boot", "store.js::createStore", 8),
        ("call", "known", "app.js::boot", "store.js::clone", 11),
        ("call", "known", "app.js::App.constructor", "store.js::LoggingStore", 16),
        ("call", "known", "app.js::App.increment", "app.js::render", 21),
        ("call", "known", "app.js::App.increment", "store.js::LoggingStore.set", 20),  # INFERRED
        ("call", "known", "store.js::Store.constructor", "store.js::clone", 8),
        ("call", "known", "store.js::Store.set", "store.js::clone", 18),
        ("call", "known", "store.js::Store.set", "store.js::Store.notify", 19),
        ("call", "known", "store.js::createStore", "store.js::Store", 34),
        ("indirect_call", "known", "app.js::boot", "app.js::render", 9),   # callback passed by name: its own kind
    },
    "typescript": {
        ("import", "known", "service.ts::", "repository.ts::", 1),
        ("import", "known", "service.ts::", "repository.ts::", 2),
        ("import", "known", "service.ts::", "repository.ts::AuditedRepository", 1),
        ("import", "known", "service.ts::", "repository.ts::Repository", 1),
        ("import", "known", "service.ts::", "repository.ts::newId", 1),
        ("import", "known", "service.ts::", "repository.ts::Entity", 2),
        ("inheritance", "known", "repository.ts::AuditedRepository", "repository.ts::Repository", 26),
        ("inheritance", "known", "service.ts::User", "repository.ts::Entity", 4),
        ("type_ref", "known", "service.ts::UserService", "repository.ts::Repository", 9),
        ("call", "known", "service.ts::UserService.create", "repository.ts::newId", 12),
        ("call", "known", "service.ts::listNames", "service.ts::UserService.rename", 24),  # INFERRED
    },
    "tsx": {
        ("import", "external", "App.tsx::", "ref_react", 1),
        ("import", "external", "Button.tsx::", "ref_react", 1),
        ("import", "known", "App.tsx::", "Button.tsx::", 2),
        ("import", "known", "App.tsx::", "Button.tsx::", 3),
        ("import", "known", "App.tsx::", "Button.tsx::Button", 2),
        ("import", "known", "App.tsx::", "Button.tsx::useToggle", 2),
        ("import", "known", "App.tsx::", "Button.tsx::ButtonProps", 3),
        ("call", "known", "App.tsx::App", "App.tsx::describe", 17),
        ("call", "known", "App.tsx::App", "App.tsx::Panel", 20),
        ("call", "known", "App.tsx::App", "Button.tsx::useToggle", 16),
        ("call", "known", "App.tsx::App", "Button.tsx::Button", 21),
    },
}


class PerLanguage(unittest.TestCase):
    def test_blocks(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                _, res = load(lang)
                self.assertEqual({b.id: b.kind for b in res.blocks}, EXPECTED_BLOCKS[lang])
                for b in res.blocks:
                    self.assertTrue(b.file and isinstance(b.start_line, int))
                    self.assertTrue(b.id.startswith(b.file + "::"))
                self.assertEqual(len({b.id for b in res.blocks}), len(res.blocks))

    def test_non_containment_edges(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                _, res = load(lang)
                got = {t for t in edge_tuples(res) if t[0] != "containment"}
                self.assertEqual(got, EXPECTED_EDGES[lang])

    def test_containment_matches_name_paths(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                _, res = load(lang)
                blocks = {b.id: b for b in res.blocks}
                cont = [e for e in res.edges if e.kind == "containment"]
                self.assertEqual(len(cont), len(blocks) - len({b.file for b in blocks.values()}))
                for e in cont:
                    parent, child = blocks[e.source], blocks[e.target_block]
                    self.assertEqual(parent.file, child.file)
                    expect = child.name_path.rsplit(".", 1)[0] if "." in child.name_path else ""
                    self.assertEqual(parent.name_path, expect)
                    self.assertEqual(e.status, "known")

    def test_edge_invariants(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                g, res = load(lang)
                ids = {b.id for b in res.blocks}
                for e in res.edges:
                    self.assertIn(e.source, ids)
                    self.assertIsInstance(e.line, int)          # every mapped edge has a source line
                    self.assertEqual((e.target_block is None), (e.target_external is not None))
                    if e.status == "known":
                        self.assertIn(e.target_block, ids)
                    if e.status == "external":
                        self.assertIsNone(e.target_block)
                # conservation: every Graphify edge is either emitted, folded or reported unmapped
                self.assertEqual(len(res.edges) + len(res.folded) + len(res.unmapped), len(g["edges"]))
                self.assertEqual(res.diagnostics, [])

    def test_confidence_mapping_and_provenance(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                _, res = load(lang)
                for e in res.edges:
                    self.assertIn(e.graphify_confidence, ("EXTRACTED", "INFERRED"))
                    if e.status == "known":
                        self.assertIn(e.graphify_confidence, ("EXTRACTED", "INFERRED"))
        _, js = load("javascript")
        inferred = [e for e in js.edges if e.graphify_confidence == "INFERRED"]
        self.assertEqual([(e.kind, e.source, e.target_block) for e in inferred],
                         [("indirect_call", "app.js::boot", "app.js::render"),
                          ("call", "app.js::App.increment", "store.js::LoggingStore.set")])
        self.assertEqual({e.status for e in inferred}, {"known"})  # INFERRED -> known, as specified

    def test_unmapped_and_folded(self):
        _, py = load("python")
        # `uses` and `indirect_call` became edge kinds in Phase 5; only docstring links stay unmapped
        self.assertEqual(collections.Counter(u.edge["relation"] for u in py.unmapped), {"rationale_for": 5})
        _, js = load("javascript")
        self.assertEqual(js.unmapped, [])
        self.assertEqual([(e["relation"], e["target"]) for e in js.folded], [("contains", "app_plain")])
        for lang in ("typescript", "tsx"):
            self.assertEqual(load(lang)[1].unmapped, [])
        for lang in LANGS:
            for u in load(lang)[1].unmapped:
                self.assertTrue(u.reason)


class Synthetic(unittest.TestCase):
    """Graphify never emits these on the fixtures; check the mapping rules directly."""

    BASE_NODES = [
        {"id": "a", "label": "a.py", "source_file": "a.py", "source_location": "L1", "file_type": "code"},
        {"id": "a_f", "label": "f()", "source_file": "a.py", "source_location": "L3", "file_type": "code", "_callable": True},
        {"id": "a_g", "label": "g()", "source_file": "a.py", "source_location": "L9", "file_type": "code", "_callable": True},
        {"id": "ext_path", "label": "Path", "source_file": "", "file_type": "code"},
    ]

    def run_edges(self, edges, nodes=None):
        return adapt({"nodes": nodes or self.BASE_NODES, "edges": edges})

    def test_ambiguous_and_unknown(self):
        res = self.run_edges([
            {"relation": "calls", "source": "a_f", "target": "a_g", "confidence": "AMBIGUOUS", "source_location": "L4"},
            {"relation": "calls", "source": "a_f", "target": "a_g", "confidence": "WHATEVER", "source_location": "L5"},
        ])
        self.assertEqual([e.status for e in res.edges], ["ambiguous", "unknown"])

    def test_external_stub_node_uses_label(self):
        res = self.run_edges([{"relation": "references", "source": "a_f", "target": "ext_path",
                               "confidence": "EXTRACTED", "source_location": "L3"}])
        (e,) = res.edges
        self.assertEqual((e.status, e.target_external, e.target_block), ("external", "Path", None))

    def test_missing_line_is_none_and_reported(self):
        res = self.run_edges([{"relation": "calls", "source": "a_f", "target": "a_g", "confidence": "EXTRACTED"}])
        self.assertIsNone(res.edges[0].line)
        self.assertEqual(len(res.diagnostics), 1)

    def test_identity_collision_is_reported_not_disambiguated(self):
        nodes = self.BASE_NODES + [
            {"id": "a_f_2", "label": "f()", "source_file": "a.py", "source_location": "L20", "file_type": "code", "_callable": True}]
        res = self.run_edges([], nodes)
        self.assertEqual([b.id for b in res.blocks].count("a.py::f"), 2)
        self.assertTrue(any("identity collision a.py::f" in d for d in res.diagnostics))


class UnresolvedCalls(unittest.TestCase):
    """Phase 5: the vendored pipeline now returns `unresolved_calls`; the adapter turns them into unknown /
    ambiguous call edges. (Upstream golden output has no such key, so these run the vendored copy live.)"""

    @staticmethod
    def run_vendored(files: dict[str, str]):
        import os
        import tempfile
        from vendor.graphify_core import extract
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve()
            paths = []
            for rel, text in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
                paths.append(p)
            cwd = os.getcwd()
            os.chdir(root)
            try:
                return extract(paths, root=root)
            finally:
                os.chdir(cwd)

    def test_python_fixture_unknown_calls(self):
        """fixtures/python/service.py: models.Account(owner) L9, acct.deposit() L16, acct.describe() L17."""
        from fixtures_util import FIXTURES, fixture_files
        import os
        import tempfile
        from vendor.graphify_core import extract
        root = (FIXTURES / "python").resolve()
        with tempfile.TemporaryDirectory() as t:
            cwd = os.getcwd()
            os.chdir(t)
            try:
                res = adapt(extract(fixture_files("python"), root=root))
            finally:
                os.chdir(cwd)
        unknown = {(e.source, e.target_name, e.line) for e in res.edges if e.status == "unknown"}
        self.assertTrue({("service.py::open_account", "Account", 9),
                         ("service.py::monthly_report", "deposit", 16),
                         ("service.py::monthly_report", "describe", 17)} <= unknown, unknown)
        for e in res.edges:
            if e.status == "unknown":
                self.assertEqual((e.kind, e.target_block, e.target_external), ("call", None, None))
                self.assertTrue(e.target_name and isinstance(e.line, int))
        self.assertEqual(res.diagnostics, [])

    def test_ambiguous_call_lists_candidates(self):
        res = adapt(self.run_vendored({
            "a/util.py": "def helper(x):\n    return x + 1\n",
            "b/util.py": "def helper(x):\n    return x * 2\n",
            "c/main.py": "def run():\n    return helper(3)\n",
        }))
        (e,) = [e for e in res.edges if e.kind == "call"]
        self.assertEqual((e.status, e.source, e.target_name, e.line, e.target_block),
                         ("ambiguous", "c/main.py::run", "helper", 2, None))
        self.assertEqual(e.candidates, ("a/util.py::helper", "b/util.py::helper"))

    def test_resolved_calls_are_not_reported_as_unknown(self):
        res = adapt(self.run_vendored({
            "a.py": "def f():\n    return 1\n",
            "b.py": "from a import f\n\n\ndef g():\n    return f()\n",
        }))
        calls = [(e.source, e.status, e.target_block) for e in res.edges if e.kind == "call"]
        self.assertEqual(calls, [("b.py::g", "known", "a.py::f")])

    def test_synthetic_statuses(self):
        nodes = Synthetic.BASE_NODES
        res = adapt({"nodes": nodes, "edges": [], "unresolved_calls": [
            {"caller": "a_f", "callee": "x", "status": "unresolved", "reason": "no_candidate",
             "source_location": "L4", "candidates": []},
            {"caller": "a_f", "callee": "g", "status": "ambiguous", "reason": "ambiguous_name",
             "source_location": "L5", "candidates": ["a_g"]},
            {"caller": "nope", "callee": "y", "status": "unresolved", "source_location": "L6", "candidates": []},
        ]})
        self.assertEqual([(e.status, e.target_name, e.line, e.candidates) for e in res.edges],
                         [("unknown", "x", 4, ()), ("ambiguous", "g", 5, ("a.py::g",))])
        self.assertEqual(len(res.diagnostics), 1)


class GraphifyGaps(unittest.TestCase):
    """What `adapt()` alone still cannot provide (see adapter/graphify_adapter.py docstring).
    G1/G2/G3/G8 are closed one layer up, in adapter/parse.py (tests/test_changes.py exercises them)."""

    def test_gap_end_line_content_hash_param_digest_in_adapt_alone(self):          # G1, G2
        for lang in LANGS:
            _, res = load(lang)
            for b in res.blocks:
                self.assertIsNone(b.end_line)
                self.assertIsNone(b.content_hash)
                self.assertIsNone(b.param_sig_digest)

    def test_gap_ts_kind_not_distinguishable_in_adapt_alone(self):                  # G3
        _, res = load("typescript")
        kinds = {b.name_path: b.kind for b in res.blocks if b.name_path in ("Entity", "User", "Repository")}
        self.assertEqual(set(kinds.values()), {"class_like"})        # Entity/User are interfaces, Repository a class

    def test_gap_external_calls_and_inheritance_absent(self):        # G6 (accepted)
        """tsx: `class Panel extends React.Component` and React.useState(...) produce no external edge."""
        _, res = load("tsx")
        ext = [e for e in res.edges if e.status == "external"]
        self.assertEqual({e.kind for e in ext}, {"import"})

    def test_gap_external_import_name_is_graphify_id(self):          # G7 (accepted)
        _, res = load("tsx")
        self.assertEqual({e.target_external for e in res.edges if e.status == "external"}, {"ref_react"})


if __name__ == "__main__":
    unittest.main()
