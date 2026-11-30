"""Phase 14: the component model and rule application (components/). No model, no index: blocks are plain tuples with the three
fields the rules read (id, file, name_path), so every expected result below can be derived by hand."""
from __future__ import annotations

import json
import random
import re
import shutil
import sys
import tempfile
import time
import unittest
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from components import (ComponentModel, GlobError, GlobTrie, ModelError, ModelStore, apply_rules, dump_model,  # noqa: E402
                        load_model)
from components.globs import expand_braces, segments  # noqa: E402
from harness.yamlmini import dump_yaml, parse_yaml  # noqa: E402

B = namedtuple("B", "id file name_path")


def blk(file: str, name: str = "") -> B:
    return B(f"{file}::{name}", file, name)


def comps(*ids, shared=()):
    return [{"id": i, "name": i.title(), "kind": "shared" if i in shared else "normal"} for i in ids]


def model(rules, ids=None, **kw) -> ComponentModel:
    ids = ids or sorted({r[0] for r in rules})
    return ComponentModel.from_dict({"components": comps(*ids, **kw), "rules": [
        {"component": c, "type": t, "pattern": p} for c, t, p in rules]})


def outcome(applied, b: B):
    r = applied.assignments[b.id]
    return r.status, r.component if r.status == "component" else r.candidates, r.level


# ---------------------------------------------------------------------------------------------------------------------------
class Globs(unittest.TestCase):
    def test_braces_expand_and_nest(self):
        self.assertEqual(expand_braces("a/{b,c}/d"), ["a/b/d", "a/c/d"])
        self.assertEqual(expand_braces("*.{ts,tsx}"), ["*.ts", "*.tsx"])
        self.assertEqual(expand_braces("{a,b{1,2}}"), ["a", "b1", "b2"])
        self.assertEqual(expand_braces("x{,y}"), ["x", "xy"])
        self.assertEqual(expand_braces("plain"), ["plain"])

    def test_malformed_patterns_raise(self):
        for bad in ("{a,b", "a}", ):
            with self.assertRaises(GlobError):
                expand_braces(bad)
        for p, dir_ in (("src/../x", True), ("", False), ("a/", False)):
            with self.assertRaises(GlobError):
                segments(p, is_dir=dir_)
        with self.assertRaises(GlobError):
            GlobTrie().add(0, "src/[ab", is_dir=True)
        with self.assertRaises(GlobError):
            GlobTrie().add(0, "src/[]", is_dir=False)

    def test_segment_normalisation(self):
        self.assertEqual(segments("./src//auth/", is_dir=True), ["src", "auth"])
        self.assertEqual(segments("src/auth/**", is_dir=True), ["src", "auth"])         # a dir glob already covers what is below
        self.assertEqual(segments("src/**/**/x", is_dir=True), ["src", "**", "x"])
        self.assertEqual(segments(".", is_dir=True), [])
        self.assertEqual(segments("**", is_dir=True), [])
        self.assertEqual(segments("src/**", is_dir=False), ["src", "**"])

    def trie(self, dirs=(), files=()):
        t = GlobTrie()
        for i, p in enumerate(dirs):
            t.add(i, p, is_dir=True)
        for j, p in enumerate(files, 100):
            t.add(j, p, is_dir=False)
        return t

    def test_dir_depth_is_the_deepest_matching_ancestor(self):
        t = self.trie(dirs=["src", "src/auth", "src/*/models", "**/tests", "."])
        _, m = t.match_dirs(("src", "auth", "models"))
        self.assertEqual(m, {4: (0, 0), 0: (1, 0), 1: (2, 0), 2: (3, -1)})            # (depth, -wildcard segments)
        _, m = t.match_dirs(("src", "tests"))
        self.assertEqual(m, {4: (0, 0), 0: (1, 0), 3: (2, -1)})
        _, m = t.match_dirs(("web", "a", "tests", "unit"))
        self.assertEqual(m, {4: (0, 0), 3: (3, -1)})
        self.assertEqual(t.match_dirs(())[1], {4: (0, 0)})

    def test_globs_are_anchored_at_the_repo_root(self):
        t = self.trie(dirs=["auth"], files=["*.py", "conftest.py"])
        self.assertEqual(t.match_file("conftest.py"), ({}, {100: 1, 101: 0}))
        self.assertEqual(t.match_file("src/conftest.py"), ({}, {}))
        self.assertEqual(t.match_file("auth/x.py"), ({0: (1, 0)}, {}))
        self.assertEqual(t.match_file("src/auth/x.py"), ({}, {}))

    def test_file_globs_star_does_not_cross_folders_but_double_star_does(self):
        t = self.trie(files=["src/*.py", "src/**/*.py", "**/*.test.ts", "src/a/{b,c}.py", "x?.py", "[ab].py", "[!ab].py"])
        self.assertEqual(sorted(t.match_file("src/a.py")[1]), [100, 101])                      # ** also matches no folder at all
        self.assertEqual(sorted(t.match_file("src/a/b/c.py")[1]), [101])
        self.assertEqual(sorted(t.match_file("deep/er/x.test.ts")[1]), [102])
        self.assertEqual(sorted(t.match_file("x.test.ts")[1]), [102])
        self.assertEqual(sorted(t.match_file("src/a/c.py")[1]), [101, 103])
        self.assertEqual(sorted(t.match_file("src/a/d.py")[1]), [101])
        self.assertEqual(sorted(t.match_file("xy.py")[1]), [104])
        self.assertEqual(sorted(t.match_file("z.py")[1]), [106])
        self.assertEqual(sorted(t.match_file("a.py")[1]), [105])

    def test_a_trailing_double_star_file_glob_needs_at_least_a_file(self):
        t = self.trie(files=["src/**"])
        self.assertEqual(sorted(t.match_file("src/a.py")[1]), [100])
        self.assertEqual(sorted(t.match_file("src/a/b/c.py")[1]), [100])
        self.assertEqual(sorted(t.match_file("other/a.py")[1]), [])


# ---------------------------------------------------------------------------------------------------------------------------
class YamlSubset(unittest.TestCase):
    """harness/yamlmini.py grew lists of mappings, quoted-string escapes, [] / {} and a writer for the component model."""

    def test_lists_of_mappings(self):
        self.assertEqual(parse_yaml("a:\n  - id: x\n    n: 1\n  - id: y\n    sub:\n      k: v\nb:\n  - p\n  - 'q''r'\n"),
                         {"a": [{"id": "x", "n": 1}, {"id": "y", "sub": {"k": "v"}}], "b": ["p", "q'r"]})
        self.assertEqual(parse_yaml("- a: 1\n- b: 2\n"), [{"a": 1}, {"b": 2}])
        self.assertEqual(parse_yaml("x: []\ny: {}\n"), {"x": [], "y": {}})

    def test_round_trip(self):
        for v in ({"a": [{"id": "x: y", "b": None, "c": [1, 2.5, True, "# no", ""]}, {"d": {}}], "e": [], "f": 'q"uo\\te\n'},
                  [{"k": "v"}], {"null": 1, "with space": 2}):
            self.assertEqual(parse_yaml(dump_yaml(v)), v)

    def test_unsupported_things_still_raise(self):
        for bad in ("a: [1, 2]\n", "a: {b: 1}\n", "a: &x 1\n", "a: |\n  text\n", "a: 'unclosed\n"):
            with self.assertRaises(ValueError, msg=bad):
                parse_yaml(bad)


class Model(unittest.TestCase):
    def test_default_rule_ids_are_positional_and_explicit_ids_are_kept(self):
        m = ComponentModel.from_dict({"components": comps("a"), "rules": [
            {"component": "a", "type": "dir", "pattern": "x"}, {"id": "mine", "component": "a", "type": "dir", "pattern": "y"},
            {"component": "a", "type": "dir", "pattern": "z"}]})
        self.assertEqual([r.id for r in m.rules], ["r1", "mine", "r3"])

    def test_every_problem_is_reported_at_once(self):
        with self.assertRaises(ModelError) as cm:
            ComponentModel.from_dict({
                "components": [{"id": "a", "name": "A"}, {"id": "a", "name": "again"}, {"id": "b", "name": "B", "kind": "weird"},
                               {"id": "bad id", "name": "X"}],
                "expected_mappings": ["a -> ghost", "a -> a", {"from": "a", "to": "b"}, ["a", "b"]],
                "rules": [{"component": "nope", "type": "dir", "pattern": "x"}, {"component": "a", "type": "regex", "pattern": "x"},
                          {"component": "a", "type": "file", "pattern": "[x"}, {"component": "a", "type": "sym", "pattern": "  "},
                          {"id": "d", "component": "a", "type": "dir", "pattern": "p"},
                          {"id": "d", "component": "a", "type": "dir", "pattern": "q"}]})
        text = str(cm.exception)
        for needle in ("duplicate component id 'a'", "kind 'weird'", "'bad id' must be", "unknown component 'ghost'",
                       "drop it", "duplicate expected mapping a -> b", "unknown component 'nope'", "type 'regex'", "unclosed '['",
                       "empty pattern", "duplicate rule id 'd'"):
            self.assertIn(needle, text)
        self.assertEqual(len(cm.exception.problems), 11)

    def test_shape_errors(self):
        for bad in ({"components": [{"name": "no id"}]}, {"rules": [{"component": "a"}]}, {"expected_mappings": [3]},
                    {"nonsense": 1}, {"version": "two"}, [1]):
            with self.assertRaises(ModelError, msg=bad):
                ComponentModel.from_dict(bad)

    def test_mapping_forms_and_allows(self):
        m = ComponentModel.from_dict({"components": comps("a", "b", "c"), "expected_mappings": [
            "a -> b", ["b", "c"], {"from": "c", "to": "a"}]})
        self.assertEqual(m.mappings, (("a", "b"), ("b", "c"), ("c", "a")))
        self.assertTrue(m.allows("a", "b") and m.allows("a", "a"))
        self.assertFalse(m.allows("b", "a"))                                            # directions are not symmetric

    def test_names_default_to_the_id_and_kind_to_normal(self):
        m = ComponentModel.from_dict({"components": [{"id": "core"}]})
        self.assertEqual((m.components[0].name, m.components[0].kind), ("core", "normal"))

    def test_json_and_yaml_round_trip(self):
        m = ComponentModel.from_dict({
            "components": [{"id": "api", "name": "HTTP API", "description": "routes: thin, no logic # really", "kind": "normal"},
                           {"id": "util", "name": "it's \"shared\"", "kind": "shared"}],
            "expected_mappings": ["api -> util"],
            "rules": [{"component": "api", "type": "file", "pattern": "src/api/**/*.{py,pyi}"},
                      {"component": "util", "type": "sym", "pattern": "*Helper.*"},
                      {"id": "one", "component": "api", "type": "block", "pattern": "src/x.py::main"}]})
        with tempfile.TemporaryDirectory() as d:
            for name in ("m.json", "m.yaml", "m.yml"):
                dump_model(m, Path(d) / name)
                self.assertEqual(load_model(Path(d) / name), m, name)
            self.assertEqual(json.loads((Path(d) / "m.json").read_text())["rules"][0]["id"], "r1")
            (Path(d) / "m.txt").write_text("x")
            with self.assertRaises(ModelError):
                load_model(Path(d) / "m.txt")
            with self.assertRaises(ModelError):
                dump_model(m, Path(d) / "m.txt")

    def test_a_hand_written_yaml_model_loads(self):
        text = """
components:
  - id: auth
    name: Authentication
    description: login and tokens
  - id: shared
    name: Shared utils
    kind: shared
expected_mappings:
  - auth -> shared
rules:
  - component: auth          # everything under src/auth
    type: dir
    pattern: src/auth
  - component: shared
    type: file
    pattern: "src/**/util*.py"
"""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "m.yaml").write_text(text)
            m = load_model(Path(d) / "m.yaml")
        self.assertEqual([c.id for c in m.components], ["auth", "shared"])
        self.assertEqual(m.components[1].kind, "shared")
        self.assertEqual([(r.type, r.pattern) for r in m.rules], [("dir", "src/auth"), ("file", "src/**/util*.py")])

    def test_invalid_yaml_is_a_model_error(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "m.yaml").write_text("components: [a, b]\n")
            with self.assertRaises(ModelError):
                load_model(Path(d) / "m.yaml")
            (Path(d) / "m.json").write_text("{nope")
            with self.assertRaises(ModelError):
                load_model(Path(d) / "m.json")

    def test_store_versions_per_loop_step(self):
        d = Path(tempfile.mkdtemp())
        try:
            store = ModelStore(d / "components")
            with self.assertRaises(FileNotFoundError):
                store.load()
            m1 = store.save(model([("a", "dir", "src")]), step="phase_a:survey")
            m2 = store.save(model([("a", "dir", "src"), ("b", "dir", "web")]), step="phase_a:q1")
            self.assertEqual((m1.version, m2.version, m1.step, m2.step), (1, 2, "phase_a:survey", "phase_a:q1"))
            self.assertEqual(store.versions(), [1, 2])
            self.assertEqual(store.load(), m2)
            self.assertEqual(store.load(1), m1)
            self.assertEqual(len(store.load(1).rules), 1)                                # old versions are never overwritten
            self.assertEqual(sorted(p.name for p in (d / "components").iterdir()), ["model.v0001.json", "model.v0002.json"])
            with self.assertRaises(KeyError):
                store.load(7)
            y = ModelStore(d / "components", fmt="yaml")
            m3 = y.save(m2, step="phase_b")                                              # a store may mix formats; numbering continues
            self.assertEqual((m3.version, y.load(3), ModelStore(d / "components").load()), (3, m3, m3))
            self.assertEqual(apply_rules(m3, [blk("src/a.py")]).model_version, 3)
        finally:
            shutil.rmtree(d)


# ---------------------------------------------------------------------------------------------------------------------------
class Specificity(unittest.TestCase):
    """block > sym > file > dir, whatever the order of the rules."""

    def test_each_kind_beats_every_less_specific_one(self):
        order = [("dir", "src"), ("file", "src/a.py"), ("sym", "A.run"), ("block", "src/a.py::A.run")]
        target = blk("src/a.py", "A.run")
        for lo in range(len(order)):
            for hi in range(lo + 1, len(order)):
                for flip in (False, True):
                    pair = [("low", *order[lo]), ("high", *order[hi])]
                    m = model(pair[::-1] if flip else pair)
                    a = apply_rules(m, [target])
                    self.assertEqual(outcome(a, target), ("component", "high", order[hi][0]), (order[lo], order[hi], flip))

    def test_all_four_levels_at_once(self):
        m = model([("d", "dir", "src"), ("f", "file", "src/a.py"), ("s", "sym", "A.run"), ("b", "block", "src/a.py::A.run")])
        bs = [blk("src/a.py", "A.run"), blk("src/a.py", "A.stop"), blk("src/c.py", "A.run"), blk("src/a.py", ""), blk("src/c.py", "C")]
        a = apply_rules(m, bs)
        self.assertEqual([outcome(a, b) for b in bs], [
            ("component", "b", "block"), ("component", "f", "file"), ("component", "s", "sym"), ("component", "f", "file"),
            ("component", "d", "dir")])
        self.assertEqual(a.assignments[bs[0].id].rules, ("r4",))

    def test_a_less_specific_rule_loses_even_when_it_is_far_more_precise_about_depth(self):
        m = model([("deep", "dir", "src/a/b/c/d"), ("file", "file", "**/x.py")])
        b = blk("src/a/b/c/d/x.py")
        self.assertEqual(outcome(apply_rules(m, [b]), b), ("component", "file", "file"))

    def test_deepest_dir_wins(self):
        m = model([("top", "dir", "src"), ("mid", "dir", "src/services"), ("low", "dir", "src/services/billing")])
        bs = [blk("src/x.py"), blk("src/services/y.py"), blk("src/services/billing/z.py"), blk("src/services/billing/deep/er/w.py"),
              blk("src/services/other/q.py"), blk("src/servicesX/q.py")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["top", "mid", "low", "low", "mid", "top"])

    def test_deepest_dir_wins_with_wildcards_and_the_root(self):
        m = model([("root", "dir", "."), ("any", "dir", "src/*/models"), ("auth", "dir", "src/auth"), ("t", "dir", "**/tests")])
        bs = [blk("README.md"), blk("src/auth/login.py"), blk("src/auth/models/user.py"), blk("src/shop/models/cart.py"),
              blk("src/auth/tests/test_a.py"), blk("src/auth/models/tests/x.py")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["root", "auth", "any", "any", "t", "t"])

    def test_dir_ties_between_the_same_component_are_not_conflicts(self):
        m = model([("a", "dir", "src/x"), ("a", "dir", "src/*")], ids=["a"])
        b = blk("src/x/f.py")
        self.assertEqual(outcome(apply_rules(m, [b]), b), ("component", "a", "dir"))

    def test_trailing_double_star_on_a_dir_rule_changes_nothing(self):
        m = model([("a", "dir", "src/auth/**"), ("b", "dir", "src")])
        b = blk("src/auth/x/y.py")
        self.assertEqual(outcome(apply_rules(m, [b]), b), ("component", "a", "dir"))


class Conflicts(unittest.TestCase):
    def test_a_tie_between_different_components_is_a_conflict_at_every_level(self):
        for t, pat in (("dir", "src/x"), ("file", "src/x/f.py"), ("sym", "Thing.go"), ("block", "src/x/f.py::Thing.go")):
            m = model([("b", t, pat), ("a", t, pat)])
            b = blk("src/x/f.py", "Thing.go")
            a = apply_rules(m, [b])
            self.assertEqual(outcome(a, b), ("conflict", ("a", "b"), t), t)
            self.assertIsNone(a.component_of(b.id))
            self.assertEqual(a.conflicts(), [b.id])
            self.assertEqual(a.assignments[b.id].rules, ("r1", "r2"))

    def test_equal_depth_and_equal_wildcards_conflict(self):
        m = model([("a", "dir", "src/a*"), ("b", "dir", "src/*h")])
        b = blk("src/auth/f.py")
        self.assertEqual(outcome(apply_rules(m, [b]), b), ("conflict", ("a", "b"), "dir"))

    def test_a_conflict_is_decided_at_the_most_specific_level_only(self):
        m = model([("a", "file", "src/*.py"), ("b", "file", "src/f.*"), ("c", "dir", "src"), ("win", "sym", "Thing")])
        bs = [blk("src/f.py", "Thing"), blk("src/f.py", "Other")]
        a = apply_rules(m, bs)
        self.assertEqual(outcome(a, bs[0]), ("component", "win", "sym"))                 # the sym rule settles it: no conflict
        self.assertEqual(outcome(a, bs[1]), ("conflict", ("a", "b"), "file"))             # the dir rule does not break a file tie

    def test_three_way_tie_lists_every_candidate_once(self):
        m = model([("c", "file", "x.*"), ("a", "file", "?.py"), ("b", "file", "*.py"), ("a", "file", "*.*")])
        b = blk("x.py")
        self.assertEqual(outcome(apply_rules(m, [b]), b), ("conflict", ("a", "b", "c"), "file"))        # all have one wildcard segment

    def test_same_component_tie_is_not_a_conflict(self):
        m = model([("a", "sym", "Thing"), ("a", "sym", "Th*")], ids=["a"])
        b = blk("f.py", "Thing")
        self.assertEqual(outcome(apply_rules(m, [b]), b), ("component", "a", "sym"))

    def test_conflicts_are_counted_per_rule(self):
        m = model([("a", "file", "src/*.py"), ("b", "file", "src/f.*")])
        a = apply_rules(m, [blk("src/f.py", "x"), blk("src/f.py", "y"), blk("src/g.py", "z")])
        self.assertEqual((a.rules["r1"].matched, a.rules["r1"].decided, a.rules["r1"].conflicted), (3, 3, 2))
        self.assertEqual((a.rules["r2"].matched, a.rules["r2"].decided, a.rules["r2"].conflicted), (2, 2, 2))


class Literal(unittest.TestCase):
    """Within a kind (and a depth) fewer wildcards is more specific, so a general rule plus a specific exception is not a conflict."""

    def test_literal_dir_beats_wildcard_dir_at_the_same_depth(self):
        m = model([("gen", "dir", "src/*"), ("auth", "dir", "src/auth")])
        bs = [blk("src/auth/f.py"), blk("src/shop/f.py")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["auth", "gen"])
        self.assertEqual(a.rules["r1"].shadowed, 1)

    def test_depth_still_beats_wildcards(self):
        m = model([("deep", "dir", "src/*/models"), ("lit", "dir", "src/auth")])
        b = blk("src/auth/models/u.py")
        self.assertEqual(apply_rules(m, [b]).component_of(b.id), "deep")

    def test_literal_file_beats_wildcard_file(self):
        m = model([("any", "file", "src/*.py"), ("one", "file", "src/a.py"), ("deep", "file", "**/*.py")])
        bs = [blk("src/a.py"), blk("src/b.py"), blk("lib/c.py")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["one", "any", "deep"])
        self.assertEqual(a.rules["r3"].matched, 3)

    def test_fewer_wildcards_win_among_sym_rules(self):
        m = model([("star", "sym", "Account.*"), ("lit", "sym", "Account.deposit"), ("two", "sym", "*.*")])
        bs = [blk("f.py", "Account.deposit"), blk("f.py", "Account.close"), blk("f.py", "Other.run")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["lit", "star", "two"])

    def test_brace_alternatives_are_scored_per_alternative(self):
        m = model([("star", "sym", "Account.*"), ("br", "sym", "Account.{deposit,wi*}")])
        bs = [blk("f.py", "Account.deposit"), blk("f.py", "Account.withdraw"), blk("f.py", "Account.close")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["br", None, "star"])           # withdraw: wi* is as wild as Account.*: a tie
        self.assertEqual(outcome(a, bs[1])[:2], ("conflict", ("br", "star")))
        self.assertEqual(a.assignments[bs[1].id].level, "sym")


class Enclosing(unittest.TestCase):
    """A sym / block rule on a class also covers the declarations nested in it; the nearest declaration wins."""

    def test_a_class_sym_rule_covers_its_methods_but_a_method_rule_overrides_it(self):
        m = model([("cls", "sym", "Account"), ("meth", "sym", "Account.deposit")])
        bs = [blk("f.py", "Account"), blk("f.py", "Account.withdraw"), blk("f.py", "Account.Inner.run"), blk("f.py", "Account.deposit"),
              blk("f.py", "AccountX.run"), blk("f.py", "")]
        a = apply_rules(m, bs)
        self.assertEqual([a.assignments[b.id].component for b in bs], ["cls", "cls", "cls", "meth", None, None])
        self.assertEqual((a.rules["r1"].matched, a.rules["r1"].decided, a.rules["r1"].shadowed), (4, 3, 1))

    def test_nearest_enclosing_declaration_wins(self):
        m = model([("outer", "sym", "A"), ("inner", "sym", "A.B")])
        bs = [blk("f.py", "A.B.c"), blk("f.py", "A.x"), blk("f.py", "A.B")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["inner", "outer", "inner"])

    def test_enclosing_names_need_not_be_blocks(self):
        a = apply_rules(model([("a", "sym", "Ghost")]), [blk("f.py", "Ghost.method")])
        self.assertEqual(a.component_of("f.py::Ghost.method"), "a")

    def test_a_wildcard_class_rule_works_the_same(self):
        m = model([("a", "sym", "Acc*"), ("b", "sym", "Account.deposit")])
        bs = [blk("f.py", "Account.close"), blk("f.py", "Account.deposit")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["a", "b"])

    def test_a_class_block_rule_covers_its_methods(self):
        m = model([("cls", "block", "f.py::Account"), ("meth", "block", "f.py::Account.deposit"), ("d", "dir", ".")])
        bs = [blk("f.py", "Account"), blk("f.py", "Account.withdraw"), blk("f.py", "Account.deposit"), blk("g.py", "Account.withdraw"),
              blk("f.py", "AccountX")]
        a = apply_rules(m, bs)
        self.assertEqual([a.component_of(b.id) for b in bs], ["cls", "cls", "meth", "d", "d"])

    def test_kinds_still_rank_block_over_sym_even_when_the_block_rule_is_inherited(self):
        m = model([("blockcls", "block", "f.py::Account"), ("symmeth", "sym", "Account.deposit")])
        b = blk("f.py", "Account.deposit")
        self.assertEqual(outcome(apply_rules(m, [b]), b), ("component", "blockcls", "block"))       # kinds still rank block > sym

    def test_an_enclosing_sym_rule_still_ranks_above_file_and_dir(self):
        m = model([("cls", "sym", "Account"), ("f", "file", "f.py"), ("d", "dir", ".")])
        self.assertEqual(apply_rules(m, [blk("f.py", "Account.x")]).component_of("f.py::Account.x"), "cls")


class Unmapped(unittest.TestCase):
    def test_no_matching_rule_is_unmapped(self):
        m = model([("a", "dir", "src"), ("b", "sym", "Special")])
        bs = [blk("src/f.py", "x"), blk("lib/g.py", "y"), blk("lib/g.py", "Special"), blk("README.md")]
        a = apply_rules(m, bs)
        self.assertEqual([a.assignments[b.id].status for b in bs], ["component", "unmapped", "component", "unmapped"])
        self.assertEqual(a.unmapped(), [bs[1].id, bs[3].id])
        r = a.assignments[bs[1].id]
        self.assertEqual((r.component, r.candidates, r.level, r.rules), (None, (), None, ()))

    def test_an_empty_model_leaves_everything_unmapped(self):
        a = apply_rules(ComponentModel(), [blk("a.py"), blk("b.py", "f")])
        self.assertEqual(a.counts(), {"blocks": 2, "unmapped": 2, "conflict": 0, "components": {}})
        self.assertEqual(apply_rules(ComponentModel(), []).assignments, {})

    def test_the_file_level_block_has_no_name_for_sym_rules_to_match(self):
        m = model([("a", "sym", "*")])
        bs = [blk("f.py", ""), blk("f.py", "x")]
        a = apply_rules(m, bs)
        self.assertEqual([a.assignments[b.id].status for b in bs], ["unmapped", "component"])


class DeadRules(unittest.TestCase):
    def test_a_rule_that_matches_nothing_has_zero_matches(self):
        m = model([("a", "dir", "src"), ("a", "dir", "nowhere"), ("a", "file", "src/zzz.py"), ("a", "sym", "Ghost.*"),
                   ("a", "block", "src/f.py::gone"), ("a", "file", "**/*.rs")], ids=["a"])
        a = apply_rules(m, [blk("src/f.py", "x"), blk("src/g.py", "y")])
        self.assertEqual({r: s.matched for r, s in a.rules.items()}, {"r1": 2, "r2": 0, "r3": 0, "r4": 0, "r5": 0, "r6": 0})
        self.assertEqual(a.dead_rules(), ["r2", "r3", "r4", "r5", "r6"])
        self.assertTrue(a.rules["r2"].dead and not a.rules["r1"].dead)

    def test_a_shadowed_rule_is_not_dead_but_decides_nothing(self):
        m = model([("a", "dir", "src"), ("b", "file", "src/*.py")])
        a = apply_rules(m, [blk("src/f.py"), blk("src/g.py", "x")])
        s = a.rules["r1"]
        self.assertEqual((s.matched, s.decided, s.shadowed, s.dead), (2, 0, 2, False))
        self.assertEqual((a.rules["r2"].matched, a.rules["r2"].decided), (2, 2))

    def test_counts_split_between_levels(self):
        m = model([("a", "dir", "src"), ("b", "sym", "Run*"), ("c", "block", "src/f.py::Runner")])
        a = apply_rules(m, [blk("src/f.py", "Runner"), blk("src/f.py", "RunAll"), blk("src/f.py", "x"), blk("lib/h.py", "RunX")])
        got = {r: (s.matched, s.decided, s.shadowed) for r, s in a.rules.items()}
        self.assertEqual(got, {"r1": (3, 1, 2), "r2": (3, 2, 1), "r3": (1, 1, 0)})

    def test_stats_are_reported_in_model_order_with_the_rules_own_fields(self):
        m = model([("a", "dir", "src"), ("b", "sym", "X")])
        a = apply_rules(m, [blk("src/f.py", "X")])
        self.assertEqual(list(a.rules), ["r1", "r2"])
        self.assertEqual((a.rules["r2"].component, a.rules["r2"].type, a.rules["r2"].pattern), ("b", "sym", "X"))


class SymRules(unittest.TestCase):
    NAMES = ["Account", "Account.deposit", "Account.withdraw", "AccountHelper", "BaseAccount", "Account.Inner.run", "deposit", "run"]

    def hits(self, pattern):
        m = model([("a", "sym", pattern)], ids=["a"])
        a = apply_rules(m, [blk("f.py", n) for n in self.NAMES])
        return sorted(b.split("::", 1)[1] for b in a.blocks_of("a"))

    def test_patterns(self):
        self.assertEqual(self.hits("Account"), ["Account", "Account.Inner.run", "Account.deposit", "Account.withdraw"])   # + nested
        self.assertEqual(self.hits("Account.*"), ["Account.Inner.run", "Account.deposit", "Account.withdraw"])        # * crosses dots
        self.assertEqual(self.hits("Account*"), sorted(n for n in self.NAMES if n.startswith("Account")))
        self.assertEqual(self.hits("*.deposit"), ["Account.deposit"])
        self.assertEqual(self.hits("*deposit"), ["Account.deposit", "deposit"])
        self.assertEqual(self.hits("*Account*"), sorted(n for n in self.NAMES if "Account" in n))
        self.assertEqual(self.hits("*"), sorted(self.NAMES))
        self.assertEqual(self.hits("???"), ["run"])
        self.assertEqual(self.hits("Account.{deposit,withdraw}"), ["Account.deposit", "Account.withdraw"])
        self.assertEqual(self.hits("[Bb]ase*"), ["BaseAccount"])
        self.assertEqual(self.hits("nothing"), [])

    def test_a_sym_rule_matches_the_name_in_every_file(self):
        m = model([("a", "sym", "Account.deposit")])
        bs = [blk("x/a.py", "Account.deposit"), blk("y/b.py", "Account.deposit"), blk("y/b.py", "Account")]
        a = apply_rules(m, bs)
        self.assertEqual([a.assignments[b.id].status for b in bs], ["component", "component", "unmapped"])

    def test_matching_is_case_sensitive(self):
        self.assertEqual(self.hits("account"), [])


class BlockRules(unittest.TestCase):
    def test_exact_id_only(self):
        m = model([("a", "block", "src/f.py::Account.deposit")])
        bs = [blk("src/f.py", "Account.deposit"), blk("src/f.py", "Account.deposit2"), blk("src/g.py", "Account.deposit")]
        a = apply_rules(m, bs)
        self.assertEqual([a.assignments[b.id].status for b in bs], ["component", "unmapped", "unmapped"])

    def test_overloads_keep_their_signature_suffix_in_the_id(self):
        o1, o2 = B("src/f.java::M.run#sig:aa", "src/f.java", "M.run"), B("src/f.java::M.run#sig:bb", "src/f.java", "M.run")
        m = model([("a", "block", "src/f.java::M.run#sig:aa"), ("b", "dir", "src")])
        a = apply_rules(m, [o1, o2])
        self.assertEqual((a.component_of(o1.id), a.component_of(o2.id)), ("a", "b"))

    def test_a_block_rule_shows_up_in_the_stats_only_when_the_block_exists(self):
        m = model([("a", "block", "src/f.py::x")])
        self.assertEqual(apply_rules(m, [blk("src/f.py", "x")]).rules["r1"].matched, 1)
        self.assertEqual(apply_rules(m, [blk("src/f.py", "y")]).rules["r1"].matched, 0)


class Output(unittest.TestCase):
    def test_counts_and_json(self):
        m = model([("a", "dir", "src"), ("b", "file", "src/g.py"), ("c", "file", "src/g.py"), ("a", "dir", "dead")])
        bs = [blk("src/f.py", "x"), blk("src/f.py", "y"), blk("src/g.py", "z"), blk("lib/h.py", "w")]
        a = apply_rules(m, bs)
        self.assertEqual(a.counts(), {"blocks": 4, "unmapped": 1, "conflict": 1, "components": {"a": 2}})
        j = json.loads(json.dumps(a.to_json()))
        self.assertEqual(j["dead_rules"], ["r4"])
        self.assertEqual(j["counts"], a.counts())
        self.assertEqual(j["blocks"][bs[2].id], {"status": "conflict", "component": None, "candidates": ["b", "c"], "level": "file",
                                                 "rules": ["r2", "r3"]})
        self.assertEqual(j["blocks"][bs[3].id]["status"], "unmapped")
        self.assertEqual(j["rules"][3], {"rule": "r4", "component": "a", "type": "dir", "pattern": "dead", "matched": 0, "decided": 0,
                                         "conflicted": 0, "shadowed": 0, "dead": True})
        self.assertNotIn("blocks", a.to_json(include_blocks=False))
        self.assertEqual(list(a.assignments), [b.id for b in bs])                          # input order

    def test_blocks_of(self):
        m = model([("a", "dir", "src")])
        bs = [blk("src/f.py", "x"), blk("lib/g.py", "y")]
        self.assertEqual(apply_rules(m, bs).blocks_of("a"), [bs[0].id])

    def test_accepts_any_iterable_and_is_deterministic(self):
        m = model([("a", "dir", "src"), ("b", "sym", "x*")])
        bs = [blk("src/f.py", "x"), blk("src/f.py", "y")]
        self.assertEqual(apply_rules(m, iter(bs)).to_json(), apply_rules(m, bs).to_json())

    def test_works_on_the_real_block_type(self):
        from adapter.schema import Block
        b = Block(id="src/a.py::A.run", file="src/a.py", name_path="A.run", kind="method", start_line=1, end_line=2, content_hash=None,
                  param_sig_digest=None, graphify_id=None)
        self.assertEqual(apply_rules(model([("a", "sym", "A.*")]), [b]).component_of(b.id), "a")


# ---------------------------------------------------------------------------------------------------------------------------
class AgainstAReference(unittest.TestCase):
    """The trie / name index / lookups against a brute-force reference written independently (one regex per rule), on random
    models and blocks. Any disagreement in who wins, who ties, or how many blocks a rule matches fails."""

    FOLDERS, FILES, NAMES = ["a", "b", "c", "ab"], ["f1.py", "f2.ts", "g.py", "x"], ["", "X", "X.m", "X.n", "Y", "Z.run", "run", "XY"]

    @staticmethod
    def rx(glob: str, sep: bool) -> re.Pattern:
        """sep: path glob (``*`` stays in a segment, ``**/`` spans folders); else a name glob (``*`` is anything)."""
        out, i = [], 0
        while i < len(glob):
            if glob.startswith("**/", i):
                out.append("(?:[^/]+/)*")
                i += 3
            elif glob.startswith("**", i):
                out.append(".*")
                i += 2
            elif glob[i] == "*":
                out.append("[^/]*" if sep else ".*")
                i += 1
            elif glob[i] == "?":
                out.append("[^/]" if sep else ".")
                i += 1
            else:
                out.append(re.escape(glob[i]))
                i += 1
        return re.compile("".join(out))

    def random_case(self, rnd: random.Random):
        blocks = []
        for _ in range(rnd.randint(1, 60)):
            depth = rnd.randint(0, 4)
            f = "/".join([rnd.choice(self.FOLDERS) for _ in range(depth)] + [rnd.choice(self.FILES)])
            n = rnd.choice(self.NAMES)
            blocks.append(blk(f, n))
        blocks = list({b.id: b for b in blocks}.values())
        rules = []
        for _ in range(rnd.randint(1, 14)):
            comp, t = rnd.choice("pqr"), rnd.choice(["dir", "file", "sym", "block"])
            if t == "dir":
                segs = [rnd.choice(self.FOLDERS + ["*", "a?", "**"]) for _ in range(rnd.randint(0, 3))]
                while segs and segs[-1] == "**":
                    segs.pop()
                pat = "/".join(segs) or "."
            elif t == "file":
                segs = [rnd.choice(self.FOLDERS + ["*", "**"]) for _ in range(rnd.randint(0, 3))]
                pat = "/".join(segs + [rnd.choice(self.FILES + ["*", "*.py", "f?.*", "g.*"])])
            elif t == "sym":
                pat = rnd.choice(self.NAMES[1:] + ["X*", "*.m", "*n", "*u*", "?", "*", "X.?", "Z.*", "*Y"])
            else:
                pat = rnd.choice(blocks).id if rnd.random() < 0.7 else "a/f1.py::ghost"
            rules.append((comp, t, pat))
        return blocks, rules

    @staticmethod
    def wild_path(glob: str, is_dir: bool) -> int:
        segs = []
        for seg in ("" if glob == "." else glob).split("/"):
            if seg and not (seg == "**" and segs and segs[-1] == "**"):
                segs.append(seg)
        while is_dir and segs and segs[-1] == "**":
            segs.pop()
        return sum(1 for x in segs if x == "**" or "*" in x or "?" in x)

    def reference(self, rules, blocks):
        res, stats = {}, [[0, 0, 0] for _ in rules]
        rxs = [self.rx(p, sep=t in ("dir", "file")) if t != "block" else None for _, t, p in rules]
        for b in blocks:
            per = {"block": {}, "sym": {}, "file": {}, "dir": {}}            # level -> {rule: score}, higher = more specific
            folders = b.file.split("/")[:-1]
            parts = b.name_path.split(".") if b.name_path else []
            for i, (c, t, p) in enumerate(rules):
                if t == "block":
                    cands = [(len(parts), b.id)] + [(k, f"{b.file}::{'.'.join(parts[:k])}") for k in range(1, len(parts))]
                    ks = [k for k, cid in cands if cid == p]
                    if ks:
                        per["block"][i] = (max(ks), 0)
                elif t == "sym":
                    ks = [k for k in range(1, len(parts) + 1) if rxs[i].fullmatch(".".join(parts[:k]))]
                    if ks:
                        per["sym"][i] = (max(ks), -(p.count("*") + p.count("?")))
                elif t == "file" and rxs[i].fullmatch(b.file):
                    per["file"][i] = (0, -self.wild_path(p, False))
                elif t == "dir":
                    ds = [0] if p == "." else [d for d in range(1, len(folders) + 1) if rxs[i].fullmatch("/".join(folders[:d]))]
                    if ds:
                        per["dir"][i] = (max(ds), -self.wild_path(p, True))
            for lvl in per:
                for i in per[lvl]:
                    stats[i][0] += 1
            for lvl in ("block", "sym", "file", "dir"):
                hit = per[lvl]
                if hit:
                    best = max(hit.values())
                    top = [i for i, v in hit.items() if v == best]
                    cs = sorted({rules[i][0] for i in top})
                    res[b.id] = ("component", cs[0], lvl) if len(cs) == 1 else ("conflict", tuple(cs), lvl)
                    for i in top:
                        stats[i][1] += 1
                        stats[i][2] += len(cs) > 1
                    break
            else:
                res[b.id] = ("unmapped", (), None)
        return res, stats

    def test_random_models_agree_with_the_reference(self):
        rnd = random.Random(14)
        for case in range(400):
            blocks, rules = self.random_case(rnd)
            m = ComponentModel.from_dict({"components": comps("p", "q", "r"), "rules": [
                {"component": c, "type": t, "pattern": p} for c, t, p in rules]})
            a = apply_rules(m, blocks)
            want, wstats = self.reference(rules, blocks)
            got = {b: outcome_of(r) for b, r in a.assignments.items()}
            self.assertEqual(got, want, f"case {case}: {rules}")
            self.assertEqual([[s.matched, s.decided, s.conflicted] for s in a.rules.values()], wstats, f"case {case}: {rules}")


def outcome_of(r):
    return (r.status, r.component if r.status == "component" else r.candidates, r.level)


# ---------------------------------------------------------------------------------------------------------------------------
class Speed(unittest.TestCase):
    def synthetic(self, n=50_000):
        rnd = random.Random(7)
        areas = [f"area{i}" for i in range(12)]
        subs = [f"mod{i}" for i in range(15)]
        blocks, nfiles = [], n // 10
        for f in range(nfiles):
            path = f"src/{areas[f % 12]}/{subs[(f // 12) % 15]}/pkg{f % 7}/file{f}.py"
            blocks.append(blk(path))                                                         # the file-level block
            for k in range(9):
                blocks.append(blk(path, f"{rnd.choice('ABCDEFGH')}{k}.{rnd.choice(['run', 'save', 'load', 'close'])}"))
        rules = []
        for i in range(12):
            rules.append((f"c{i}", "dir", f"src/area{i}"))
            for j in range(0, 15, 2):
                rules.append((f"c{i}", "dir", f"src/area{i}/mod{j}"))
        rules += [("shared", "file", "**/*_util.py"), ("tests", "file", "src/*/*/pkg3/*.py"), ("io", "sym", "*.save"),
                  ("io", "sym", "*.load"), ("io", "sym", "A?.run"), ("core", "sym", "H*"), ("core", "sym", "*.close"),
                  ("x", "sym", "[BC]*.run")]
        rules += [("c0", "sym", f"A{k}.*") for k in range(9)] + [("c1", "block", blocks[i * 37].id) for i in range(200)]
        rules += [("c2", "file", f"src/area2/mod{j}/pkg{k}/file{j * 7 + k}.py") for j in range(15) for k in range(7)]
        ids = sorted({r[0] for r in rules})
        return blocks, ComponentModel.from_dict({"components": comps(*ids), "rules": [
            {"component": c, "type": t, "pattern": p} for c, t, p in rules]})

    def test_50k_blocks_apply_in_about_a_second(self):
        blocks, m = self.synthetic()
        self.assertEqual(len(blocks), 50_000)
        best = min(self.timed(m, blocks) for _ in range(3))
        self.assertLess(best, 1.0, f"{len(m.rules)} rules over 50k blocks took {best:.2f}s")
        a = apply_rules(m, blocks)
        c = a.counts()
        self.assertEqual(c["blocks"], 50_000)
        self.assertGreater(sum(c["components"].values()), 40_000)
        self.assertGreater(c["conflict"], 0)                                                 # sym ties between components exist
        self.assertEqual(sum(c["components"].values()) + c["conflict"] + c["unmapped"], 50_000)

    @staticmethod
    def timed(m, blocks):
        t = time.perf_counter()
        apply_rules(m, blocks)
        return time.perf_counter() - t

    def test_many_sym_rules_do_not_scale_with_the_number_of_names(self):
        rnd = random.Random(3)
        blocks = [blk(f"f{i // 10}.py", f"Name{i}.m{rnd.randint(0, 9)}") for i in range(50_000)]
        rules = [("a", "sym", f"Name{i * 50}.*") for i in range(1000)] + [("b", "sym", f"Name{i * 50 + 1}.m3") for i in range(1000)]
        m = ComponentModel.from_dict({"components": comps("a", "b"), "rules": [
            {"component": c, "type": t, "pattern": p} for c, t, p in rules]})
        t = time.perf_counter()
        a = apply_rules(m, blocks)
        self.assertLess(time.perf_counter() - t, 1.5)                                        # prefix / exact patterns never scan all names
        self.assertEqual(a.counts()["components"]["a"], 1000)


if __name__ == "__main__":
    unittest.main()
