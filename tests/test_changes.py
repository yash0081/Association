"""Phase 5: changed blocks between a base commit and HEAD, on throwaway git repos.

One repo (`Scenario`) has a base commit on `main` and one commit on `feature` that covers every case in the
brief; the expected blocks below are written by hand from the file texts (line numbers counted from them).
A few small extra repos cover the edges (empty repo, file rename, merge-base, near-match threshold, ...).

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from changes import Config, compute_changed_blocks  # noqa: E402
from changes.gitio import GitError  # noqa: E402

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_NOSYSTEM": "1"}


class Repo:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = self._tmp.name
        self.git("init", "-q")
        self.git("symbolic-ref", "HEAD", "refs/heads/main")

    def git(self, *args):
        p = subprocess.run(["git", "-C", self.path, "-c", "commit.gpgsign=false", *args], capture_output=True,
                           env={**os.environ, **GIT_ENV})
        if p.returncode:
            raise RuntimeError(p.stderr.decode())
        return p.stdout.decode().strip()

    def write(self, files: dict[str, str | None]):
        for rel, text in files.items():
            full = Path(self.path, rel)
            if text is None:
                full.unlink()
                continue
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text)

    def commit(self, msg: str, files: dict[str, str | None] | None = None):
        if files:
            self.write(files)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)

    def cleanup(self):
        self._tmp.cleanup()


# ----------------------------------------------------------------------------------------------------------------
# texts (line numbers in the comments/tests are counted from these)
BASE_CALC = '''"""Calculator helpers."""
import math

TAX_RATE = 0.2


def compute_subtotal(items):
    total = 0
    for item in items:
        total += item.price * item.qty
    return total


def apply_discount(amount, pct):
    # keep discount sane
    pct = min(pct, 50)
    return amount - amount * pct / 100


class Cart:
    def __init__(self):
        self.items = []

    def add(self, item):
        self.items.append(item)

    def total(self):
        return compute_subtotal(self.items)

    def names(self):
        return sorted(self.items, key=lambda i: i.name)


class LegacyExporter:
    def export(self, cart):
        rows = [item.name for item in cart.items]
        return ",".join(rows)

    def header(self):
        return "name"
'''
HEAD_CALC = '''"""Calculator helpers."""
import math

TAX_RATE = 0.25


def compute_subtotal(items):
    total = 0
    for item in items:
        total += item.price * item.qty
    return total


def reduce_by_percent(amount, pct):
    # keep discount sane
    pct = min(pct, 50)
    return amount - amount * pct / 100


class Cart:
    def __init__(self):
        self.items = []

    def add(self, item):
        if item is None:
            raise ValueError("item required")
        self.items.append(item)

    def total(self):
        return compute_subtotal(self.items)

    def names(self):
        return sorted(self.items, key=lambda i: i.name.lower())


def format_price(value):
    return f"${value:.2f}"
'''
BASE_SPAN = '''def first(x):
    y = x + 1
    return y


def second(x):
    z = x * 2
    return z
'''
HEAD_SPAN = '''def first(x):
    y = x + 1
    return y + 1

def second(x, k=2):
    z = x * 2
    return z
'''
BASE_MOVED_FROM = '''def tokenize(text):
    words = text.lower().split()
    cleaned = [w.strip(".,;:!?") for w in words]
    return [w for w in cleaned if w]


def keep():
    return 1
'''
HEAD_MOVED_FROM = '''def keep():
    return 1
'''
BASE_UTIL = '''def clamp(v, lo, hi):
    return max(lo, min(v, hi))
'''
HEAD_UTIL = '''def clamp(v, lo, hi):
    return max(lo, min(v, hi))


def tokenize(text):
    words = text.lower().split()
    cleaned = [w.strip(".,;:!?") for w in words]
    return [w for w in cleaned if w]
'''
BASE_IMPORTS = "import os\n\n\ndef cwd():\n    return os.getcwd()\n"
HEAD_IMPORTS = "import os\nimport sys\n\n\ndef cwd():\n    return os.getcwd()\n"
BASE_OVER = '''export function over(a: string): string;
export function over(a: number): number;
export function over(a: any): any {
  return a;
}
export function other(): number {
  return 1;
}
'''
HEAD_OVER = BASE_OVER.replace(
    "export function over(a: number): number;\n",
    "export function over(a: number): number;\nexport function over(a: boolean): boolean;\n")
BASE_SVC = '''export class Service {
  ids(items: Item[]): string[] {
    return items.map((x) => x.id);
  }

  count(items: Item[]): number {
    return items.length;
  }
}

interface Item { id: string }
'''
HEAD_SVC = BASE_SVC.replace("x.id)", "x.id.trim())")
BASE_GUIDE = '''# Guide
Intro text.

## Install
Run the installer.

## Usage
Call the tool.

### Flags
Use --fast.

## Notes
None.
'''
HEAD_GUIDE = BASE_GUIDE.replace("Call the tool.", "Call the tool twice.")
BASE_PB2 = "# Generated by the protocol buffer compiler.  DO NOT EDIT!\nimport os\n\n\ndef make_request():\n    return {'v': 1}\n"
HEAD_PB2 = BASE_PB2.replace("'v': 1", "'v': 2")
BASE_STUB = "# DO NOT EDIT -- written by gen.sh\n\n\ndef stub():\n    return 1\n"
HEAD_STUB = BASE_STUB.replace("return 1", "return 2")
BASE_SCHEMA = "def schema():\n    return {'a': 1}\n\n\ndef other():\n    return 3\n"
HEAD_SCHEMA = BASE_SCHEMA.replace("'a': 1", "'a': 2")
BASE_BUNDLE = "function a() { return 1; }\nfunction b() { return 2; }\n"
HEAD_BUNDLE = BASE_BUNDLE.replace("return 1", "return 9")
BASE_JSON = '{\n  "name": "x",\n  "debug": false\n}\n'
HEAD_JSON = BASE_JSON.replace("false", "true")
BASE_GO = "package main\n" + "".join(f"x{i} := {i}\n" for i in range(2, 21))
HEAD_GO = BASE_GO.replace("x10 := 10", "x10 := 1000")


def sig(params: str) -> str:
    return hashlib.sha1("".join(params.split()).encode()).hexdigest()[:8]


class Scenario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = Repo()
        r = cls.repo
        r.commit("base", {
            "py/calc.py": BASE_CALC, "py/span.py": BASE_SPAN, "py/moved_from.py": BASE_MOVED_FROM,
            "py/util.py": BASE_UTIL, "py/imports_only.py": BASE_IMPORTS, "ts/over.ts": BASE_OVER,
            "ts/svc.ts": BASE_SVC, "docs/guide.md": BASE_GUIDE, "proto/api_pb2.py": BASE_PB2,
            "tools/stub.py": BASE_STUB, "tools/schema.py": BASE_SCHEMA, "dist/bundle.js": BASE_BUNDLE,
            "config/app.json": BASE_JSON, "lib/main.go": BASE_GO,
            ".gitattributes": "tools/schema.py linguist-generated\n",
        })
        r.git("checkout", "-q", "-b", "feature")
        r.commit("feature", {
            "py/calc.py": HEAD_CALC, "py/span.py": HEAD_SPAN, "py/moved_from.py": HEAD_MOVED_FROM,
            "py/util.py": HEAD_UTIL, "py/imports_only.py": HEAD_IMPORTS, "ts/over.ts": HEAD_OVER,
            "ts/svc.ts": HEAD_SVC, "docs/guide.md": HEAD_GUIDE, "proto/api_pb2.py": HEAD_PB2,
            "tools/stub.py": HEAD_STUB, "tools/schema.py": HEAD_SCHEMA, "dist/bundle.js": HEAD_BUNDLE,
            "config/app.json": HEAD_JSON, "lib/main.go": HEAD_GO,
        })
        cls.res = compute_changed_blocks(r.path, Config(target_branch="main"))

    @classmethod
    def tearDownClass(cls):
        cls.repo.cleanup()

    def one(self, file, **kw):
        hits = [b for b in self.res.blocks if b.file == file and all(getattr(b, k) == v for k, v in kw.items())]
        self.assertEqual(len(hits), 1, f"{file} {kw}: {[(b.id, b.status) for b in self.res.blocks if b.file == file]}")
        return hits[0]

    # ---- the whole output, exactly -------------------------------------------------------------------------
    def test_exact_block_set(self):
        got = {(b.file, b.id, b.status, b.kind) for b in self.res.blocks}
        want = {
            ("py/calc.py", "py/calc.py::", "modified", "file"),
            ("py/calc.py", "py/calc.py::Cart.add", "modified", "method"),
            ("py/calc.py", "py/calc.py::Cart.names", "modified", "method"),
            ("py/calc.py", "py/calc.py::LegacyExporter", "deleted", "class"),
            ("py/calc.py", "py/calc.py::LegacyExporter.export", "deleted", "method"),
            ("py/calc.py", "py/calc.py::LegacyExporter.header", "deleted", "method"),
            ("py/calc.py", "py/calc.py::format_price", "added", "function"),
            ("py/calc.py", "py/calc.py::reduce_by_percent", "moved_renamed", "function"),
            ("py/span.py", "py/span.py::first", "modified", "function"),
            ("py/span.py", "py/span.py::second", "modified", "function"),
            ("py/util.py", "py/util.py::tokenize", "moved_renamed", "function"),
            ("ts/over.ts", f"ts/over.ts::over#sig:{sig('(a: boolean)')}", "added", "function"),
            ("ts/svc.ts", "ts/svc.ts::Service.ids", "modified", "method"),
            ("docs/guide.md", "docs/guide.md::Guide/Usage", "modified", "section"),
            ("proto/api_pb2.py", "proto/api_pb2.py::", "modified", "generated"),
            ("tools/stub.py", "tools/stub.py::", "modified", "generated"),
            ("tools/schema.py", "tools/schema.py::", "modified", "generated"),
            ("dist/bundle.js", "dist/bundle.js::", "modified", "generated"),
            ("config/app.json", "config/app.json::", "modified", "config"),
            ("lib/main.go", "lib/main.go::lines:7-13", "modified", "lines"),
        }
        self.assertEqual(got, want)

    # ---- one test per case in the brief --------------------------------------------------------------------
    def test_base_is_merge_base(self):
        self.assertEqual(self.res.base, self.repo.git("rev-parse", "main"))
        self.assertEqual(self.res.head, self.repo.git("rev-parse", "HEAD"))

    def test_added_function(self):
        b = self.one("py/calc.py", id="py/calc.py::format_price")
        self.assertEqual((b.status, b.kind, b.old_range, b.new_range), ("added", "function", None, (36, 37)))
        self.assertIsNone(b.old_hash)
        self.assertTrue(b.new_hash)

    def test_modified_method(self):
        b = self.one("py/calc.py", id="py/calc.py::Cart.add")
        self.assertEqual((b.status, b.kind, b.old_range, b.new_range), ("modified", "method", (24, 25), (24, 27)))
        self.assertTrue(b.body_changed)
        self.assertNotEqual(b.old_hash, b.new_hash)
        # the enclosing class is NOT touched: only its method's lines changed
        self.assertEqual([b for b in self.res.blocks if b.id == "py/calc.py::Cart"], [])

    def test_deleted_class_gives_one_block_per_declaration(self):
        got = {b.id: (b.status, b.kind, b.old_range, b.new_range) for b in self.res.blocks
               if b.id.startswith("py/calc.py::LegacyExporter")}
        self.assertEqual(got, {
            "py/calc.py::LegacyExporter": ("deleted", "class", (34, 40), None),
            "py/calc.py::LegacyExporter.export": ("deleted", "method", (35, 37), None),
            "py/calc.py::LegacyExporter.header": ("deleted", "method", (39, 40), None),
        })

    def test_function_moved_to_another_file(self):
        b = self.one("py/util.py", id="py/util.py::tokenize")
        self.assertEqual((b.status, b.old_file, b.new_file, b.moved, b.renamed, b.similarity),
                         ("moved_renamed", "py/moved_from.py", "py/util.py", True, False, 1.0))
        self.assertEqual((b.old_id, b.new_id), ("py/moved_from.py::tokenize", "py/util.py::tokenize"))
        self.assertEqual((b.old_range, b.new_range), ((1, 4), (5, 8)))
        self.assertEqual(b.old_hash, b.new_hash)
        self.assertFalse(b.body_changed)
        # nothing else is reported for the file it left
        self.assertEqual([x for x in self.res.blocks if x.file == "py/moved_from.py"], [])

    def test_renamed_function_same_body(self):
        b = self.one("py/calc.py", id="py/calc.py::reduce_by_percent")
        self.assertEqual((b.status, b.old_id, b.new_id, b.moved, b.renamed, b.similarity),
                         ("moved_renamed", "py/calc.py::apply_discount", "py/calc.py::reduce_by_percent",
                          False, True, 1.0))
        self.assertEqual((b.old_range, b.new_range), ((14, 17), (14, 17)))
        self.assertEqual(b.old_hash, b.new_hash)         # the name is not part of the content hash

    def test_new_overload(self):
        blocks = [b for b in self.res.blocks if b.file == "ts/over.ts"]
        self.assertEqual(len(blocks), 1)
        b = blocks[0]
        self.assertEqual((b.status, b.kind, b.new_range, b.old_range), ("added", "function", (3, 3), None))
        self.assertEqual(b.param_sig_digest, sig("(a: boolean)"))
        self.assertEqual(b.id, f"ts/over.ts::over#sig:{sig('(a: boolean)')}")

    def test_module_level_change_is_the_file_level_block(self):
        b = self.one("py/calc.py", id="py/calc.py::")
        self.assertEqual((b.status, b.kind, b.old_range, b.new_range), ("modified", "file", (1, 40), (1, 37)))
        self.assertTrue(b.body_changed)

    def test_change_spanning_two_functions(self):
        a, c = self.one("py/span.py", id="py/span.py::first"), self.one("py/span.py", id="py/span.py::second")
        self.assertEqual((a.status, a.old_range, a.new_range), ("modified", (1, 3), (1, 3)))
        self.assertEqual((c.status, c.old_range, c.new_range), ("modified", (6, 8), (5, 7)))
        self.assertEqual(len([b for b in self.res.blocks if b.file == "py/span.py"]), 2)   # no file-sized block

    def test_edited_markdown_section(self):
        b = self.one("docs/guide.md")
        self.assertEqual((b.id, b.status, b.kind, b.old_range, b.new_range),
                         ("docs/guide.md::Guide/Usage", "modified", "section", (7, 9), (7, 9)))

    def test_generated_files_are_one_block_each(self):
        for f, why in (("proto/api_pb2.py", "path pattern"), ("tools/stub.py", "header"),
                       ("tools/schema.py", "attribute"), ("dist/bundle.js", "path pattern")):
            with self.subTest(file=f):
                b = self.one(f)
                self.assertEqual((b.kind, b.status, b.name_path), ("generated", "modified", ""))
                self.assertEqual(b.old_range[0], 1)
                fc = next(x for x in self.res.files if x.path == f)
                self.assertEqual(fc.mode, "generated")
                self.assertIn(why, fc.reason)

    def test_nested_lambda_change_belongs_to_enclosing_block(self):
        py = self.one("py/calc.py", id="py/calc.py::Cart.names")
        self.assertEqual((py.status, py.old_range, py.new_range), ("modified", (30, 31), (32, 33)))
        ts = self.one("ts/svc.ts", id="ts/svc.ts::Service.ids")      # arrow function inside a TS method
        self.assertEqual((ts.status, ts.kind, ts.old_range, ts.new_range), ("modified", "method", (2, 4), (2, 4)))
        for b in self.res.blocks:
            self.assertNotIn("lambda", b.id)

    def test_imports_are_file_metadata_not_blocks(self):
        self.assertEqual([b for b in self.res.blocks if b.file == "py/imports_only.py"], [])
        fc = next(x for x in self.res.files if x.path == "py/imports_only.py")
        self.assertEqual((fc.imports_old, fc.imports_new, fc.imports_changed),
                         (["import os"], ["import os", "import sys"], True))

    def test_config_and_unknown_grammar(self):
        c = self.one("config/app.json")
        self.assertEqual((c.kind, c.old_range, c.new_range), ("config", (1, 4), (1, 4)))
        g = self.one("lib/main.go")                                  # line 10 changed -> 10 +/- 3
        self.assertEqual((g.kind, g.old_range, g.new_range), ("lines", (7, 13), (7, 13)))
        self.assertNotEqual(g.old_hash, g.new_hash)

    def test_unchanged_files_and_blocks_are_not_reported(self):
        self.assertEqual({b.file for b in self.res.blocks} & {".gitattributes"}, set())
        ids = {b.id for b in self.res.blocks}
        for untouched in ("py/calc.py::compute_subtotal", "py/calc.py::Cart", "py/calc.py::Cart.total",
                          "py/calc.py::Cart.__init__", "ts/over.ts::other", "py/moved_from.py::keep"):
            self.assertNotIn(untouched, ids)

    def test_both_hashes_and_ranges_on_every_block(self):
        for b in self.res.blocks:
            if b.status in ("modified", "moved_renamed"):
                self.assertTrue(b.old_hash and b.new_hash and b.old_range and b.new_range, b)
            if b.status == "added":
                self.assertTrue(b.new_hash and b.new_range and not b.old_range, b)
            if b.status == "deleted":
                self.assertTrue(b.old_hash and b.old_range and not b.new_range, b)
            self.assertEqual(b.file, b.new_file or b.old_file)


class Edges(unittest.TestCase):
    def setUp(self):
        self.repo = Repo()
        self.addCleanup(self.repo.cleanup)

    def test_empty_repository_uses_the_empty_tree(self):
        self.repo.write({"a.py": "def f():\n    return 1\n", "README.md": "# T\ntext\n"})
        self.repo.git("add", "-A")
        res = compute_changed_blocks(self.repo.path)
        self.assertEqual(res.base, "4b825dc642cb6eb9a060e54bf8d69288fbee4904")
        self.assertEqual({(b.id, b.status) for b in res.blocks},
                         {("a.py::f", "added"), ("README.md::T", "added")})

    def test_base_is_merge_base_not_target_tip(self):
        r = self.repo
        r.commit("base", {"a.py": "def a():\n    return 1\n", "b.py": "def b():\n    return 1\n"})
        base = r.git("rev-parse", "HEAD")
        r.git("checkout", "-q", "-b", "feature")
        r.commit("feat", {"a.py": "def a():\n    return 2\n"})
        r.git("checkout", "-q", "main")
        r.commit("main moves on", {"b.py": "def b():\n    return 99\n"})
        r.git("checkout", "-q", "feature")
        res = compute_changed_blocks(r.path, Config(target_branch="main"))
        self.assertEqual(res.base, base)
        self.assertEqual([(b.id, b.status) for b in res.blocks], [("a.py::a", "modified")])
        # configurable: an explicit base overrides the merge-base
        res2 = compute_changed_blocks(r.path, Config(base=r.git("rev-parse", "main")))
        self.assertEqual({b.id for b in res2.blocks}, {"a.py::a", "b.py::b"})

    def test_missing_target_branch_is_an_error(self):
        self.repo.commit("base", {"a.py": "x = 1\n"})
        with self.assertRaises(GitError):
            compute_changed_blocks(self.repo.path, Config(target_branch="nope"))

    def test_file_rename_detected_by_git(self):
        r = self.repo
        old = "def keep(a):\n    b = a + 1\n    return b * 2\n\n\ndef tweak(a):\n    return a - 1\n"
        r.commit("base", {"pkg/old_name.py": old})
        r.git("checkout", "-q", "-b", "feature")
        r.git("mv", "pkg/old_name.py", "pkg/new_name.py")
        r.commit("rename+edit", {"pkg/new_name.py": old.replace("a - 1", "a - 2")})
        res = compute_changed_blocks(r.path)
        (fc,) = res.files
        self.assertEqual((fc.status, fc.old_path, fc.path), ("R", "pkg/old_name.py", "pkg/new_name.py"))
        got = {b.new_id: (b.status, b.old_id, b.body_changed) for b in res.blocks}
        self.assertEqual(got, {
            "pkg/new_name.py::keep": ("moved_renamed", "pkg/old_name.py::keep", False),
            "pkg/new_name.py::tweak": ("moved_renamed", "pkg/old_name.py::tweak", True),
        })

    def test_near_match_rename_respects_threshold(self):
        r = self.repo
        body = "".join(f"    v{i} = compute(item, {i})\n" for i in range(12)) + "    return v0 + v11\n"
        r.commit("base", {"m.py": f"def old_name(item):\n{body}"})
        r.git("checkout", "-q", "-b", "feature")
        r.commit("rename+tiny edit", {"m.py": f"def new_name(item):\n{body.replace('v11', 'v10')}"})
        near = compute_changed_blocks(r.path, Config(similarity_threshold=0.8))
        (b,) = near.blocks
        self.assertEqual((b.status, b.old_id, b.new_id, b.body_changed), ("moved_renamed", "m.py::old_name", "m.py::new_name", True))
        self.assertTrue(0.8 <= b.similarity < 1.0)
        exact = compute_changed_blocks(r.path, Config(similarity_threshold=1.0))
        self.assertEqual({(x.id, x.status) for x in exact.blocks},
                         {("m.py::old_name", "deleted"), ("m.py::new_name", "added")})

    def test_deleted_and_added_files(self):
        r = self.repo
        r.commit("base", {"gone.ts": "export function gone(): number {\n  return 1;\n}\n", "keep.py": "x = 1\n"})
        r.git("checkout", "-q", "-b", "feature")
        r.commit("f", {"gone.ts": None, "fresh.tsx": "export const App = () => <div>hi</div>;\n"})
        res = compute_changed_blocks(r.path)
        self.assertEqual({(b.id, b.status, b.kind) for b in res.blocks},
                         {("gone.ts::gone", "deleted", "function"), ("fresh.tsx::App", "added", "function")})

    def test_typescript_kinds_are_refined(self):
        r = self.repo
        r.commit("base", {"t.ts": "export const keep = 1;\n"})
        r.git("checkout", "-q", "-b", "feature")
        r.commit("f", {"t.ts": "export const keep = 1;\n"
                               "export interface I { a: number }\nexport type T = string;\n"
                               "export enum E { A, B }\nexport class C { m() { return 1; } }\n"})
        res = compute_changed_blocks(r.path)
        self.assertEqual({b.id: b.kind for b in res.blocks},
                         {"t.ts::I": "interface", "t.ts::T": "type", "t.ts::E": "enum", "t.ts::C": "class",
                          "t.ts::C.m": "method"})

    def test_markdown_fenced_headings_and_duplicates(self):
        r = self.repo
        base = "# A\ntext\n\n```\n# not a heading\n```\n\n## B\none\n"
        r.commit("base", {"d.md": base})
        r.git("checkout", "-q", "-b", "feature")
        r.commit("f", {"d.md": base.replace("one", "two")})
        res = compute_changed_blocks(r.path)
        self.assertEqual([(b.id, b.status, b.new_range) for b in res.blocks], [("d.md::A/B", "modified", (8, 9))])


if __name__ == "__main__":
    unittest.main()
