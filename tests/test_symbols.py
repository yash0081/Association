"""Phase 6: internal/external tags and the symbol table.

Virtual repos (RepoSnapshot.from_files, no git) cover every import style; one git repo checks the base+PR overlay.
Expected tags, lines and lookups are written by hand from the file texts below (line numbers counted from them).

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from changes import gitio  # noqa: E402
from symbols import (IndexConfig, ModuleResolver, ParseCache, RepoSnapshot, SymbolIndex,  # noqa: E402
                     UnresolvedImport, classify_unresolved_imports)

try:
    from test_changes import Repo  # noqa: E402
except ImportError:  # pragma: no cover
    from tests.test_changes import Repo  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------
PY_MAIN = '''from . import helpers
from .models import User
from app.config import SETTINGS
import requests
from fastapi import APIRouter
from .nothere import ghost
from app.ghost import phantom
from mylib.core import work
import shared_utils.util

router = APIRouter()
session = router.make()


def build(name):
    user = User(name)
    helpers.run(user)
    router.get("/x")
    requests.get("http://x")
    return work(SETTINGS)
'''
PY_FILES = {
    "pyproject.toml": '[tool.uv.workspace]\nmembers = ["packages/*"]\n',
    "app/__init__.py": '"""App."""\n',
    "app/config.py": 'SETTINGS = {"debug": True}\n',
    "app/helpers.py": "def run(x):\n    return x\n\n\ndef get(key):\n    return key\n",
    "app/models.py": "class User:\n    def __init__(self, name):\n        self.name = name\n",
    "app/main.py": PY_MAIN,
    "src/mylib/__init__.py": '"""mylib."""\n',
    "src/mylib/core.py": "def work(cfg):\n    return cfg\n",
    "packages/shared/pyproject.toml": '[project]\nname = "shared-utils"\n',
    "packages/shared/src/shared_utils/__init__.py": '"""shared."""\n',
    "packages/shared/src/shared_utils/util.py": "def slugify(s):\n    return s\n",
}

JS_MAIN = '''import { Store } from "@app/store";
import { fmt } from "@lib";
import { clean } from "./util";
import React from "react";
import { Ghost } from "@app/ghost";
import { Button } from "@acme/ui";
import { Icon } from "@acme/ui/src/icon";
import express from "express";

const app = express();
const router = express.Router();
const store = new Store();

export function boot(key: string) {
  store.get(key);
  app.get("/", () => 1);
  router.use(clean(key));
  return fmt(key) + Button();
}
'''
JS_FILES = {
    "package.json": '{"name": "root", "private": true, "workspaces": ["packages/*"]}',
    "tsconfig.json": '''{
  // path aliases
  "compilerOptions": {
    "baseUrl": ".",
    "paths": {
      "@app/*": ["src/app/*"],
      "@lib": ["src/lib/index.ts"],   /* trailing comma on purpose */
    },
  },
}''',
    "src/app/store.ts": "export class Store {\n  get(key: string) { return key; }\n}\n",
    "src/lib/index.ts": "export function fmt(x: string) { return x; }\n",
    "src/util.ts": "export function clean(x: string) { return x; }\n",
    "src/main.ts": JS_MAIN,
    "packages/ui/package.json": '{"name": "@acme/ui", "main": "src/index.ts"}',
    "packages/ui/src/index.ts": 'export { Button } from "./button";\n',
    "packages/ui/src/button.ts": "export function Button() { return 1; }\n",
    "packages/ui/src/icon.ts": "export function Icon() { return 2; }\n",
    "packages/web/package.json": '{"name": "@acme/web"}',
    "packages/web/src/app.ts": 'import { Button } from "@acme/ui";\nexport const run = () => Button();\n',
}


def tags(index, file):
    return {n: (v["module"], v["tag"]) for n, v in index.tags_of(file).as_dict().items()}


class Tagging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.py = SymbolIndex.build(RepoSnapshot.from_files(PY_FILES))
        cls.js = SymbolIndex.build(RepoSnapshot.from_files(JS_FILES))

    def test_python_tags(self):
        self.assertEqual(tags(self.py, "app/main.py"), {
            "helpers": (".", "internal"),                      # relative import
            "User": (".models", "internal"),                   # relative import
            "SETTINGS": ("app.config", "internal"),            # absolute import of a top-level repo package
            "requests": ("requests", "external"),              # third party
            "APIRouter": ("fastapi", "external"),
            "ghost": (".nothere", "unknown"),                  # relative import that resolves nowhere
            "phantom": ("app.ghost", "unknown"),               # `app` is a repo package, `app.ghost` is missing
            "work": ("mylib.core", "internal"),                # src/ layout
            "shared_utils": ("shared_utils.util", "internal"),  # uv workspace member
            "router": ("fastapi", "external"),                 # router = APIRouter()
            "session": ("fastapi", "external"),                # session = router.make()  (chain)
        })

    def test_python_resolution_paths_and_how(self):
        n = self.py.tags_of("app/main.py").names
        self.assertEqual((n["helpers"].path, n["helpers"].how), ("app/helpers.py", "relative"))
        self.assertEqual((n["User"].path, n["User"].how), ("app/models.py", "relative"))
        self.assertEqual((n["SETTINGS"].path, n["SETTINGS"].how), ("app/config.py", "root"))
        self.assertEqual((n["work"].path, n["work"].how), ("src/mylib/core.py", "src"))
        self.assertEqual((n["shared_utils"].path, n["shared_utils"].how),
                         ("packages/shared/src/shared_utils/util.py", "workspace"))
        self.assertEqual((n["router"].via, n["session"].via, n["APIRouter"].via), ("alias", "alias", "import"))
        self.assertIsNone(n["requests"].path)

    def test_every_specifier_is_listed_per_file(self):
        mods = {(m.module, m.tag) for m in self.py.tags_of("app/main.py").modules}
        self.assertIn((".nothere", "unknown"), mods)
        self.assertIn(("requests", "external"), mods)

    def test_js_tags(self):
        self.assertEqual(tags(self.js, "src/main.ts"), {
            "Store": ("@app/store", "internal"),               # tsconfig paths alias with *
            "fmt": ("@lib", "internal"),                       # tsconfig paths alias, exact (jsonc: comments, trailing commas)
            "clean": ("./util", "internal"),                   # relative
            "React": ("react", "external"),                    # third party
            "Ghost": ("@app/ghost", "unknown"),                # alias matched, no such file
            "Button": ("@acme/ui", "internal"),                # monorepo workspace package
            "Icon": ("@acme/ui/src/icon", "internal"),         # workspace package sub-path
            "express": ("express", "external"),
            "app": ("express", "external"),                    # const app = express()
            "router": ("express", "external"),                 # const router = express.Router()
        })                                                     # `store = new Store()` is internal-created: not tagged

    def test_js_resolution_paths_and_how(self):
        n = self.js.tags_of("src/main.ts").names
        self.assertEqual((n["Store"].path, n["Store"].how), ("src/app/store.ts", "alias"))
        self.assertEqual((n["fmt"].path, n["fmt"].how), ("src/lib/index.ts", "alias"))
        self.assertEqual((n["clean"].path, n["clean"].how), ("src/util.ts", "relative"))
        self.assertEqual((n["Button"].path, n["Button"].how), ("packages/ui/src/index.ts", "workspace"))
        self.assertEqual((n["Icon"].path, n["Icon"].how), ("packages/ui/src/icon.ts", "workspace"))
        self.assertEqual(tags(self.js, "packages/web/src/app.ts"), {"Button": ("@acme/ui", "internal")})

    def test_python_files_without_imports_have_no_tags(self):
        self.assertEqual(tags(self.py, "app/models.py"), {})


class ResolverRules(unittest.TestCase):
    def resolver(self, files):
        return ModuleResolver(RepoSnapshot.from_files({p: "" if c is None else c for p, c in files.items()}))

    def test_pnpm_workspace_with_exclusion(self):
        r = self.resolver({
            "pnpm-workspace.yaml": "packages:\n  - 'apps/*'  # apps\n  - '!apps/legacy'\n",
            "apps/web/package.json": '{"name": "web-app", "main": "index.ts"}', "apps/web/index.ts": "",
            "apps/legacy/package.json": '{"name": "legacy"}', "libs/x.ts": "",
        })
        a = r.resolve_js("web-app", "libs/x.ts")
        self.assertEqual((a.tag, a.path, a.how), ("internal", "apps/web/index.ts", "workspace"))
        self.assertEqual(r.resolve_js("legacy", "libs/x.ts").tag, "external")     # excluded from the workspace
        self.assertEqual(r.resolve_js("web-app/nope", "libs/x.ts").tag, "unknown")

    def test_tsconfig_extends_and_jsconfig_without_baseurl(self):
        r = self.resolver({
            "tsconfig.json": '{"extends": "./tsconfig.base.json"}',
            "tsconfig.base.json": '{"compilerOptions": {"baseUrl": "src", "paths": {"~/*": ["*"]}}}',
            "src/a/b.js": "", "src/x.js": "",
            "web/jsconfig.json": '{"compilerOptions": {"paths": {"#c/*": ["./components/*"]}}}',
            "web/components/Card.jsx": "", "web/page.js": "",
        })
        self.assertEqual(r.resolve_js("~/a/b", "src/x.js").path, "src/a/b.js")
        self.assertEqual(r.resolve_js("a/b", "src/x.js").how, "baseurl")           # baseUrl lookup of a bare name
        c = r.resolve_js("#c/Card", "web/page.js")
        self.assertEqual((c.tag, c.path, c.how), ("internal", "web/components/Card.jsx", "alias"))

    def test_relative_js_forms(self):
        r = self.resolver({"a/x.ts": "", "a/util.ts": "", "a/dir/index.ts": "", "a/data.json": "{}"})
        for spec, path in (("./util", "a/util.ts"), ("./util.js", "a/util.ts"),       # ts source behind a .js specifier
                           ("./dir", "a/dir/index.ts"), ("./data.json", "a/data.json")):
            self.assertEqual(r.resolve_js(spec, "a/x.ts").path, path, spec)
        self.assertEqual(r.resolve_js("./missing", "a/x.ts").tag, "unknown")
        self.assertEqual(r.resolve_js("../../up", "a/x.ts").tag, "unknown")
        self.assertEqual(r.resolve_js(None, "a/x.ts").tag, "unknown")                # import(variable)
        self.assertEqual(r.resolve_js("node:fs", "a/x.ts").tag, "external")

    def test_go_work(self):
        r = self.resolver({
            "go.work": "go 1.21\nuse (\n\t./svc\n\t./lib\n)\n",
            "svc/go.mod": "module example.com/acme/svc\n", "lib/go.mod": "module example.com/acme/lib\n",
            "svc/internal/x/x.go": "package x\n", "other/go.mod": "module example.com/solo\n",
        })
        a = r.resolve_go("example.com/acme/svc/internal/x")
        self.assertEqual((a.tag, a.path, a.how), ("internal", "svc/internal/x", "workspace"))
        self.assertEqual(r.resolve_go("example.com/acme/svc/missing").tag, "unknown")
        self.assertEqual(r.resolve_go("github.com/foo/bar").tag, "external")
        self.assertEqual(r.resolve_go("example.com/solo").how, "go.mod")           # a go.mod outside go.work

    def test_python_roots_only_non_package_dirs(self):
        r = self.resolver({
            "scripts/run.py": "", "scripts/helper.py": "",                          # scripts/ is a plain directory
            "pkg/__init__.py": "", "pkg/a.py": "", "pkg/b.py": "",
        })
        self.assertEqual(r.resolve_python("helper", "scripts/run.py").how, "ancestor_root")
        self.assertEqual(r.resolve_python("b", "pkg/a.py").tag, "external")         # pkg/ is a package, not a root
        self.assertEqual(r.resolve_python(".b", "pkg/a.py").path, "pkg/b.py")
        self.assertEqual(r.resolve_python("..x", "pkg/a.py").tag, "unknown")        # climbs above the repo root
        self.assertEqual(r.resolve_python(None, "pkg/a.py").tag, "unknown")         # importlib.import_module(var)
        self.assertEqual(r.resolve_python("os.path", "pkg/a.py").tag, "external")

    def test_dynamic_imports_are_unknown(self):
        ix = SymbolIndex.build(RepoSnapshot.from_files({
            "a.py": "import importlib\n\n\ndef f(name):\n    return importlib.import_module(name)\n",
            "b.ts": "export const load = (n: string) => import(n);\n",
        }))
        for f in ("a.py", "b.ts"):
            self.assertIn((None, "unknown"), {(m.module, m.tag) for m in ix.tags_of(f).modules}, f)


class Classifier(unittest.TestCase):
    def test_default_returns_unknown(self):
        items = [UnresolvedImport("a.py", "x", ".y", 1, "r", "python")] * 3
        self.assertEqual(classify_unresolved_imports(items), ["unknown"] * 3)

    def test_called_once_in_bulk_and_labels_applied(self):
        calls = []

        def classifier(items):
            calls.append([(u.file, u.name, u.module) for u in items])
            return ["internal" if u.module == ".nothere" else "unknown" for u in items]

        ix = SymbolIndex.build(RepoSnapshot.from_files(PY_FILES), classifier=classifier)
        self.assertEqual(len(calls), 1)
        self.assertEqual(sorted(calls[0]), [("app/main.py", "ghost", ".nothere"), ("app/main.py", "phantom", "app.ghost")])
        self.assertEqual(ix.tags_of("app/main.py").names["ghost"].tag, "internal")
        self.assertEqual(ix.tags_of("app/main.py").names["ghost"].via, "classifier")
        self.assertEqual(ix.tags_of("app/main.py").names["phantom"].tag, "unknown")

    def test_bad_labels_rejected(self):
        snap = RepoSnapshot.from_files(PY_FILES)
        with self.assertRaises(ValueError):
            SymbolIndex.build(snap, classifier=lambda items: ["maybe"] * len(items))
        with self.assertRaises(ValueError):
            SymbolIndex.build(snap, classifier=lambda items: [])


class Symbols(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.py = SymbolIndex.build(RepoSnapshot.from_files(PY_FILES))
        cls.js = SymbolIndex.build(RepoSnapshot.from_files(JS_FILES))

    def test_definitions(self):
        self.assertEqual(self.py.definitions_of("User"), [("app/models.py::User", "app/models.py", 1)])
        self.assertEqual(self.py.definitions_of("get"), [("app/helpers.py::get", "app/helpers.py", 5)])
        self.assertEqual(self.py.definitions_of("work"), [("src/mylib/core.py::work", "src/mylib/core.py", 1)])
        self.assertEqual(self.js.definitions_of("Button"),
                         [("packages/ui/src/button.ts::Button", "packages/ui/src/button.ts", 1)])
        self.assertEqual(self.js.definitions_of("get"),
                         [("src/app/store.ts::Store.get", "src/app/store.ts", 2)])
        self.assertEqual(self.py.definitions_of("nope"), [])
        for name, defs in self.py.definitions.items():
            self.assertTrue(all(d.name_path.rsplit(".", 1)[-1] == name for d in defs))

    def test_mentions_are_enclosing_block_and_line(self):
        self.assertEqual(self.py.mentions_of("run"), [("app/main.py::build", 17)])
        self.assertEqual(self.py.mentions_of("User"), [("app/main.py::build", 16)])
        self.assertEqual(self.py.mentions_of("work"), [("app/main.py::build", 20)])
        self.assertEqual(self.py.mentions_of("get"), [("app/main.py::build", 18), ("app/main.py::build", 19)])
        # module-level code is enclosed by the file-level block
        self.assertEqual(self.py.mentions_of("APIRouter"), [("app/main.py::", 11)])
        self.assertEqual(self.js.mentions_of("Store"), [("src/main.ts::", 12)])
        self.assertEqual(sorted(self.js.mentions_of("get")), [("src/main.ts::boot", 15), ("src/main.ts::boot", 16)])

    def test_reverse_index(self):
        (c,) = self.py.callers_of("app/models.py::User")
        self.assertEqual((c.mention.block_id, c.mention.line, c.match, c.candidates), ("app/main.py::build", 16, "import", 1))
        (c,) = self.py.callers_of("app/helpers.py::run")
        self.assertEqual((c.mention.block_id, c.mention.line, c.mention.receiver, c.match),
                         ("app/main.py::build", 17, "helpers", "import"))
        (c,) = self.py.callers_of("src/mylib/core.py::work")
        self.assertEqual((c.mention.block_id, c.mention.line, c.match), ("app/main.py::build", 20, "import"))
        self.assertEqual(self.py.callers_of("app/models.py::User.__init__"), [])
        self.assertEqual(self.py.callers_of("no/such::block"), [])

    def test_external_names_never_reach_the_reverse_index(self):
        # router.get("/x") (alias of an external) and requests.get(...) mention `get`; the repo's own `get`
        # in app/helpers.py is called by neither
        self.assertEqual(len(self.py.mentions_of("get")), 2)
        self.assertEqual({m.origin for m in self.py.mentions["get"]}, {"external"})
        self.assertEqual(self.py.callers_of("app/helpers.py::get"), [])
        # same in JS: app.get("/") is express (external), store.get(key) is a local variable (name-based)
        (c,) = self.js.callers_of("src/app/store.ts::Store.get")
        self.assertEqual((c.mention.block_id, c.mention.line, c.match, c.candidates), ("src/main.ts::boot", 15, "name", 1))
        self.assertEqual({(m.line, m.origin) for m in self.js.mentions["get"]}, {(15, None), (16, "external")})

    def test_js_reverse_index_follows_imports_and_reexports(self):
        (c,) = self.js.callers_of("src/lib/index.ts::fmt")
        self.assertEqual((c.mention.line, c.match), (18, "import"))
        (c,) = self.js.callers_of("src/util.ts::clean")
        self.assertEqual((c.mention.line, c.match), (17, "import"))
        # `@acme/ui` resolves to index.ts, which re-exports from ./button: scoped to that package directory
        callers = {(c.mention.file, c.mention.line, c.match) for c in self.js.callers_of("packages/ui/src/button.ts::Button")}
        self.assertEqual(callers, {("src/main.ts", 18, "import"), ("packages/web/src/app.ts", 2, "import")})
        (c,) = self.js.callers_of("src/app/store.ts::Store")
        self.assertEqual((c.mention.block_id, c.mention.line, c.match), ("src/main.ts::", 12, "import"))

    def test_same_file_calls_are_exact(self):
        ix = SymbolIndex.build(RepoSnapshot.from_files({"m.py": "def a():\n    return 1\n\n\ndef b():\n    return a()\n"}))
        (c,) = ix.callers_of("m.py::a")
        self.assertEqual((c.mention.block_id, c.mention.line, c.match), ("m.py::b", 6, "exact"))

    def test_ambiguous_name_lists_every_candidate(self):
        ix = SymbolIndex.build(RepoSnapshot.from_files({
            "a/util.py": "def helper(x):\n    return x\n", "b/util.py": "def helper(x):\n    return x\n",
            "c/main.py": "def run():\n    return helper(3)\n"}))
        ca, cb = ix.callers_of("a/util.py::helper"), ix.callers_of("b/util.py::helper")
        self.assertEqual([(c.mention.block_id, c.match, c.candidates) for c in ca + cb],
                         [("c/main.py::run", "name", 2)] * 2)

    def test_excluded_paths(self):
        ix = SymbolIndex.build(RepoSnapshot.from_files({
            "node_modules/x/index.js": "export function dep() {}\n", "dist/out.js": "function gen() {}\n",
            "api_pb2.py": "def msg():\n    return 1\n", "real.py": "def real():\n    return 1\n"}))
        self.assertEqual(sorted(ix.records), ["real.py"])
        ix2 = SymbolIndex.build(RepoSnapshot.from_files({"dist/out.js": "function gen() {}\n"}),
                                cfg=IndexConfig(exclude_generated_paths=False))
        self.assertEqual(sorted(ix2.records), ["dist/out.js"])


class Cache(unittest.TestCase):
    def test_only_the_changed_file_is_reprocessed(self):
        cache = ParseCache()
        first = SymbolIndex.build(RepoSnapshot.from_files(PY_FILES), cache=cache)
        indexable = sorted(first.records)
        self.assertEqual(sorted(first.stats.parsed), indexable)
        self.assertEqual(first.stats.cached, [])

        again = SymbolIndex.build(RepoSnapshot.from_files(PY_FILES), cache=cache)
        self.assertEqual(again.stats.parsed, [])
        self.assertEqual(sorted(again.stats.cached), indexable)

        changed = dict(PY_FILES, **{"app/helpers.py": PY_FILES["app/helpers.py"] + "\n\ndef extra():\n    return 2\n"})
        third = SymbolIndex.build(RepoSnapshot.from_files(changed), cache=cache)
        self.assertEqual(third.stats.parsed, ["app/helpers.py"])
        self.assertEqual(len(third.stats.cached), len(indexable) - 1)
        self.assertEqual(third.definitions_of("extra"), [("app/helpers.py::extra", "app/helpers.py", 9)])
        # untouched files give identical results whether parsed or cached
        self.assertEqual(third.mentions_of("run"), first.mentions_of("run"))

    def test_non_file_local_results_follow_other_files_without_reparsing(self):
        """Adding app/nothere.py turns main.py's `ghost` import from unknown to internal; main.py stays cached."""
        cache = ParseCache()
        before = SymbolIndex.build(RepoSnapshot.from_files(PY_FILES), cache=cache)
        self.assertEqual(before.tags_of("app/main.py").names["ghost"].tag, "unknown")
        after = SymbolIndex.build(RepoSnapshot.from_files(dict(PY_FILES, **{"app/nothere.py": "ghost = 1\n"})), cache=cache)
        self.assertEqual(after.stats.parsed, ["app/nothere.py"])
        self.assertEqual(after.tags_of("app/main.py").names["ghost"].tag, "internal")

    def test_cache_survives_a_new_process(self):
        with tempfile.TemporaryDirectory() as d:
            SymbolIndex.build(RepoSnapshot.from_files(PY_FILES), cache=ParseCache(d))
            self.assertTrue(list(Path(d).glob("*.json")))
            warm = SymbolIndex.build(RepoSnapshot.from_files(PY_FILES), cache=ParseCache(d))       # fresh object
            self.assertEqual(warm.stats.parsed, [])
            self.assertEqual(warm.definitions_of("User"), [("app/models.py::User", "app/models.py", 1)])
            self.assertEqual(warm.tags_of("app/main.py").names["router"].tag, "external")

    def test_cache_key_is_path_and_content(self):
        cache = ParseCache()
        SymbolIndex.build(RepoSnapshot.from_files({"a.py": "def f():\n    return 1\n"}), cache=cache)
        moved = SymbolIndex.build(RepoSnapshot.from_files({"b.py": "def f():\n    return 1\n"}), cache=cache)
        self.assertEqual(moved.stats.parsed, ["b.py"])                      # block ids carry the path
        self.assertEqual(moved.definitions_of("f"), [("b.py::f", "b.py", 1)])

    def test_one_failing_file_is_reported_not_fatal(self):
        import symbols.table as table
        real = table.build_record

        def flaky(path, sha, data):
            if path == "bad.py":
                raise RuntimeError("boom")
            return real(path, sha, data)
        table.build_record = flaky
        self.addCleanup(setattr, table, "build_record", real)
        ix = SymbolIndex.build(RepoSnapshot.from_files({"ok.py": "def a():\n    return 1\n", "bad.py": "x = 1\n"}))
        self.assertEqual(sorted(ix.records), ["ok.py"])
        self.assertEqual(ix.stats.errors, {"bad.py": "RuntimeError: boom"})

    def test_module_level_decorator_call_belongs_to_the_decorated_block(self):
        ix = SymbolIndex.build(RepoSnapshot.from_files({
            "svc.py": "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n@router.get(\"/x\")\ndef handler():\n    return 1\n"}))
        self.assertEqual(ix.mentions_of("get"), [("svc.py::handler", 6)])
        self.assertEqual(ix.mentions_of("APIRouter"), [("svc.py::", 3)])
        self.assertEqual(ix.mentions["get"][0].origin, "external")


class Overlay(unittest.TestCase):
    def test_base_commit_with_pr_changes_overlaid(self):
        r = Repo()
        self.addCleanup(r.cleanup)
        r.commit("base", {"a.py": "def one():\n    return 1\n", "b.py": "def two():\n    return 2\n",
                          "c.py": "def three():\n    return 3\n", "lib.py": "def untouched():\n    return 0\n"})
        base_sha = {p: gitio.list_tree(r.path, "HEAD")[p] for p in ("lib.py", "b.py")}
        r.git("checkout", "-q", "-b", "feature")
        r.git("mv", "b.py", "b2.py")
        r.commit("pr", {"a.py": "def one():\n    return 1\n\n\ndef one_more():\n    return 11\n",
                        "d.py": "def four():\n    return 4\n", "c.py": None})
        revs = gitio.resolve_revs(r.path, "main")
        snap = RepoSnapshot.from_git(r.path, revs)
        self.assertEqual(snap.paths, ["a.py", "b2.py", "d.py", "lib.py"])             # c.py deleted, b.py renamed
        self.assertEqual(snap.overlaid, frozenset({"a.py", "b2.py", "d.py"}))        # lib.py comes from the base commit
        self.assertEqual(snap.sha("lib.py"), base_sha["lib.py"])
        self.assertEqual(snap.sha("b2.py"), base_sha["b.py"])                          # rename keeps the blob
        ix = SymbolIndex.build(snap)
        self.assertEqual(ix.definitions_of("one_more"), [("a.py::one_more", "a.py", 5)])
        self.assertEqual(ix.definitions_of("four"), [("d.py::four", "d.py", 1)])
        self.assertEqual(ix.definitions_of("two"), [("b2.py::two", "b2.py", 1)])
        self.assertEqual(ix.definitions_of("untouched"), [("lib.py::untouched", "lib.py", 1)])
        self.assertEqual(ix.definitions_of("three"), [])

    def test_empty_repository(self):
        r = Repo()
        self.addCleanup(r.cleanup)
        r.write({"x.py": "def x():\n    return 1\n"})
        r.git("add", "-A")
        snap = RepoSnapshot.from_git(r.path, gitio.resolve_revs(r.path))
        self.assertEqual(SymbolIndex.build(snap).definitions_of("x"), [("x.py::x", "x.py", 1)])


if __name__ == "__main__":
    unittest.main()
