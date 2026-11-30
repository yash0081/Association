"""Phase 9: per-block facts, manifests, hubs and triggers (facts/), on the fixture repo of tests/fixtures_facts.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from changes.engine import ChangedBlock  # noqa: E402
from context import find_context  # noqa: E402
from edges import build_edges  # noqa: E402
from facts import HubConfig, KINDS, TriggerConfig, analyze_facts  # noqa: E402
from facts.manifests import CmdRef, refs_from_command, refs_from_tokens  # noqa: E402
from fixtures_facts import FILES, LOGGER_USERS  # noqa: E402
from symbols import IndexConfig, RepoSnapshot, SymbolIndex  # noqa: E402


def build(files, **kw):
    ix = SymbolIndex.build(RepoSnapshot.from_files(files), **kw)
    g = build_edges(ix)
    return ix, g, analyze_facts(ix, g)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ix, cls.g, cls.f = build(FILES)

    def triggers(self, block_id, level=None):
        return [t for t in self.f.triggers.of(block_id) if level in (None, t.level)]

    def trigger(self, block_id, source, level=None):
        hit = [t for t in self.triggers(block_id, level) if t.source == source]
        self.assertEqual(len(hit), 1, f"{block_id} {source}: {[(t.level, t.source) for t in self.triggers(block_id)]}")
        return hit[0]

    def no_trigger(self, block_id):
        self.assertEqual([], self.triggers(block_id), block_id)


class TestBlockFacts(Base):
    def test_decorators_and_external_root(self):
        b = self.f.blocks["svc/api.py::list_items"]
        self.assertEqual(1, len(b.decorators))
        d = b.decorators[0]
        self.assertEqual(('app.get("/items")', "app", True), (d.text, d.root, d.external))     # app = FastAPI(): external
        c = self.f.blocks["svc/cli.py::main"].decorators[0]
        self.assertEqual(("click.command()", "click", True), (c.text, c.root, c.external))
        self.assertEqual((), self.f.blocks["svc/log.py::get_logger"].decorators)

    def test_non_external_decorator_root(self):
        _, _, f = build({"m.py": "def deco(f):\n    return f\n\n\n@deco\ndef g():\n    pass\n\n\n@staticmethod\ndef h():\n    pass\n"})
        self.assertFalse(f.blocks["m.py::g"].decorators[0].external)          # same-file decorator
        self.assertEqual(("staticmethod", False), (f.blocks["m.py::h"].decorators[0].text, f.blocks["m.py::h"].decorators[0].external))

    def test_exported_python(self):
        _, _, f = build({"a.py": "def pub():\n    pass\n\n\ndef _priv():\n    pass\n\n\nclass C:\n    def m(self):\n        pass\n",
                         "b.py": "__all__ = [\"listed\"]\n\n\ndef listed():\n    pass\n\n\ndef unlisted():\n    pass\n"})
        self.assertEqual([True, False, True, False], [f.blocks[i].exported for i in
                                                       ("a.py::pub", "a.py::_priv", "a.py::C", "a.py::C.m")])   # members: no
        self.assertEqual([True, False], [f.blocks["b.py::listed"].exported, f.blocks["b.py::unlisted"].exported])

    def test_exported_js_ts(self):
        _, _, f = build({"x.ts": "export const a = () => 1;\nexport function b() {}\nfunction c() {}\nfunction d() {}\nexport { d };\n"
                                 "export default function e() {}\nexport class K {\n  m() {}\n}\n"})
        got = {n: f.blocks[f"x.ts::{n}"].exported for n in ("a", "b", "c", "d", "e", "K", "K.m")}
        self.assertEqual({"a": True, "b": True, "c": False, "d": True, "e": True, "K": True, "K.m": False}, got)

    def test_signature(self):
        self.assertEqual("def list_items()", self.f.blocks["svc/api.py::list_items"].signature)
        _, _, f = build({"s.py": "def f(a: int, *, b: str = 'x') -> dict:\n    return {}\n",
                         "s.ts": "export function g<T>(a: T, b = 1): Promise<T> {\n  return a;\n}\nexport const h = (x: number) => x;\n"})
        self.assertEqual("def f(a: int, *, b: str = 'x') -> dict", f.blocks["s.py::f"].signature)
        self.assertEqual("function g<T>(a: T, b = 1): Promise<T>", f.blocks["s.ts::g"].signature.replace("\n", " "))
        self.assertTrue(f.blocks["s.ts::h"].signature.startswith("const h = (x: number) =>"))   # `export` is the exported flag

    def test_path_flags(self):
        self.assertTrue(self.f.blocks["tests/test_api.py::test_list"].is_test_path)
        self.assertTrue(self.f.blocks["packages/lib/src/index.test.ts::"].is_test_path)
        self.assertFalse(self.f.blocks["svc/api.py::list_items"].is_test_path)
        _, _, f = build({"svc/api_pb2.py": "def msg():\n    pass\n", "svc/real.py": "def real():\n    pass\n"},
                        cfg=IndexConfig(exclude_generated_paths=False))
        self.assertTrue(f.blocks["svc/api_pb2.py::msg"].is_generated_path)
        self.assertFalse(f.blocks["svc/real.py::real"].is_generated_path)
        self.assertEqual([], [t for t in f.triggers.all if t.block_id == "svc/api_pb2.py::msg"])        # not even a root candidate

    def test_passed_into(self):
        b = self.f.blocks["apps/web/server/index.js::listItems"]
        self.assertEqual(1, len(b.passed_into))
        p = b.passed_into[0]
        self.assertEqual(("app.get", True, 1, None, 10, "apps/web/server/index.js::"),
                         (p.callee, p.callee_external, p.position, p.keyword, p.line, p.by))
        self.assertEqual([], self.f.blocks["apps/web/server/index.js::unused"].passed_into)

    def test_passed_into_python_variants(self):
        _, _, f = build({
            "u.py": "def cb():\n    pass\n\n\ndef other():\n    pass\n",
            "m.py": "import threading\nfrom u import cb, other\nfrom sched import Scheduler\n\n\nclass K:\n    def handler(self):\n"
                    "        pass\n\n    def setup(self):\n        threading.Thread(target=self.handler)\n\n\n"
                    "def local():\n    pass\n\n\ndef run(s: Scheduler):\n    threading.Timer(1, cb)\n    sorted([], key=other)\n"
                    "    local()\n    print(local)\n"})
        cb = f.blocks["u.py::cb"].passed_into
        self.assertEqual([("threading.Timer", True, 1, None)], [(p.callee, p.callee_external, p.position, p.keyword) for p in cb])
        o = f.blocks["u.py::other"].passed_into
        self.assertEqual([("sorted", False, 1, "key")], [(p.callee, p.callee_external, p.position, p.keyword) for p in o])
        h = f.blocks["m.py::K.handler"].passed_into
        self.assertEqual([("threading.Thread", True, 0, "target")], [(p.callee, p.callee_external, p.position, p.keyword) for p in h])
        # `local()` is a call, not a pass; `print(local)` passes it into a builtin (not external)
        self.assertEqual([("print", False, 0)], [(p.callee, p.callee_external, p.position) for p in f.blocks["m.py::local"].passed_into])

    def test_known_callers(self):
        self.assertEqual(33 - 6, self.f.blocks["svc/log.py::get_logger"].known_callers)           # 33 incoming minus 6 imports
        self.assertEqual(30, self.f.blocks["svc/fmt.py::fmt"].known_callers)
        self.assertEqual(0, self.f.blocks["svc/internal.py::orphan_helper"].known_callers)
        self.assertEqual(1, self.f.blocks["svc/internal.py::used_helper"].known_callers)
        li = self.f.blocks["svc/api.py::list_items"]
        self.assertEqual((2, 0), (li.known_callers, li.known_callers_non_test))                   # a test calls it twice


class TestManifests(Base):
    def target(self, block_id, source):
        hit = [t for t in self.f.manifests.targets if t.block_id == block_id and t.source == source]
        self.assertEqual(1, len(hit), (block_id, source, [(t.block_id, t.source) for t in self.f.manifests.targets]))
        return hit[0]

    def test_package_json(self):
        t = self.target("apps/web/bin/cli.js::", "package.json:bin")
        self.assertEqual(("cli", "apps/web/package.json", 5, "web-cli: ./bin/cli.js"), (t.kind, t.manifest, t.line, t.text))
        self.assertEqual("process_entry", self.target("apps/web/server/index.js::", "package.json:scripts").kind)
        s = self.target("apps/web/src/dev.ts::", "package.json:scripts")                    # `tsx watch src/dev.ts && echo ok`
        self.assertEqual("dev: tsx watch src/dev.ts && echo ok", s.text)
        scripts = [t for t in self.f.manifests.targets if t.source == "package.json:scripts"]
        self.assertEqual(2, len(scripts))                                                   # `next build` names no file
        m = self.target("packages/lib/src/index.ts::", "package.json:main")                  # dist/index.js -> src/index.ts
        self.assertEqual(("public_api", "packages/lib/package.json"), (m.kind, m.manifest))

    def test_pyproject_dockerfile_procfile_ci(self):
        self.assertEqual("cli", self.target("svc/cli.py::main", "pyproject:project.scripts").kind)
        d = self.target("svc/api.py::", "Dockerfile:CMD")                                    # uvicorn svc.api:app -> app is no block
        self.assertEqual((4, "process_entry"), (d.line, d.kind))
        self.assertEqual("svc/worker.py::", self.target("svc/worker.py::", "Procfile").block_id)       # python -m svc.worker
        c = self.target("scripts/seed.py::", "ci:.github/workflows/ci.yml")
        self.assertEqual(("python scripts/seed.py --fast", 11), (c.text, c.line))            # the `echo` / `pip` lines add nothing
        self.assertEqual(1, len([t for t in self.f.manifests.targets if t.source.startswith("ci:")]))

    def test_cargo_and_go(self):
        r = self.target("tools/rs/src/main.rs::main", "Cargo.toml:bin")
        self.assertEqual((False, 5), (r.indexed, r.line))
        g = self.target("cmd/tool/main.go::main", "go:main")
        self.assertEqual((False, 3), (g.indexed, g.line))

    def test_unresolved_is_reported(self):
        _, _, f = build({"package.json": '{"name": "x", "scripts": {"start": "node missing/file.js"}}', "a.js": "function a() {}\n"})
        self.assertEqual([("package.json", "package.json:scripts")], [(u.manifest, u.source) for u in f.manifests.unresolved])
        self.assertEqual([], f.manifests.targets)

    def test_repo_types(self):
        rt = {k: v.kind for k, v in self.f.manifests.repo_types.items()}
        self.assertEqual({"": "application", "apps/web": "application", "packages/lib": "library", "tools/rs": "application"}, rt)
        self.assertEqual("library", self.f.manifests.type_of("packages/lib/src/math.ts").kind)
        self.assertEqual("application", self.f.manifests.type_of("svc/api.py").kind)
        _, _, f = build({"pyproject.toml": '[project]\nname = "p"\ndependencies = ["requests"]\n', "p/__init__.py": ""})
        self.assertEqual("library", f.manifests.type_of("p/__init__.py").kind)

    def test_command_parsing(self):
        F, M, A = (lambda v: CmdRef("file", v)), (lambda v: CmdRef("module", v)), (lambda v: CmdRef("modattr", v))
        self.assertEqual([F("src/a.ts")], refs_from_command("NODE_ENV=prod npx tsx src/a.ts --watch"))
        self.assertEqual([F("a.js"), F("b.py")], refs_from_command("node ./a.js && python b.py; echo hi | cat"))
        self.assertEqual([M("pkg.cli")], refs_from_command("python -m pkg.cli --x"))
        self.assertEqual([A("app.main:app")], refs_from_command("gunicorn -w 2 app.main:app"))
        self.assertEqual([], refs_from_command("cd web && npm run build"))
        self.assertEqual([], refs_from_command("curl https://example.com/install.sh"))
        self.assertEqual([A("a.b:main")], refs_from_tokens(["uvicorn", "a.b:main", "--reload"]))
        self.assertEqual([F("run.sh")], refs_from_tokens(["sh", "-c", "bash run.sh"]))


class TestHubs(Base):
    def test_logger_is_a_hub(self):
        h = self.f.hubs.hubs["svc/log.py::get_logger"]
        self.assertEqual((33, 4), (h.incoming, h.dirs))                       # called from svc, svc/db, svc/jobs, svc/web
        self.assertIn(">20 edges", h.reason)
        self.assertTrue(self.f.hubs.is_hub("svc/log.py::get_logger"))
        files = {e.source.split("::")[0] for e in self.g.incoming("svc/log.py::get_logger", kinds=("call", "import")) if e.status == "known"}
        self.assertEqual(set(LOGGER_USERS) | {"svc/cli.py"}, files)

    def test_helper_called_30_times_from_one_module_is_not(self):
        self.assertEqual(31, self.f.hubs.incoming["svc/fmt.py::fmt"])         # > 20 ... but
        self.assertEqual(1, self.f.hubs.dirs["svc/fmt.py::fmt"])              # ... one directory
        self.assertFalse(self.f.hubs.is_hub("svc/fmt.py::fmt"))
        self.assertEqual({"svc/log.py::get_logger"}, set(self.f.hubs.hubs))

    def test_thresholds_are_configurable(self):
        _, g, _ = build(FILES)
        few = analyze_facts(self.ix, g, hub_cfg=HubConfig(min_dirs=1)).hubs
        self.assertEqual({"svc/log.py::get_logger", "svc/fmt.py::fmt"}, set(few.hubs))
        wide = analyze_facts(self.ix, g, hub_cfg=HubConfig(min_dirs=5)).hubs
        self.assertEqual(set(), set(wide.hubs))
        high = analyze_facts(self.ix, g, hub_cfg=HubConfig(min_edges=100, top_fraction=0.0001)).hubs   # only the top block
        self.assertEqual({"svc/log.py::get_logger"}, set(high.hubs))
        none = analyze_facts(self.ix, g, hub_cfg=HubConfig(min_edges=100, top_fraction=0.0001, min_dirs=9)).hubs
        self.assertEqual(set(), set(none.hubs))

    def test_top_percent_alone_qualifies(self):
        files = {f"d{i}/m.py": "from lib import f\n\n\ndef g():\n    f()\n" for i in range(4)}
        files["lib.py"] = "def f():\n    pass\n"
        h = build(files)[2].hubs
        self.assertEqual(["lib.py::f"], sorted(h.hubs))                       # 8 edges (4 calls + 4 imports), far below 20
        self.assertIn("top 1%", h.hubs["lib.py::f"].reason)
        self.assertNotIn(">20", h.hubs["lib.py::f"].reason)

    def test_hook_drops_hub_from_context(self):
        cb = ChangedBlock(id="svc/api.py::list_items", status="modified", kind="function", file="svc/api.py", old_file="svc/api.py",
                          new_file="svc/api.py", old_id="svc/api.py::list_items", new_id="svc/api.py::list_items",
                          name_path="list_items", old_range=(9, 15), new_range=(9, 15), old_hash="a", new_hash="b",
                          body_changed=True)
        plain = find_context([cb], self.ix, self.g)
        ids = [c.block_id for c in plain.of("svc/api.py::list_items").context]
        self.assertIn("svc/log.py::get_logger", ids)
        hooked = find_context([cb], self.ix, self.g, is_hub=self.f.hubs.is_hub)
        ids2 = [c.block_id for c in hooked.of("svc/api.py::list_items").context]
        self.assertNotIn("svc/log.py::get_logger", ids2)
        self.assertIn("svc/internal.py::used_helper", ids2)


class TestTriggers(Base):
    def test_python_main_block(self):
        t = self.trigger("svc/api.py::", "python:__main__", "certain")
        self.assertEqual(("process_entry", 18, 'if __name__ == "__main__":'), (t.kind, t.evidence.line, t.evidence.text))
        self.assertEqual(0.95, t.confidence)

    def test_manifest_targets_are_certain(self):
        for block, source, kind in [
                ("svc/cli.py::main", "manifest:pyproject:project.scripts", "cli"),
                ("svc/api.py::", "manifest:Dockerfile:CMD", "process_entry"),
                ("apps/web/bin/cli.js::", "manifest:package.json:bin", "cli"),
                ("apps/web/server/index.js::", "manifest:package.json:scripts", "process_entry"),
                ("svc/worker.py::", "manifest:Procfile", "process_entry"),
                ("scripts/seed.py::", "manifest:ci:.github/workflows/ci.yml", "process_entry"),
                ("cmd/tool/main.go::main", "manifest:go:main", "process_entry"),
                ("tools/rs/src/main.rs::main", "manifest:Cargo.toml:bin", "process_entry")]:
            t = self.trigger(block, source, "certain")
            self.assertEqual(kind, t.kind, block)
            self.assertTrue(t.evidence.text and t.evidence.line, block)

    def test_tests_are_certain(self):
        for b in ("tests/test_api.py::test_list", "tests/test_api.py::TestApi.test_again", "packages/lib/src/index.test.ts::"):
            t = self.triggers(b, "certain")
            self.assertEqual(["test"], [x.kind for x in t], b)
        self.no_trigger("tests/test_api.py::TestApi.helper")                  # a helper in a test file is nothing
        self.no_trigger("tests/test_api.py::TestApi")

    def test_library_exports_are_certain_public_api(self):
        pub = {t.block_id for t in self.f.triggers.all if t.source == "library:export"}
        self.assertEqual({"packages/lib/src/index.ts::hello", "packages/lib/src/math.ts::add"}, pub)   # add: re-exported
        t = self.trigger("packages/lib/src/math.ts::add", "library:export")
        self.assertEqual(("public_api", 0.9), (t.kind, t.confidence))
        self.assertIn("re-exported from packages/lib/src/index.ts", t.evidence.text)
        # `notReexported` is exported but not part of the surface; an application's exports are not public API
        self.assertEqual(["root_candidate"], [x.level for x in self.triggers("packages/lib/src/other.ts::notReexported")])
        self.assertEqual([], [x for x in self.triggers("apps/web/src/dev.ts::dev", "certain")])

    def test_likely_external_decorator(self):
        t = self.trigger("svc/api.py::list_items", "decorator", "likely")          # FastAPI route, only a test calls it
        self.assertEqual(("unknown", "decorator:app.get", '@app.get("/items")', 0.7),
                         (t.kind, t.pattern_key, t.evidence.text, t.confidence))
        self.assertEqual(8, t.evidence.line)
        for b in ("svc/cli.py::main", "svc/cli.py::hello"):                         # click commands
            self.assertEqual("decorator:click.command", self.trigger(b, "decorator", "likely").pattern_key)
        self.assertEqual([], [x for x in self.triggers("svc/cli.py::hello") if x.level != "likely"])
        self.assertEqual(["certain", "likely"], sorted({x.level for x in self.triggers("svc/cli.py::main")}))

    def test_decorator_needs_zero_callers_and_skips_non_entry_decorators(self):
        _, _, f = build({"m.py": "import functools\nimport click\n\n\n@click.command()\ndef called():\n    pass\n\n\n"
                                 "@functools.lru_cache()\ndef cached():\n    pass\n\n\ndef main():\n    called()\n    cached()\n\n\n"
                                 "@functools.lru_cache()\ndef cached_alone():\n    pass\n"})
        got = {t.block_id: t.level for t in f.triggers.all}
        self.assertNotIn("m.py::called", got)                                       # has a caller
        self.assertEqual("root_candidate", got["m.py::cached_alone"])               # lru_cache never makes an entry

    def test_likely_passed_into_external_call(self):
        t = self.trigger("apps/web/server/index.js::listItems", "passed_into", "likely")      # app.get(path, handler)
        self.assertEqual(("unknown", "passed_into:app.get#1", 10, 0.6), (t.kind, t.pattern_key, t.evidence.line, t.confidence))
        self.assertIn("app.get", t.evidence.text)
        self.assertEqual("root_candidate", self.triggers("apps/web/server/index.js::unused")[0].level)

    def test_likely_file_routes(self):
        page = self.trigger("apps/web/app/page.tsx::Page", "file_route", "likely")
        self.assertEqual(("ui_entry", "route:app/page", "apps/web/app/page.tsx"), (page.kind, page.pattern_key, page.evidence.file))
        get = self.trigger("apps/web/app/api/items/route.ts::GET", "file_route", "likely")
        self.assertEqual(("http_route", "route:app/route"), (get.kind, get.pattern_key))
        self.assertEqual("root_candidate", self.triggers("apps/web/app/api/items/route.ts::local")[0].level)   # not exported
        _, _, f = build({"pages/index.tsx": "export default function Home() {\n  return null;\n}\n",
                         "pages/api/hi.ts": "export default function handler() {}\n",
                         "src/app/x/page.jsx": "export default function X() {}\n",
                         "lib/pages-not.ts": "export function nope() {}\n"})
        got = {t.block_id: t.kind for t in f.triggers.all if t.source == "file_route"}
        self.assertEqual({"pages/index.tsx::Home": "ui_entry", "pages/api/hi.ts::handler": "http_route",
                          "src/app/x/page.jsx::X": "ui_entry"}, got)

    def test_root_candidates(self):
        t = self.trigger("svc/internal.py::orphan_helper", "no_known_callers", "root_candidate")
        self.assertEqual(("unknown", 1, 0.2, "root_candidate"), (t.kind, t.evidence.line, t.confidence, t.pattern_key))
        self.no_trigger("svc/internal.py::used_helper")                              # has a caller
        self.no_trigger("svc/log.py::get_logger")                                    # many callers
        self.no_trigger("svc/fmt.py::fmt")
        self.assertEqual([], [t for t in self.f.triggers.all if t.level == "root_candidate" and t.block_id.endswith("::")])
        _, _, f = build({"d.py": "class K:\n    def __init__(self):\n        pass\n\n    def __repr__(self):\n        return ''\n"})
        self.assertEqual(["d.py::K"], [t.block_id for t in f.triggers.all])          # dunders are never roots

    def test_root_candidate_excludes_everything_with_another_trigger(self):
        marked = {t.block_id for t in self.f.triggers.all if t.level != "root_candidate"}
        roots = {t.block_id for t in self.f.triggers.level("root_candidate")}
        self.assertEqual(set(), marked & roots)

    def test_every_trigger_is_complete(self):
        for t in self.f.triggers.all:
            self.assertIn(t.level, ("certain", "likely", "root_candidate"))
            self.assertIn(t.kind, KINDS + ("unknown",))
            if t.level == "certain":
                self.assertIn(t.kind, KINDS)
            self.assertTrue(t.source and t.pattern_key and t.evidence.file and t.evidence.text, t)
            self.assertTrue(0 < t.confidence <= 1)
            if not t.block_id.endswith("::main"):                                    # go/rust mains are not indexed
                self.assertIn(t.block_id, self.f.blocks)

    def test_confidence_is_configurable(self):
        f = analyze_facts(self.ix, self.g, trigger_cfg=TriggerConfig(root_candidate=0.05, likely_route=0.5))
        self.assertEqual({0.05}, {t.confidence for t in f.triggers.level("root_candidate")})
        self.assertEqual({0.5}, {t.confidence for t in f.triggers.all if t.source == "file_route"})

    def test_python_library_surface(self):
        _, _, f = build({
            "pyproject.toml": '[project]\nname = "pkg"\ndependencies = []\n',
            "pkg/__init__.py": "from pkg.core import make, _hidden\nfrom pkg.extra import more\n\n__all__ = [\"make\", \"top\"]\n\n\n"
                               "def top():\n    pass\n\n\ndef not_listed():\n    pass\n",
            "pkg/core.py": "def make():\n    pass\n\n\ndef _hidden():\n    pass\n\n\ndef internal():\n    pass\n",
            "pkg/extra.py": "def more():\n    pass\n"})
        pub = {t.block_id for t in f.triggers.all if t.source == "library:export"}
        self.assertEqual({"pkg/__init__.py::top", "pkg/core.py::make"}, pub)         # `more`: not in __all__, `not_listed` too


if __name__ == "__main__":
    unittest.main()
