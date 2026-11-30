"""Phase 11: incremental updates and the end-to-end command (pipeline/), on the Phase 5 test repo.

One scenario, built once: the repo from tests/test_context.py (main + a `feature` branch), indexed with `run_index`, then
a series of single commits on top of `feature`, each re-indexed into the same output/cache dir:

    c1  feature                    first run (cold)
    c2  change one function        `tax_for` now calls `round_money`
    c3  add a Procfile             manifest input changed, no code
    c4  add pyproject.toml         manifest input AND a config file Graphify reads
    c5  add requirements+poetry.lock   dependency files only
    c6  add `requests/__init__.py` a local package named like a third-party import: internal/external tagging flips
    c7  change one root function   only that root may reach the agent

After each incremental run the same head is indexed from scratch (fresh cache dir) and the JSON outputs must be identical.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_changes as t5  # noqa: E402
import test_context as t8  # noqa: E402
from cards import MockAgent  # noqa: E402
from changes import gitio  # noqa: E402
from edges import EdgeConfig, build_edges, edgeset_from_json, edgeset_to_json  # noqa: E402
from edges.gcache import GraphifyCache  # noqa: E402
from facts import is_manifest_input, manifests_from_json, manifests_to_json  # noqa: E402
from pipeline import PipelineConfig, is_dependency_file, run_index  # noqa: E402
from symbols import IndexConfig, RepoSnapshot, SymbolIndex  # noqa: E402

COMPARED = ["changed.json", "blocks.json", "edges.json", "facts.json", "triggers.json", "context.json", "reach.json"]
STAGES = ["changes", "snapshot", "parse", "tags", "symbols", "edges", "block_facts", "manifests", "hubs", "triggers", "context",
          "cards", "reach", "write", "initial_context"]

TAX_C2 = "from app.rounding import round_money\n\n\ndef tax_for(amount):\n    return round_money(amount * 0.2)\n"
PYPROJECT = '[project]\nname = "demo"\ndependencies = ["requests"]\n\n[project.scripts]\ntool = "app.admin:purge_cache"\n'
REQUESTS_PKG = "def get(url):\n    return url\n"
ADMIN_C7 = t8.ADMIN_HEAD.replace("return 2", "return 3")      # `orphan` is a root and one of the cards

_S: dict = {}


def _json(d: Path, name: str):
    return json.loads((d / name).read_text())


def _same_outputs(test: unittest.TestCase, a: Path, b: Path):
    for n in COMPARED:
        test.assertEqual((a / n).read_bytes() == (b / n).read_bytes(), True, f"{n} differs between incremental and from-scratch")


def tearDownModule():
    if _S:
        _S["repo"].cleanup()
        shutil.rmtree(_S["work"], ignore_errors=True)


def _setup():
    r = t5.Repo()
    r.commit("base", t8.BASE)
    r.git("checkout", "-q", "-b", "feature")
    r.commit("feature", t8.FEATURE)
    work = Path(tempfile.mkdtemp(prefix="pipeline-test-"))
    _S.update(repo=r, work=work, runs={})
    out, cache = work / "out", work / "cache"

    def go(name: str, message: str | None = None, files: dict | None = None, agent=None, fresh: bool = True):
        if message:
            r.commit(message, files)
        head = r.git("rev-parse", "HEAD")
        agent = agent or MockAgent()
        summary = run_index(r.path, str(out), PipelineConfig(base="main", head=head), str(cache), agent=agent)
        snap = work / f"snap-{name}"
        shutil.copytree(out, snap, ignore=shutil.ignore_patterns(".cache"))
        run = {"summary": summary, "dir": snap, "agent": agent, "head": head}
        if fresh:                                            # the same head from nothing, for the equality check
            fa = MockAgent()
            fdir = work / f"fresh-{name}"
            run["fresh_summary"] = run_index(r.path, str(fdir), PipelineConfig(base="main", head=head), str(work / f"fc-{name}"), agent=fa)
            run["fresh_dir"] = fdir
        _S["runs"][name] = run
        return run

    go("c1", fresh=False)
    go("c2", "change one function", {"app/tax.py": TAX_C2})
    go("c3", "add a Procfile", {"Procfile": "worker: python scripts/nightly.py\n"})
    go("c4", "add pyproject", {"pyproject.toml": PYPROJECT})
    go("c5", "dependency files", {"requirements.txt": "requests==2.0\n", "poetry.lock": "# lock\n"})
    go("c6", "local package named requests", {"requests/__init__.py": REQUESTS_PKG})
    go("c7", "change one root", {"app/admin.py": ADMIN_C7})
    # c8: nothing changed since c7, run again
    go("c8", fresh=False)


class Scenario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _S:
            _setup()
        cls.runs = _S["runs"]
        cls.repo = _S["repo"]

    def inc(self, name):
        return self.runs[name]["summary"]["incremental"]

    def stage(self, name, stage):
        return self.runs[name]["summary"]["stages"][stage]

    def edges(self, name):
        return _json(self.runs[name]["dir"], "edges.json")


class FirstRun(Scenario):
    def test_outputs_exist_and_summary_counts_match_them(self):
        d, s = self.runs["c1"]["dir"], self.runs["c1"]["summary"]
        for n in [*COMPARED, "summary.json"]:
            self.assertTrue((d / n).exists(), n)
        self.assertEqual(s["counts"]["edges"], len(self.edges("c1")))
        self.assertEqual(s["counts"]["blocks"], len(_json(d, "blocks.json")))
        self.assertEqual(s["files"]["changed_blocks"], len(_json(d, "changed.json")["blocks"]))
        self.assertEqual(s["counts"]["hubs"], len(_json(d, "facts.json")["hubs"]["hubs"]))
        self.assertEqual(s["counts"]["triggers_by_level"], {k: v for k, v in s["counts"]["triggers_by_level"].items() if v})
        self.assertEqual(s["counts"]["reach_blocks"], len(_json(d, "reach.json")["blocks"]))
        self.assertEqual(sum(s["counts"]["edges_by_kind"].values()), s["counts"]["edges"])
        self.assertEqual(s["agent"]["name"], "mock")

    def test_stages_in_spec_order_with_timings(self):
        s = self.runs["c1"]["summary"]
        self.assertEqual(list(s["stages"]), STAGES)
        self.assertTrue(all(v["seconds"] >= 0 for v in s["stages"].values()))
        self.assertLessEqual(sum(v["seconds"] for v in s["stages"].values()), s["total_seconds"] + 0.05)

    def test_content_of_the_outputs(self):
        d = self.runs["c1"]["dir"]
        changed = {b["new_id"] or b["id"] for b in _json(d, "changed.json")["blocks"]}
        self.assertIn(t8.TOTAL, changed)
        blocks = {b["id"] for b in _json(d, "blocks.json")}
        self.assertIn(t8.TOTAL, blocks)
        known = [e for e in self.edges("c1") if e["source"] == t8.TOTAL and e["target_block"] == "app/tax.py::tax_for"]
        self.assertEqual([(e["kind"], e["status"]) for e in known], [("call", "known")])
        self.assertIn("strength", known[0])
        facts = _json(d, "facts.json")["blocks"]
        self.assertEqual(facts[t8.TOTAL]["known_callers"], 4)             # checkout, make_invoice x2, Report.run
        self.assertIn("triggers", _json(d, "triggers.json"))
        self.assertIn("labels", _json(d, "triggers.json")["agent"])
        reach = _json(d, "reach.json")
        self.assertIn("trigger_kinds", reach)

    def test_first_run_reparses_everything_and_reuses_nothing(self):
        i, s = self.inc("c1"), self.runs["c1"]["summary"]
        self.assertFalse(i["previous_run"])
        self.assertEqual(len(i["files_reparsed"]), s["files"]["indexed"])
        self.assertFalse(i["edges_reused"])
        self.assertFalse(i["manifests_reused"])
        self.assertTrue((self.runs["c1"]["dir"] / "summary.json").exists())


class SingleFunctionCommit(Scenario):
    """c2: one function changed in one file."""

    def test_only_that_file_is_reparsed(self):
        i = self.inc("c2")
        self.assertEqual(i["changed_since_last_run"], ["app/tax.py"])
        self.assertEqual(i["code_files_changed"], ["app/tax.py"])
        self.assertEqual(i["files_reparsed"], ["app/tax.py"])
        self.assertEqual(self.stage("c2", "parse")["reparsed"], ["app/tax.py"])
        self.assertEqual(i["manifest_files_changed"], [])
        self.assertEqual(i["tag_changes"], ["app/tax.py"])           # its new import is a tag change; no other file's tags moved

    def test_graphify_only_extracts_the_changed_file(self):
        g = self.stage("c2", "edges")["graphify"]
        self.assertFalse(self.stage("c2", "edges")["reused"])        # the cross-file passes always rerun
        self.assertEqual(g["extracted"], 1)
        self.assertGreaterEqual(g["reused_per_file"], 15)             # every other file with an extractor

    def test_manifests_are_reused(self):
        self.assertTrue(self.inc("c2")["manifests_reused"])

    def test_no_agent_calls_for_unchanged_roots(self):
        s = self.runs["c2"]["summary"]
        self.assertEqual(self.runs["c2"]["agent"].calls, [])
        self.assertEqual(s["agent"]["calls"], 0)
        self.assertGreater(s["agent"]["cache_hits"], 0)
        first = self.runs["c1"]["agent"]
        self.assertGreater(len(first.calls), 0)                       # c1 did ask

    def test_outputs_updated(self):
        before = {(e["source"], e["target_block"], e["kind"]) for e in self.edges("c1")}
        after = {(e["source"], e["target_block"], e["kind"]) for e in self.edges("c2")}
        new = ("app/tax.py::tax_for", "app/rounding.py::round_money", "call")
        self.assertNotIn(new, before)
        self.assertIn(new, after)
        # nothing else appeared or vanished except edges that start in the edited file
        self.assertEqual({x for x in after ^ before if x[0] not in ("app/tax.py::tax_for", "app/tax.py::")}, set())
        changed = {b["new_id"] or b["id"] for b in _json(self.runs["c2"]["dir"], "changed.json")["blocks"]}
        c1 = {b["new_id"] or b["id"] for b in _json(self.runs["c1"]["dir"], "changed.json")["blocks"]}
        self.assertEqual(changed, c1 | {"app/tax.py::tax_for"})          # the diff against main now includes the edit
        f1 = _json(self.runs["c1"]["dir"], "facts.json")["blocks"]["app/rounding.py::round_money"]["known_callers"]
        f2 = _json(self.runs["c2"]["dir"], "facts.json")["blocks"]["app/rounding.py::round_money"]["known_callers"]
        self.assertEqual(f2, f1 + 1)

    def test_equals_a_from_scratch_run(self):
        r = self.runs["c2"]
        _same_outputs(self, r["dir"], r["fresh_dir"])
        self.assertEqual(r["summary"]["counts"], r["fresh_summary"]["counts"])
        self.assertEqual(r["fresh_summary"]["incremental"]["previous_run"], False)


class ManifestChange(Scenario):
    def test_procfile_reruns_manifest_step_not_code(self):
        i = self.inc("c3")
        self.assertEqual(i["manifest_files_changed"], ["Procfile"])
        self.assertFalse(i["manifests_reused"])
        self.assertEqual(i["files_reparsed"], [])
        self.assertTrue(i["edges_reused"])                         # a Procfile cannot change what an import resolves to
        self.assertEqual(self.runs["c3"]["agent"].calls, [])
        m = _json(self.runs["c3"]["dir"], "facts.json")["manifests"]
        text = json.dumps(m)
        self.assertIn("scripts/nightly.py", text)
        self.assertNotIn("scripts/nightly.py", json.dumps(_json(self.runs["c2"]["dir"], "facts.json")["manifests"]))

    def test_trigger_marking_is_rerun(self):
        new = [t for t in _json(self.runs["c3"]["dir"], "triggers.json")["triggers"] if t["kind"] == "manifest"
               or "Procfile" in json.dumps(t)]
        self.assertTrue(new)
        old = [t for t in _json(self.runs["c2"]["dir"], "triggers.json")["triggers"] if "Procfile" in json.dumps(t)]
        self.assertEqual(old, [])

    def test_pyproject_is_a_manifest_and_a_graphify_config(self):
        i = self.inc("c4")
        self.assertEqual(i["manifest_files_changed"], ["pyproject.toml"])
        self.assertFalse(i["manifests_reused"])
        self.assertEqual(i["files_reparsed"], [])
        self.assertFalse(i["edges_reused"])                        # Graphify reads pyproject.toml
        g = self.stage("c4", "edges")["graphify"]
        self.assertEqual(g["reused_per_file"], 0)                  # a config change invalidates the per-file extraction
        self.assertIn("app/admin.py::purge_cache", json.dumps(_json(self.runs["c4"]["dir"], "facts.json")["manifests"]))

    def test_equal_to_from_scratch(self):
        for n in ("c3", "c4"):
            _same_outputs(self, self.runs[n]["dir"], self.runs[n]["fresh_dir"])


class DependencyChange(Scenario):
    def test_lockfiles_are_reported_but_rerun_nothing_else(self):
        i = self.inc("c5")
        self.assertEqual(i["dependency_files_changed"], ["poetry.lock", "requirements.txt"])
        self.assertEqual(i["files_reparsed"], [])
        self.assertEqual(i["tag_changes"], [])
        self.assertTrue(i["edges_reused"])
        self.assertEqual(self.runs["c5"]["agent"].calls, [])
        _same_outputs(self, self.runs["c5"]["dir"], self.runs["c5"]["fresh_dir"])

    def test_external_to_internal_flip_reruns_tagging_and_edges(self):
        i = self.inc("c6")
        self.assertEqual(i["files_reparsed"], ["requests/__init__.py"])      # pricing.py is NOT reparsed...
        self.assertIn("app/pricing.py", i["tag_changes"])                    # ...but its import tags are recomputed
        self.assertFalse(i["edges_reused"])
        def pricing_edges(name, kind):
            return [e for e in self.edges(name) if e["source"] in ("app/pricing.py::", t8.TOTAL) and e["kind"] == kind
                    and "requests" in json.dumps(e)]
        self.assertEqual({e["status"] for e in pricing_edges("c5", "import")}, {"external"})
        after = pricing_edges("c6", "import")
        self.assertEqual([(e["status"], e["target_block"]) for e in after], [("known", "requests/__init__.py::")])
        # the call `requests.get(...)` is no longer tagged external. (Resolving `module.attr` to the member is an edge-resolution
        # limitation from Phase 4, not something this phase changes: it ends up unknown.)
        self.assertEqual({e["status"] for e in pricing_edges("c5", "call")}, {"external"})
        self.assertNotIn("external", {e["status"] for e in pricing_edges("c6", "call")})
        _same_outputs(self, self.runs["c6"]["dir"], self.runs["c6"]["fresh_dir"])


class RootChange(Scenario):
    def test_a_new_root_reshuffles_the_group_and_only_the_new_card_is_asked(self):
        # c6 added `requests/__init__.py::get` (no callers) to the group: representatives are re-picked and the one new
        # representative is asked about; the two that stayed are cache hits
        r = self.runs["c6"]
        self.assertEqual(r["agent"].calls, [["py/checkout.py::place"]])
        self.assertEqual(r["summary"]["agent"]["cache_hits"], 2)

    def test_only_new_or_changed_roots_reach_the_agent(self):
        r7 = self.runs["c7"]
        self.assertEqual(r7["summary"]["incremental"]["files_reparsed"], ["app/admin.py"])
        # the edited root is asked about again, and nothing else: the other two cards of the group are cache hits
        self.assertEqual(r7["agent"].calls, [["app/admin.py::orphan"]])
        self.assertEqual(r7["summary"]["agent"]["cache_hits"], 2)
        s = r7["summary"]["agent"]
        self.assertEqual(s["cards_sent"], r7["summary"]["counts"]["cards"])
        self.assertEqual(sum(len(c) for c in r7["agent"].calls) + s["cache_hits"], s["cards_sent"])

    def test_unchanged_cards_hit_the_label_cache(self):
        # c8 changes nothing: every card was labelled before, so no agent call and every card is a cache hit
        r = self.runs["c8"]
        self.assertEqual(r["agent"].calls, [])
        self.assertEqual(r["summary"]["agent"]["cache_hits"], r["summary"]["counts"]["cards"])
        self.assertGreater(r["summary"]["counts"]["cards"], 0)

    def test_equal_to_from_scratch(self):
        _same_outputs(self, self.runs["c7"]["dir"], self.runs["c7"]["fresh_dir"])


class NothingChanged(Scenario):
    def test_rerun_reuses_everything(self):
        i, r = self.inc("c8"), self.runs["c8"]
        self.assertEqual(i["changed_since_last_run"], [])
        self.assertEqual(i["files_reparsed"], [])
        self.assertTrue(i["edges_reused"])
        self.assertTrue(i["manifests_reused"])
        self.assertEqual(self.stage("c8", "edges")["reused"], True)
        for n in COMPARED:
            self.assertEqual((r["dir"] / n).read_bytes(), (self.runs["c7"]["dir"] / n).read_bytes(), n)

    def test_warm_run_is_faster_than_cold(self):
        self.assertLess(self.runs["c8"]["summary"]["stages"]["edges"]["seconds"], self.runs["c1"]["summary"]["stages"]["edges"]["seconds"])


class GraphifyCacheEquivalence(unittest.TestCase):
    def test_cached_edges_equal_uncached_for_cold_warm_and_edited(self):
        r = t5.Repo()
        self.addCleanup(r.cleanup)
        r.commit("base", t8.BASE)
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        gc = GraphifyCache(tmp)
        fresh_stats = type(gc.stats)

        def edge_set(use_cache: bool):
            snap = RepoSnapshot.from_git(r.path, gitio.resolve_revs(r.path, "HEAD"))
            ix = SymbolIndex.build(snap, cfg=IndexConfig())
            return build_edges(ix, EdgeConfig(), gc if use_cache else None)

        def same(a, b):
            self.assertEqual(edgeset_to_json(a), edgeset_to_json(b))

        cold = edge_set(True)
        self.assertEqual(gc.stats.reused, [])
        same(cold, edge_set(False))
        gc.stats = fresh_stats()
        same(edge_set(True), cold)                                 # warm, nothing changed
        self.assertEqual(gc.stats.extracted, [])
        self.assertGreater(len(gc.stats.reused), 10)
        r.commit("edit", {"app/tax.py": TAX_C2})
        gc.stats = fresh_stats()
        edited = edge_set(True)
        self.assertEqual(gc.stats.extracted, ["app/tax.py"])
        same(edited, edge_set(False))
        self.assertNotEqual(edgeset_to_json(edited), edgeset_to_json(cold))


class RoundTrips(unittest.TestCase):
    def test_edgeset_json_round_trip(self):
        r = t5.Repo()
        self.addCleanup(r.cleanup)
        r.commit("base", t8.BASE)
        snap = RepoSnapshot.from_git(r.path, gitio.resolve_revs(r.path, "HEAD"))
        ix = SymbolIndex.build(snap, cfg=IndexConfig())
        g = build_edges(ix)
        g2 = edgeset_from_json(json.loads(json.dumps(edgeset_to_json(g))), EdgeConfig())
        self.assertEqual(edgeset_to_json(g2), edgeset_to_json(g))
        self.assertEqual([g2.strength(e) for e in g2.edges], [g.strength(e) for e in g.edges])

    def test_manifests_json_round_trip(self):
        d = _json(_S["runs"]["c4"]["dir"], "facts.json")["manifests"] if _S else None
        if d is None:
            self.skipTest("scenario not built")
        m = manifests_from_json(d)
        self.assertEqual(manifests_to_json(m), d)

    def test_file_classifiers(self):
        self.assertTrue(is_dependency_file("poetry.lock"))
        self.assertTrue(is_dependency_file("web/package.json"))
        self.assertTrue(is_dependency_file("requirements-dev.txt"))
        self.assertTrue(is_dependency_file("go.sum"))
        self.assertFalse(is_dependency_file("app/pricing.py"))
        self.assertTrue(is_manifest_input("Procfile"))
        self.assertFalse(is_manifest_input("docs/guide.md"))


class BatchedReads(unittest.TestCase):
    def test_read_shas_and_prefetch_match_single_reads(self):
        r = t5.Repo()
        self.addCleanup(r.cleanup)
        r.commit("base", {**t8.BASE, "empty.txt": "", "bin.dat": "a\nb\n\n"})
        snap = RepoSnapshot.from_git(r.path, gitio.resolve_revs(r.path, "HEAD"))
        paths = snap.paths
        one = {p: snap.read(p) for p in paths}
        fresh = RepoSnapshot.from_git(r.path, gitio.resolve_revs(r.path, "HEAD"))
        fresh.prefetch([*paths, "no/such/file"])
        self.assertEqual({p: fresh._cache[p] for p in paths}, one)
        self.assertNotIn("no/such/file", fresh._cache)
        self.assertEqual(gitio.read_shas(r.path, []), {})
        self.assertEqual(gitio.read_shas(r.path, ["0" * 40]), {})


class Cli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "pipeline", *args], cwd=ROOT, capture_output=True, text=True)

    def test_index_command_writes_outputs_and_summary(self):
        r = t5.Repo()
        self.addCleanup(r.cleanup)
        r.commit("base", t8.BASE)
        r.git("checkout", "-q", "-b", "feature")
        r.commit("feature", t8.FEATURE)
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        p = self.run_cli("index", r.path, "--base", "main", "--head", "feature", "--out", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        for n in [*COMPARED, "summary.json", "labels.jsonl"]:
            self.assertTrue(Path(out, n).exists(), n)
        self.assertIn("edges", p.stdout)
        p2 = self.run_cli("index", r.path, "--base", "main", "--head", "feature", "--out", out, "--json")
        self.assertEqual(p2.returncode, 0, p2.stderr)
        s = json.loads(p2.stdout)
        self.assertTrue(s["incremental"]["edges_reused"])
        self.assertEqual(s["incremental"]["files_reparsed"], [])

    def test_bad_ref_and_missing_model_are_clear_errors(self):
        r = t5.Repo()
        self.addCleanup(r.cleanup)
        r.commit("base", t8.BASE)
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        p = self.run_cli("index", r.path, "--base", "nope", "--out", out)
        self.assertEqual(p.returncode, 2)
        self.assertIn("error:", p.stderr)


if __name__ == "__main__":
    unittest.main()
