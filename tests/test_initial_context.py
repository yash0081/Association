"""Phase 13: the initial context of the column loop (harness/initial_context.py). No model involved.

A small synthetic repository (in memory) whose folders, names, docs and entry points are written out below, so the expected tree,
glossary and entry-point groups can be derived by hand.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cards.run import Confirmed  # noqa: E402
from edges import build_edges  # noqa: E402
from facts import analyze_facts  # noqa: E402
from harness import InitialContextConfig, RepoContext, build_initial_context, write_initial_context  # noqa: E402
from harness.initial_context import build  # noqa: E402
from harness.repo import doc_sections  # noqa: E402
from harness.util import est_tokens  # noqa: E402
from harness.words import GENERIC_WORDS, LANGUAGE_KEYWORDS, split_words  # noqa: E402
from symbols import IndexConfig, RepoSnapshot, SymbolIndex  # noqa: E402

LOGIN = '''def login_user(name, password):
    return audit_log(name)


def audit_log(event):
    return event


def refresh_token(token):
    return token


class SessionStore:
    def create_session(self, user):
        return user

    def drop_session(self, user):
        return user


def class_registry():
    return {}


def return_value_of_def():
    return 1


def import_token(raw):
    return raw
'''
TOKEN = "def issue_token(user):\n    return user\n\n\ndef verify_token(token):\n    return token\n\n\ndef revoke_token(token):\n    return None\n"
INVOICE = "\n\n".join(f"def ledger_{n}(entry):\n    return entry" for n in ("open", "close", "post", "void", "sum", "dump")) + '''


def create_invoice(order):
    return ledger_open(order)


class InvoiceTotal:
    def add_line(self, line):
        return line

    def total(self):
        return 0
'''
PAYMENT = ("def charge_card(card):\n    return card\n\n\ndef audit_charge(charge):\n    return charge\n\n\n"
           "def refund_payment(payment):\n    return payment\n")
NOTIFY = "def send_email(to):\n    return to\n\n\ndef send_sms(to):\n    return to\n"
ROUTES = '''from fastapi import FastAPI

app = FastAPI()


@app.get("/orders/{oid}")
def get_order(oid):
    return audit_route(oid)


@app.post("/orders")
def create_order(body):
    return body


@app.get("/billing/invoices")
def list_invoices():
    return []


def audit_route(x):
    return x
'''
NIGHTLY = "def run_nightly():\n    return 1\n\n\nif __name__ == \"__main__\":\n    run_nightly()\n"
CART_TS = ("export function addToCart(item: string) {\n  return item;\n}\n\nexport class HTTPServerConfig {\n  port = 80;\n}\n\n"
           "export const makeCartKey = (id: string) => id;\n")
PYPROJECT = '[project]\nname = "shop"\ndependencies = ["fastapi"]\n\n[project.scripts]\nshop = "src.cli:main"\n'
README = "# Shop\n\nA shop with billing and auth.\n\n## Usage\n\nrun shop\n"
FILLER = "Some prose that says very little but takes up room in the file. " * 40
GUIDE = (f"# Guide\n\n{FILLER}\n\n## Install\n\n{FILLER}\n\n### From source\n\n### From pip\n\n## Deployment\n\n{FILLER}\n\n"
         "```\n# not a heading\n```\n\nOperations\n----------\n\nnotes\n")
WEB_README = f"# Web client\n\n{FILLER}\n\n## Build\n\nrun it\n"
RST = "Introduction\n============\n\ntext\n\nDeployment notes\n----------------\n\nmore text\n\nDetails\n~~~~~~~\n\nx\n"

FILES = {
    "pyproject.toml": PYPROJECT, "README.md": README,
    "src/__init__.py": "", "src/cli.py": "def main():\n    return 0\n",
    "src/auth/__init__.py": "", "src/auth/login.py": LOGIN, "src/auth/token.py": TOKEN,
    "src/services/__init__.py": "", "src/services/notify.py": NOTIFY,
    "src/services/billing/__init__.py": "", "src/services/billing/invoice.py": INVOICE, "src/services/billing/payment.py": PAYMENT,
    "src/api/__init__.py": "", "src/api/routes.py": ROUTES,
    "scripts/jobs/nightly.py": NIGHTLY, "web/cart.ts": CART_TS, "web/README.md": WEB_README,
    "tests/test_secret.py": "def test_secret_widget():\n    assert True\n",
    "docs/guide.md": GUIDE, "docs/rst/intro.rst": RST,
}
ROUTE_ID = "src/api/routes.py::list_invoices"

_S: dict = {}


def repo_ctx(confirmed: bool = False) -> RepoContext:
    if not _S:
        snap = RepoSnapshot.from_files(FILES)
        ix = SymbolIndex.build(snap, cfg=IndexConfig())
        g = build_edges(ix)
        _S.update(ix=ix, g=g, facts=analyze_facts(ix, g))
    conf = {ROUTE_ID: Confirmed(ROUTE_ID, "http_route", "GET /billing/invoices", 0.9, "root",
                                {"file": "src/api/routes.py", "line": 15, "text": '@app.get("/billing/invoices")'}, "agent")} if confirmed else {}
    return RepoContext(_S["ix"], _S["g"], _S["facts"], None, None, conf)


def cfg(**kw) -> InitialContextConfig:
    return InitialContextConfig(**kw)


def terms(ic) -> list[str]:
    return [g["term"] for g in ic.glossary]


# ---------------------------------------------------------------------------------------------------------------------------
class Words(unittest.TestCase):
    def test_split_camel_snake_kebab_and_digits(self):
        self.assertEqual(split_words("getHTTPResponse_v2"), ["http", "response"])
        self.assertEqual(split_words("user-session.store"), ["user", "session", "store"])
        self.assertEqual(split_words("InvoiceTotal"), ["invoice", "total"])
        self.assertEqual(split_words("addToCart"), ["cart"])                               # "add" is generic, "to" a stopword
        self.assertEqual(split_words("ab_cd", min_len=2), ["ab", "cd"])
        self.assertEqual(split_words("ledger", extra_stop=frozenset({"ledger"})), [])

    def test_keywords_stopwords_and_generic_words_are_dropped(self):
        for w in ("class", "def", "return", "import", "lambda", "function", "const", "interface", "async", "yield", "struct", "the", "and"):
            self.assertEqual(split_words(w), [], w)
        self.assertIn("function", LANGUAGE_KEYWORDS)
        self.assertIn("self", GENERIC_WORDS)

    def test_headings_setext_rst_front_matter_and_fences(self):
        md = "---\ntitle: x\n---\n# A\n\nSub\n---\n\n```\n# nope\n```\n\nTop\n===\n- item\n---\n"
        self.assertEqual([(s.level, s.title) for s in doc_sections(md, "a.md")], [(1, "A"), (2, "Sub"), (1, "Top")])
        rst = "Title\n=====\n\nSection\n-------\n\n~~~~~\nOver\n~~~~~\n\nSub\n---\n"
        self.assertEqual([(s.level, s.title) for s in doc_sections(rst, "a.rst")], [(1, "Title"), (2, "Section"), (3, "Over"), (2, "Sub")])
        a = doc_sections("# A\n\n## B\n\ntext\n\n## C\n", "a.md")
        self.assertEqual([(s.title, s.start, s.end) for s in a], [("A", 1, 7), ("B", 3, 6), ("C", 7, 7)])


class Glossary(unittest.TestCase):
    def test_keywords_and_stopwords_are_excluded_but_domain_words_are_kept(self):
        ic = build(repo_ctx())
        t = set(terms(ic))
        for bad in ("class", "def", "return", "import", "function", "const", "self", "the", "export", "new", "main", "init"):
            self.assertNotIn(bad, t, bad)
        for good in ("registry", "session", "invoice", "ledger", "token", "billing", "cart", "http", "server", "config"):
            self.assertIn(good, t, good)
        self.assertFalse(t & LANGUAGE_KEYWORDS)
        self.assertFalse(t & GENERIC_WORDS)

    def test_test_files_do_not_feed_the_glossary(self):
        self.assertNotIn("widget", terms(build(repo_ctx())))
        self.assertNotIn("secret", terms(build(repo_ctx())))

    def test_words_come_from_identifiers_folder_names_and_doc_headings(self):
        ic = build(repo_ctx())
        t = set(terms(ic))
        self.assertIn("session", t)                                 # identifier
        self.assertIn("scripts", t)                                 # folder name
        self.assertIn("operations", t)                              # a setext heading of docs/guide.md
        self.assertIn("deployment", t)                              # headings of docs/guide.md and docs/rst/intro.rst
        row = next(g for g in ic.glossary if g["term"] == "deployment")
        self.assertEqual((row["count"], row["folders"]), (2, 2))     # "Deployment" in docs/guide.md, "Deployment notes" in docs/rst/intro.rst

    def test_rank_is_frequency_times_number_of_folders(self):
        ic = build(repo_ctx())
        by = {g["term"]: g for g in ic.glossary}
        ledger, audit = by["ledger"], by["audit"]
        self.assertEqual((ledger["count"], ledger["folders"], ledger["score"]), (6, 1, 6))         # six ledger_* functions, one folder
        self.assertEqual((audit["count"], audit["folders"], audit["score"]), (3, 3, 9))            # audit_log, audit_charge, audit_route: three folders
        self.assertLess(terms(ic).index("audit"), terms(ic).index("ledger"))                        # fewer uses, but spread over more folders
        scores = [g["score"] for g in ic.glossary]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_size_limit_and_counts_in_the_text(self):
        ic = build(repo_ctx(), cfg(glossary_size=5))
        self.assertEqual(len(ic.glossary), 5)
        self.assertEqual(ic.glossary_listed, 5)
        self.assertRegex(ic.glossary_text, r"^\w+ \(\d+\)(, \w+ \(\d+\)){4}$")
        big = build(repo_ctx(), cfg(glossary_size=1000))
        self.assertGreater(len(big.glossary), 20)
        small_text = build(repo_ctx(), cfg(glossary_tokens=20))
        self.assertLessEqual(est_tokens(small_text.glossary_text), 20)

    def test_extra_stopwords_and_min_length(self):
        t = terms(build(repo_ctx(), cfg(extra_stopwords=("Ledger",))))
        self.assertNotIn("ledger", t)
        self.assertIn("sms", terms(build(repo_ctx(), cfg(min_word_len=3))))
        self.assertNotIn("sms", terms(build(repo_ctx(), cfg(min_word_len=4))))


class FolderTree(unittest.TestCase):
    def blocks(self, ic):
        return {f["path"]: f["blocks"] for f in ic.folder_tree["folders"]}

    def test_token_budget_is_respected(self):
        for budget in (150, 250, 400, 800, 3000):
            ic = build(repo_ctx(), cfg(tree_tokens=budget))
            self.assertLessEqual(ic.folder_tree["tokens"], budget, budget)
            self.assertEqual(est_tokens(ic.folder_tree["text"]), ic.folder_tree["tokens"])
            self.assertLessEqual(est_tokens(ic.folder_tree["text"]), budget)
        small = next(ic for ic in (build(repo_ctx(), cfg(tree_tokens=b)) for b in range(400, 60, -5)) if ic.folder_tree["omitted_top_level"])
        self.assertIn("smaller top-level folders not shown", small.folder_tree["text"])      # too many top-level folders: the smallest are dropped
        self.assertNotIn("src", small.folder_tree["omitted_top_level"])                       # ... never the largest
        self.assertLessEqual(small.folder_tree["tokens"], small.folder_tree["token_budget"])
        # more budget never shows less
        sizes = [len(build(repo_ctx(), cfg(tree_tokens=b)).folder_tree["folders"]) for b in (150, 250, 400, 800, 3000)]
        self.assertEqual(sizes, sorted(sizes))

    def test_the_largest_folder_is_expanded_first(self):
        full = build(repo_ctx(), cfg(tree_tokens=5000))
        order = full.folder_tree["expansion_order"]
        ctx = repo_ctx()
        tops = {f: ctx.folders[f].blocks for f in ("src", "scripts", "web", "docs", "tests")}
        self.assertEqual(order[0], max(tops, key=tops.get))
        self.assertEqual(order[0], "src")
        # greedy at every step: the folder expanded is the one with most blocks among those visible and not yet expanded
        visible, expanded = [f["path"] for f in full.folder_tree["folders"] if f["depth"] == 0], set()
        kids = {f["path"]: f["children"] for f in full.folder_tree["folders"]}
        for f in order:
            cands = [v for v in visible if v not in expanded and (kids.get(v) or [c for c in ctx.folders if c.startswith(v + "/") and c.count("/") == v.count("/") + 1])]
            self.assertEqual(f, max(cands, key=lambda v: (ctx.folders[v].blocks, -ord(v[0]))), (f, cands))
            expanded.add(f)
            visible += [c for c in ctx.folders if c and c.rsplit("/", 1)[0] == f and "/" in c]
        self.assertEqual(order[:3], ["src", "src/services", "scripts"])           # billing and auth are leaves: nothing to expand

    def test_whenever_the_largest_folder_fits_it_is_expanded_first(self):
        seen = None
        for budget in range(100, 3000, 10):
            ic = build(repo_ctx(), cfg(tree_tokens=budget))
            if "src" in ic.folder_tree["expansion_order"]:
                seen = ic
                break
        self.assertIsNotNone(seen)
        self.assertEqual(seen.folder_tree["expansion_order"][0], "src")
        text = seen.folder_tree["text"]
        self.assertIn("src/ -> ", text)
        self.assertIn("auth/", text)
        self.assertNotIn("scripts/jobs", text)                      # a smaller folder did not take the room first

    def test_line_format(self):
        ic = build(repo_ctx(), cfg(tree_tokens=5000))
        lines = ic.folder_tree["text"].splitlines()
        src = next(ln for ln in lines if ln.startswith("src/"))
        self.assertRegex(src, r"^src/ -> api/, auth/, services/ -> \d+ files \| \d+ files \| \d+ blocks \| \[[a-z]+(, [a-z]+){0,2}\]$")
        nested = next(ln for ln in lines if ln.lstrip().startswith("services/"))
        self.assertTrue(nested.startswith("  services/ -> billing/ -> "))
        deeper = next(ln for ln in lines if ln.lstrip().startswith("billing/"))
        self.assertTrue(deeper.startswith("    billing/"))
        f = next(x for x in ic.folder_tree["folders"] if x["path"] == "src")
        ctx = repo_ctx()
        self.assertEqual((f["files"], f["blocks"], f["direct_files"]), (ctx.folders["src"].files, ctx.folders["src"].blocks, 2))
        self.assertIn(f"{f['files']} files | {f['blocks']} blocks", src)
        # a folder that is not expanded says how many subfolders it has
        small = build(repo_ctx(), cfg(tree_tokens=150))
        self.assertRegex(next(ln for ln in small.folder_tree["text"].splitlines() if ln.startswith("src/")), r"\| \d+ subfolders$")
        self.assertEqual(small.folder_tree["text"].splitlines()[0][:8], "folder/ ")

    def test_bracket_terms_are_glossary_terms_that_describe_the_folder(self):
        ic = build(repo_ctx(), cfg(tree_tokens=5000))
        by = {f["path"]: f["terms"] for f in ic.folder_tree["folders"]}
        gl = set(terms(ic))
        for path, t in by.items():
            self.assertLessEqual(len(t), 3, path)
            self.assertTrue(set(t) <= gl, (path, t))
        self.assertTrue({"invoice", "ledger", "payment"} & set(by["src/services/billing"]))
        self.assertTrue({"session", "token", "login"} & set(by["src/auth"]))
        self.assertEqual(len(build(repo_ctx(), cfg(tree_tokens=5000, terms_per_folder=1)).folder_tree["folders"][0]["terms"]), 1)

    def test_large_child_lists_are_cut(self):
        ic = build(repo_ctx(), cfg(tree_tokens=5000, max_child_names=2))
        self.assertIn("src/ -> auth/, services/, +1 more -> ", ic.folder_tree["text"])      # the two largest children, the rest counted
        self.assertNotIn("  api/", ic.folder_tree["text"])

    def test_a_folder_that_does_not_fit_is_skipped_and_the_next_largest_is_tried(self):
        full = build(repo_ctx(), cfg(tree_tokens=5000)).folder_tree
        self.assertEqual(full["skipped_over_budget"], [])
        order = full["expansion_order"]
        for budget in range(full["tokens"], 60, -1):
            tight = build(repo_ctx(), cfg(tree_tokens=budget)).folder_tree
            self.assertLessEqual(tight["tokens"], budget, budget)
            kept = tight["expansion_order"]
            self.assertEqual(kept, [f for f in order if f in kept], budget)                  # still in largest-first order
            if tight["skipped_over_budget"] and kept and order.index(kept[-1]) > order.index(tight["skipped_over_budget"][0]):
                return                                                                      # a smaller folder was opened past a skipped larger one
        self.fail("no budget produced a skip followed by a smaller expansion")

    def test_repo_root_files_are_counted(self):
        self.assertIn("(+2 files in the repo root)", build(repo_ctx()).folder_tree["text"])


class EntryPoints(unittest.TestCase):
    def test_kinds_then_route_prefix_or_folder_with_counts(self):
        ic = build(repo_ctx(confirmed=True))
        kinds = {k["kind"]: k for k in ic.entry_points["kinds"]}
        self.assertEqual({k: v["count"] for k, v in kinds.items()}, {"process_entry": 1, "cli": 1, "http_route": 1, "test": 1, "unknown": 2})
        self.assertEqual([(g["group"], g["count"]) for g in kinds["http_route"]["groups"]], [("/billing", 1)])      # route prefix, not folder
        self.assertEqual([(g["group"], g["count"]) for g in kinds["unknown"]["groups"]], [("/orders", 2)])
        self.assertEqual([(g["group"], g["count"]) for g in kinds["process_entry"]["groups"]], [("scripts/jobs", 1)])   # folder
        self.assertEqual([(g["group"], g["count"]) for g in kinds["cli"]["groups"]], [("src", 1)])
        self.assertEqual([(g["group"], g["count"]) for g in kinds["test"]["groups"]], [("tests", 1)])
        text = ic.entry_points["text"]
        self.assertIn("http_route: 1 in 1 group -> /billing (1)", text)
        self.assertIn("unknown: 2 in 1 group -> /orders (2)", text)
        self.assertIn("cli: 1 in 1 group -> src (1)", text)
        self.assertLess(text.index("process_entry"), text.index("cli"))                                           # fixed kind order
        self.assertLess(text.index("cli"), text.index("http_route"))
        self.assertEqual(kinds["http_route"]["groups"][0]["levels"], {"confirmed": 1})

    def test_root_candidates_are_counted_not_listed(self):
        ic = build(repo_ctx())
        self.assertGreater(ic.entry_points["root_candidates"], 0)
        self.assertNotIn("orphan", ic.entry_points["text"])
        self.assertRegex(ic.entry_points["text"], r"\(\+\d+ root candidates")

    def test_groups_are_capped_in_the_text_to_fit_the_budget(self):
        full = build(repo_ctx(confirmed=True)).entry_points
        for budget in (full["tokens"], full["tokens"] - 10, 60, 45):
            ic = build(repo_ctx(confirmed=True), cfg(entry_tokens=budget))
            self.assertLessEqual(ic.entry_points["tokens"], budget, budget)
        self.assertIn("more kinds:", build(repo_ctx(confirmed=True), cfg(entry_tokens=45)).entry_points["text"])
        full = build(repo_ctx(), cfg(entry_groups_per_kind=1)).entry_points
        self.assertEqual(len(full["kinds"]), len(build(repo_ctx()).entry_points["kinds"]))     # JSON keeps every group

    def test_counts_and_order_are_by_count_then_name(self):
        ctx = repo_ctx(confirmed=True)
        ic = build(ctx)
        for k in ic.entry_points["kinds"]:
            counts = [g["count"] for g in k["groups"]]
            self.assertEqual(counts, sorted(counts, reverse=True))


class Docs(unittest.TestCase):
    def docs(self, **kw):
        return build(repo_ctx(), cfg(**kw)).docs

    def test_short_readme_in_full_long_ones_as_outline(self):
        d = self.docs()
        text = d["text"]
        self.assertIn("README.md (~", text)
        self.assertIn("[full text]", text)
        self.assertIn("    A shop with billing and auth.", text)                      # the whole README is there
        self.assertIn("    run shop", text)
        web = next(x for x in d["docs"] if x["path"] == "web/README.md")
        self.assertGreater(web["tokens"], 300)
        self.assertIsNone(web["full_text"])
        self.assertNotIn("Some prose", text)                                           # a long README is an outline only
        self.assertIn("web/README.md", text)
        self.assertLess(text.index("README.md (~"), text.index("docs/guide.md"))        # READMEs first
        self.assertEqual(next(x for x in d["docs"] if x["path"] == "README.md")["full_text"], README.strip())

    def test_the_readme_limit_is_configurable(self):
        d = self.docs(readme_full_tokens=5)
        self.assertIsNone(next(x for x in d["docs"] if x["path"] == "README.md")["full_text"])
        self.assertNotIn("[full text]", d["text"])
        self.assertIsNotNone(next(x for x in self.docs(readme_full_tokens=5000)["docs"] if x["path"] == "web/README.md")["full_text"])

    def test_heading_outline_levels_setext_and_rst(self):
        text = self.docs()["text"]
        guide = text[text.index("docs/guide.md"):].split("\ndocs/")[0]
        self.assertRegex(guide, r"docs/guide.md \(~\d+ tokens\)\n    Guide\n      Install\n        From source\n        From pip\n      Deployment\n      Operations")
        self.assertNotIn("not a heading", guide)                                       # inside a code fence
        rst = text[text.index("docs/rst/intro.rst"):]
        self.assertRegex(rst, r"Introduction\n      Deployment notes\n        Details")

    def test_outline_depth_and_heading_cap(self):
        text = self.docs(outline_depth=2)["text"]
        self.assertNotIn("From source", text)
        d = self.docs(outline_depth=3, max_headings_per_doc=2)
        self.assertIn("more headings", d["text"])

    def test_token_budget_and_omitted_count(self):
        full = self.docs()
        for budget in (60, 120, 300, 1800):
            d = self.docs(docs_tokens=budget)
            body = d["text"].split("\n(+")[0]
            self.assertLessEqual(est_tokens(body), budget, budget)
            self.assertEqual(d["omitted"], len(full["docs"]) - len(d["shown"]))
        tiny = self.docs(docs_tokens=60)
        self.assertGreater(tiny["omitted"], 0)
        self.assertIn("more docs not shown", tiny["text"])
        self.assertEqual(len(tiny["docs"]), len(full["docs"]))                          # the JSON still lists them all

    def test_no_docs(self):
        files = {k: v for k, v in FILES.items() if not k.endswith((".md", ".rst"))}
        snap = RepoSnapshot.from_files(files)
        ix = SymbolIndex.build(snap)
        g = build_edges(ix)
        ctx = RepoContext(ix, g, analyze_facts(ix, g))
        d = build(ctx).docs
        self.assertEqual((d["text"], d["shown"], d["omitted"]), ("(no docs)", [], 0))
        self.assertNotIn("deployment", terms(build(ctx)))                              # headings no longer feed the glossary


class Stats(unittest.TestCase):
    def test_counts_match_the_index(self):
        ctx = repo_ctx(confirmed=True)
        ic = build(ctx)
        s = ic.stats
        self.assertEqual(s["languages"]["python"]["files"] + s["languages"]["typescript"]["files"], s["indexed_files"])
        self.assertEqual(s["blocks"], sum(len(r.blocks) for r in ctx.index.records.values()))
        self.assertEqual(s["edges"], len(ctx.graph.edges))
        self.assertEqual(sum(s["edges_by_kind"].values()), s["edges"])
        self.assertEqual(s["hubs"], len(ctx.facts.hubs.hubs))
        structural = [e for e in ctx.graph.edges if e.kind != "containment"]
        self.assertEqual(s["edges_known_pct"], round(100 * sum(e.status == "known" for e in structural) / len(structural), 1))
        self.assertEqual(s["triggers_by_kind"], {"cli": 1, "http_route": 1, "process_entry": 1, "test": 1, "unknown": 2})
        self.assertEqual(s["root_candidates"], sum(t.level == "root_candidate" for t in ctx.facts.triggers.all))
        self.assertGreater(s["files"], s["indexed_files"])                              # docs, pyproject ... are files too
        text = ic.render()
        self.assertIn(f"{s['edges']} edges", text)
        self.assertIn(f"{s['edges_known_pct']}% known", text)
        self.assertIn("python ", text)


class Output(unittest.TestCase):
    def test_render_has_the_five_sections_in_order(self):
        text = build_initial_context(repo_ctx())
        heads = re.findall(r"^## (.*)$", text, re.M)
        self.assertEqual([h.split(" (")[0] for h in heads], ["Repo stats", "Folder tree", "Entry points by kind", "Docs", "Glossary"])

    def test_context_json_and_text_files(self):
        ic = build(repo_ctx(confirmed=True))
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        jp, tp = write_initial_context(ic, d / "initial")
        data = json.loads(jp.read_text())
        self.assertEqual(set(data), {"version", "config", "tokens", "stats", "folder_tree", "entry_points", "docs", "glossary"})
        self.assertEqual(tp.read_text(), ic.render() + "\n")
        self.assertEqual(data["tokens"]["total"], est_tokens(ic.render()))
        self.assertEqual(data["tokens"]["folder_tree"], ic.folder_tree["tokens"])
        self.assertEqual(data["config"]["tree_tokens"], 3000)
        self.assertEqual(len(data["glossary"]), len(ic.glossary))
        self.assertNotIn("text", data["folder_tree"])                                    # the text lives in context.txt
        self.assertEqual(data["folder_tree"]["expansion_order"][0], "src")

    def test_total_size_is_compact(self):
        ic = build(repo_ctx(confirmed=True))
        c = ic.config
        self.assertLessEqual(ic.tokens["total"], c.tree_tokens + c.entry_tokens + c.docs_tokens + c.glossary_tokens + 400)

    def test_deterministic_in_process(self):
        a, b = build(repo_ctx(confirmed=True)), build(repo_ctx(confirmed=True))
        self.assertEqual(a.render(), b.render())
        self.assertEqual(json.dumps(a.to_json(), sort_keys=True), json.dumps(b.to_json(), sort_keys=True))

    def test_deterministic_across_hash_seeds_and_processes(self):
        code = ("import sys, hashlib, json; sys.path.insert(0, 'tests'); import test_initial_context as t; "
                "ic = t.build(t.repo_ctx(confirmed=True)); "
                "print(hashlib.sha256((ic.render() + json.dumps(ic.to_json(), sort_keys=True)).encode()).hexdigest())")
        outs = set()
        for seed in ("0", "1", "12345"):
            import os
            p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed})
            self.assertEqual(p.returncode, 0, p.stderr)
            outs.add(p.stdout.strip())
        self.assertEqual(len(outs), 1)
        self.assertEqual(len(hashlib.sha256(b"x").hexdigest()), len(next(iter(outs))))


class Pipeline(unittest.TestCase):
    def test_run_index_writes_the_initial_context(self):
        import test_changes as t5
        import test_context as t8
        from cards import MockAgent
        from pipeline import PipelineConfig, run_index
        r = t5.Repo()
        self.addCleanup(r.cleanup)
        r.commit("base", t8.BASE)
        r.git("checkout", "-q", "-b", "feature")
        r.commit("feature", t8.FEATURE)
        out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        s = run_index(r.path, str(out), PipelineConfig(base="main", head="feature", initial_context=cfg(tree_tokens=400)), agent=MockAgent())
        self.assertTrue((out / "initial" / "context.json").exists())
        self.assertTrue((out / "initial" / "context.txt").exists())
        self.assertTrue((out / "context.json").exists())                                 # Phase 8's file is untouched
        data = json.loads((out / "initial" / "context.json").read_text())
        self.assertEqual(data["config"]["tree_tokens"], 400)
        self.assertLessEqual(data["folder_tree"]["tokens"], 400)
        self.assertEqual(data["stats"]["edges"], s["counts"]["edges"])
        self.assertEqual(data["stats"]["blocks"], s["counts"]["blocks"])
        self.assertIn("initial_context", s["stages"])
        self.assertEqual(s["stages"]["initial_context"]["tokens"]["total"], data["tokens"]["total"])


if __name__ == "__main__":
    unittest.main()
