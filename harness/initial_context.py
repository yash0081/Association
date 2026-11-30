"""The initial context of the column loop (docs/column finding and row finding loops.md, "Inputs"): a compact, model-free summary
of the index that goes into the static part of the prompt.

    stats          languages, file / block counts, edges by kind and % known, triggers by kind, hubs
    folder_tree    top-level folders, then the largest folder (by block count) expanded one at a time while the text stays under a
                   token budget. Line:  src/ -> auth/, services/ -> 4 files | 44 files | 312 blocks | [login, token, session]
                   (child folders -> direct files | all files | blocks | top glossary terms of the folder)
    entry_points   triggers by kind, then by route prefix (http) or folder, with counts
    docs           heading outline of every doc; a short README (under ~300 tokens) in full
    glossary       frequent domain terms from identifiers, folder names and doc headings, ranked by frequency x number of folders

``build(repo_ctx, cfg)`` returns an ``InitialContext``; ``.to_json()`` / ``write_initial_context`` give context.json, ``.render()`` the
text for prompts. Same index, same config -> same bytes.

Choices the spec leaves open: folders are expanded largest first, and one whose children do not fit the budget is skipped
(the next largest that fits is tried, so the order is largest-first among the folders that fit); an expansion shows the
``max_child_names`` largest children, the rest are only counted; a
folder's bracket terms are the glossary terms ranked by count in the folder x rarity
across folders (so "billing" beats a word that is in every folder); test and generated files do not feed the glossary.
"""
from __future__ import annotations

import json
import math
import posixpath
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from changes.segment import Config as ChangesConfig
from changes.segment import path_is_generated
from facts.blocks import is_test_path

from .repo import RepoContext, doc_sections
from .util import est_tokens
from .words import split_words

VERSION = 1


@dataclass(frozen=True)
class InitialContextConfig:
    tree_tokens: int = 3000                 # budget of the folder-tree section (its text, legend included)
    terms_per_folder: int = 3
    max_child_names: int = 12               # child folders named on a folder's own line
    entry_tokens: int = 700
    entry_groups_per_kind: int = 8          # groups named per kind in the text (all are in the JSON)
    docs_tokens: int = 1800
    outline_depth: int = 3                  # heading levels listed
    max_headings_per_doc: int = 25
    readme_full_tokens: int = 300           # a README up to this size is included whole
    glossary_size: int = 100
    glossary_tokens: int = 900
    min_word_len: int = 3
    extra_stopwords: tuple[str, ...] = ()


# ---- scan: directories, files, words ----------------------------------------------------------------------------------------
class _Scan:
    """Everything the sections need, computed once from the RepoContext."""

    def __init__(self, ctx: RepoContext, cfg: InitialContextConfig):
        self.ctx, self.cfg = ctx, cfg
        paths = ctx._all_paths()
        self.paths = paths
        self.direct: Counter = Counter(posixpath.dirname(p) for p in paths)
        dirs = {""}
        for p in paths:
            dirs.update(ctx.ancestors(p))
        self.dirs = sorted(dirs)
        self.children: dict[str, list[str]] = defaultdict(list)
        for d in self.dirs:
            if d:
                self.children[posixpath.dirname(d)].append(d)
        extra = frozenset(w.lower() for w in cfg.extra_stopwords)
        self.split = lambda text: split_words(text, cfg.min_word_len, extra)
        # glossary raw data: term -> count, term -> directories, and per-folder counts (cumulative up the tree)
        self.count: Counter = Counter()
        self.where: dict[str, set[str]] = defaultdict(set)
        self.local: dict[str, Counter] = defaultdict(Counter)
        gen = ChangesConfig().generated_path_patterns
        for path, rec in sorted(ctx.index.records.items()):
            if is_test_path(path) or path_is_generated(path, gen):
                continue
            d = posixpath.dirname(path)
            for b in rec.blocks:
                if b["name_path"]:
                    for part in b["name_path"].split("."):
                        for w in self.split(part):
                            self._add(w, d)
        for d in self.dirs:
            if d:
                for w in self.split(posixpath.basename(d)):
                    self._add(w, d)
        for doc in sorted(ctx.doc_files()):
            for s in doc_sections(ctx.read_text(doc) or "", doc):
                if s.title != "(whole file)":
                    for w in self.split(s.title):
                        self._add(w, posixpath.dirname(doc))

    def _add(self, word: str, directory: str) -> None:
        self.count[word] += 1
        self.where[word].add(directory)
        for a in self.ctx.ancestors(directory + "/_"):
            self.local[a][word] += 1


def _glossary(scan: _Scan, cfg: InitialContextConfig) -> list[dict]:
    rows = [{"term": t, "count": c, "folders": len(scan.where[t]), "score": c * len(scan.where[t])} for t, c in scan.count.items()]
    rows.sort(key=lambda r: (-r["score"], -r["count"], r["term"]))
    return rows[:cfg.glossary_size]


def _folder_terms(scan: _Scan, glossary: list[dict], folder: str, k: int) -> list[str]:
    gl = {g["term"]: g["folders"] for g in glossary}
    n = max(1, len(scan.dirs))
    local = scan.local.get(folder, {})
    scored = [(c * (1 + math.log(n / gl[t])), t) for t, c in local.items() if t in gl]
    scored.sort(key=lambda x: (-round(x[0], 6), x[1]))
    return [t for _, t in scored[:k]]


# ---- sections ---------------------------------------------------------------------------------------------------------------
LEGEND = ("folder/ -> child folders -> direct files | all files | blocks | [top terms]. A line without the `-> children ->` part is not "
          "expanded; `N subfolders` says how many it has (expand_folder opens one).")


def _tree(scan: _Scan, glossary: list[dict], cfg: InitialContextConfig) -> dict:
    ctx = scan.ctx
    stat = lambda f: ctx.folders.get(f)                                                              # noqa: E731
    blocks = lambda f: stat(f).blocks if stat(f) else 0                                              # noqa: E731
    files = lambda f: stat(f).files if stat(f) else 0                                                # noqa: E731
    def shown_kids(f: str) -> list[str]:
        """The children an expansion shows: the ``max_child_names`` largest by blocks (the rest are only counted), sorted by name."""
        kids = scan.children.get(f, [])
        return sorted(sorted(kids, key=lambda k: (-blocks(k), k))[:cfg.max_child_names])

    tops = sorted(scan.children.get("", []))
    root_files = scan.direct.get("", 0)
    omitted: list[str] = []

    def line(f: str, shown: dict[str, bool]) -> str:
        depth = f.count("/")
        name = f.rsplit("/", 1)[-1] + "/"
        kids = scan.children.get(f, [])
        terms = _folder_terms(scan, glossary, f, cfg.terms_per_folder)
        tail = f"{scan.direct.get(f, 0)} files | {files(f)} files | {blocks(f)} blocks | [{', '.join(terms)}]"
        if shown.get(f) and kids:
            names = [k.rsplit("/", 1)[-1] + "/" for k in shown_kids(f)]
            listed = ", ".join(names) + (f", +{len(kids) - len(names)} more" if len(kids) > len(names) else "")
            return f"{'  ' * depth}{name} -> {listed} -> {tail}"
        return f"{'  ' * depth}{name} -> {tail}" + (f" | {len(kids)} subfolders" if kids else "")

    def render(visible: list[str], expanded: dict[str, bool]) -> list[str]:
        out = [LEGEND]
        out += [line(f, expanded) for f in sorted(visible)]
        if root_files:
            out.append(f"(+{root_files} files in the repo root)")
        if omitted:
            out.append(f"(+{len(omitted)} smaller top-level folders not shown: {', '.join(sorted(omitted)[:10])}"
                       + (", ..." if len(omitted) > 10 else "") + ")")
        return out

    visible, expanded = list(tops), {}
    while est_tokens("\n".join(render(visible, expanded))) > cfg.tree_tokens and len(visible) > 1:      # too many top-level folders
        drop = min(visible, key=lambda f: (blocks(f), f))
        visible.remove(drop)
        omitted.append(drop)
    order: list[str] = []
    skipped: set[str] = set()
    while True:
        cands = sorted((f for f in visible if not expanded.get(f) and scan.children.get(f) and f not in skipped), key=lambda f: (-blocks(f), f))
        for f in cands:                                                        # the largest first; one whose children do not fit is skipped
            trial_visible = visible + shown_kids(f)
            if est_tokens("\n".join(render(trial_visible, {**expanded, f: True}))) <= cfg.tree_tokens:
                visible, expanded[f] = trial_visible, True
                order.append(f)
                break
            skipped.add(f)
        else:
            break
    lines = render(visible, expanded)
    text = "\n".join(lines)
    return {"token_budget": cfg.tree_tokens, "tokens": est_tokens(text), "expansion_order": order, "skipped_over_budget": sorted(skipped),
            "root_files": root_files, "omitted_top_level": sorted(omitted),
            "folders": [{"path": f, "depth": f.count("/"), "expanded": bool(expanded.get(f)), "children": scan.children.get(f, []),
                         "direct_files": scan.direct.get(f, 0), "files": files(f), "blocks": blocks(f),
                         "terms": _folder_terms(scan, glossary, f, cfg.terms_per_folder)} for f in sorted(visible)],
            "text": text}


def _entries(scan: _Scan, cfg: InitialContextConfig) -> dict:
    by_kind: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for e in scan.ctx.entries:
        by_kind[e.kind][e.group][e.level] += 1
    from facts.triggers import KINDS
    kinds = sorted(by_kind, key=lambda k: (KINDS.index(k) if k in KINDS else 99, k))
    data = [{"kind": k, "count": sum(sum(c.values()) for c in by_kind[k].values()),
             "groups": [{"group": g, "count": sum(c.values()), "levels": dict(sorted(c.items()))}
                        for g, c in sorted(by_kind[k].items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))]} for k in kinds]
    roots = sum(1 for t in scan.ctx.facts.triggers.all if t.level == "root_candidate")

    def render(groups_per_kind: int, n_kinds: int) -> str:
        out = []
        for d in data[:n_kinds]:
            shown = ", ".join(f"{g['group']} ({g['count']})" for g in d["groups"][:groups_per_kind])
            more = len(d["groups"]) - groups_per_kind
            out.append(f"{d['kind']}: {d['count']} in {len(d['groups'])} group{'s' if len(d['groups']) != 1 else ''} -> {shown}"
                       + (f", +{more} more groups" if more > 0 else ""))
        if n_kinds < len(data):
            out.append(f"(+{len(data) - n_kinds} more kinds: {', '.join(d['kind'] for d in data[n_kinds:])})")
        out.append(f"(+{roots} root candidates: blocks nothing calls, not yet judged; not counted above)")
        return "\n".join(out) if data else f"(no certain or likely entry points found; {roots} unjudged root candidates)"
    g, n = cfg.entry_groups_per_kind, len(data)
    while g > 1 and est_tokens(render(g, n)) > cfg.entry_tokens:           # first name fewer groups per kind, then fewer kinds
        g -= 1
    while n > 1 and est_tokens(render(g, n)) > cfg.entry_tokens:
        n -= 1
    text = render(g, n)
    return {"token_budget": cfg.entry_tokens, "tokens": est_tokens(text), "kinds": data, "root_candidates": roots, "text": text}


def _docs(scan: _Scan, cfg: InitialContextConfig) -> dict:
    ctx = scan.ctx
    items = []
    for p in ctx.doc_files():
        text = ctx.read_text(p) or ""
        secs = [s for s in doc_sections(text, p) if s.title != "(whole file)"]
        tokens = est_tokens(text)
        readme = posixpath.basename(p).lower().startswith("readme")
        items.append({"path": p, "tokens": tokens, "lines": len(text.splitlines()), "readme": readme,
                      "full_text": text.strip() if readme and tokens <= cfg.readme_full_tokens else None,
                      "outline": [{"level": s.level, "title": s.title, "line": s.start} for s in secs]})
    items.sort(key=lambda d: (not d["readme"], d["path"].count("/"), d["path"]))

    def block(d: dict, depth: int, max_heads: int) -> str:
        head = f"{d['path']} (~{d['tokens']} tokens)"
        if d["full_text"] is not None:
            return head + " [full text]\n" + "\n".join("    " + ln for ln in d["full_text"].splitlines())
        heads = [h for h in d["outline"] if h["level"] <= depth][:max_heads]
        if not heads:
            return head + " (no headings)"
        base = min(h["level"] for h in heads)
        cut = len([h for h in d["outline"] if h["level"] <= depth]) - len(heads)
        return head + "\n" + "\n".join(f"    {'  ' * (h['level'] - base)}{h['title']}" for h in heads) + (f"\n    ... +{cut} more headings" if cut > 0 else "")
    out, used, shown = [], 0, []
    for d in items:
        for depth, heads in ((cfg.outline_depth, cfg.max_headings_per_doc), (min(2, cfg.outline_depth), 8)):
            b = block(d, depth, heads)
            if used + est_tokens(b) + 1 <= cfg.docs_tokens:
                out.append(b)
                used += est_tokens(b) + 1
                shown.append(d["path"])
                break
        else:
            break
    left = len(items) - len(shown)
    text = "\n".join(out) if out else "(no docs)"
    if left:
        text += f"\n(+{left} more docs not shown; read_doc with no path lists them all)"
    return {"token_budget": cfg.docs_tokens, "tokens": est_tokens(text), "shown": shown, "omitted": left,
            "docs": [{k: v for k, v in d.items()} for d in items], "text": text}


def _stats(scan: _Scan) -> dict:
    ctx = scan.ctx
    langs: dict[str, dict] = {}
    for rec in ctx.index.records.values():
        e = langs.setdefault(rec.language, {"files": 0, "blocks": 0})
        e["files"] += 1
        e["blocks"] += len(rec.blocks)
    edges = ctx.graph.edges
    kinds = Counter(e.kind for e in edges)
    structural = [e for e in edges if e.kind != "containment"]
    known = sum(1 for e in structural if e.status == "known")
    trig = Counter(e.kind for e in ctx.entries)
    return {"files": len(scan.paths), "indexed_files": len(ctx.index.records), "folders": len(scan.dirs) - 1,
            "blocks": sum(len(r.blocks) for r in ctx.index.records.values()),
            "languages": dict(sorted(langs.items())), "edges": len(edges), "edges_by_kind": dict(sorted(kinds.items())),
            "edges_known_pct": round(100 * known / len(structural), 1) if structural else None,
            "edges_known_pct_incl_containment": round(100 * sum(1 for e in edges if e.status == "known") / len(edges), 1) if edges else None,
            "triggers_by_kind": dict(sorted(trig.items())),
            "root_candidates": sum(1 for t in ctx.facts.triggers.all if t.level == "root_candidate"),
            "hubs": len(ctx.facts.hubs.hubs)}


def _stats_text(s: dict) -> str:
    langs = ", ".join(f"{k} {v['files']} files/{v['blocks']} blocks" for k, v in s["languages"].items()) or "none"
    pct = f"{s['edges_known_pct']}% known (excluding containment)" if s["edges_known_pct"] is not None else "no edges"
    trig = ", ".join(f"{k} {v}" for k, v in s["triggers_by_kind"].items()) or "none"
    return (f"{s['files']} files in {s['folders']} folders; indexed: {s['indexed_files']} files, {s['blocks']} blocks ({langs})\n"
            f"{s['edges']} edges: {', '.join(f'{k} {v}' for k, v in s['edges_by_kind'].items()) or 'none'}; {pct}\n"
            f"triggers by kind: {trig}; {s['root_candidates']} root candidates; {s['hubs']} hubs")


def _glossary_text(rows: list[dict], cfg: InitialContextConfig) -> tuple[str, int]:
    out, used = [], 0
    for r in rows:
        piece = f"{r['term']} ({r['count']})"
        if used + est_tokens(piece) + 1 > cfg.glossary_tokens:
            break
        out.append(piece)
        used += est_tokens(piece) + 1
    return ", ".join(out) or "(none)", len(out)


# ---- the result ---------------------------------------------------------------------------------------------------------------
@dataclass
class InitialContext:
    config: InitialContextConfig
    stats: dict
    folder_tree: dict
    entry_points: dict
    docs: dict
    glossary: list[dict]
    glossary_text: str = ""
    glossary_listed: int = 0
    tokens: dict = field(default_factory=dict)

    def sections(self) -> list[tuple[str, str]]:
        return [("Repo stats", _stats_text(self.stats)),
                ("Folder tree", self.folder_tree["text"]),
                ("Entry points by kind (list_entry_points for the members)", self.entry_points["text"]),
                ("Docs (read_doc for an outline or a section)", self.docs["text"]),
                (f"Glossary (term (count); top {self.glossary_listed} by frequency x folders)", self.glossary_text)]

    def render(self) -> str:
        return "\n\n".join(f"## {t}\n{b}" for t, b in self.sections())

    def to_json(self) -> dict:
        tree = {k: v for k, v in self.folder_tree.items() if k != "text"}
        entries = {k: v for k, v in self.entry_points.items() if k != "text"}
        docs = {k: v for k, v in self.docs.items() if k != "text"}
        return {"version": VERSION, "config": asdict(self.config), "tokens": self.tokens, "stats": self.stats, "folder_tree": tree,
                "entry_points": entries, "docs": docs, "glossary": self.glossary}


def build(ctx: RepoContext, cfg: InitialContextConfig | None = None) -> InitialContext:
    cfg = cfg or InitialContextConfig()
    scan = _Scan(ctx, cfg)
    glossary = _glossary(scan, cfg)
    stats = _stats(scan)
    tree, entries, docs = _tree(scan, glossary, cfg), _entries(scan, cfg), _docs(scan, cfg)
    gtext, listed = _glossary_text(glossary, cfg)
    ic = InitialContext(cfg, stats, tree, entries, docs, glossary, gtext, listed)
    ic.tokens = {"stats": est_tokens(_stats_text(stats)), "folder_tree": tree["tokens"], "entry_points": entries["tokens"],
                 "docs": docs["tokens"], "glossary": est_tokens(gtext), "total": est_tokens(ic.render())}
    return ic


def build_initial_context(ctx: RepoContext, cfg: InitialContextConfig | None = None) -> str:
    """The rendered text (what goes into the prompt)."""
    return build(ctx, cfg).render()


def write_initial_context(ic: InitialContext, directory: str | Path) -> tuple[Path, Path]:
    """``context.json`` (everything, structured) and ``context.txt`` (the rendered prompt text)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    jp, tp = d / "context.json", d / "context.txt"
    jp.write_text(json.dumps(ic.to_json(), indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf8")
    tp.write_text(ic.render() + "\n", encoding="utf8")
    return jp, tp
