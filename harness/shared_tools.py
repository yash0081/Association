"""The tools both loops share. ``register_shared_tools(registry)`` adds them all.

    file_outline(path)                      declarations of a file: block id, kind, lines, signature
    get_block(id)                           code (numbered) + facts (decorators, callers, triggers, hub, reach)
    neighbors(id, direction, kinds)         edges in / out with kind, status, strength
    grep(pattern, scope)                    ripgrep over the snapshot, capped
    read_doc(path, section)                 doc list / outline / one section
    list_entry_points(kind, prefix)         triggers grouped by kind, then route prefix or folder
    expand_folder(path)                     STUB: child folders and files with counts and top terms
    set_hypothesis / add_question / note    appended to runs/<id>/notes.md and kept in the loop state
    resolve_question(question_id, answer)   (added: add_question needs a way to close what it opens)
    expand_issue(issue_id)                  full evidence for one issue (the checker that fills the issues arrives in Phase 15)
"""
from __future__ import annotations

import difflib
import posixpath
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from fnmatch import fnmatch

from adapter.schema import EDGE_KINDS
from cards.card import block_text

from .repo import FolderStat, doc_sections, top_terms
from .tools import Tool, ToolContext, ToolRegistry, obj
from .util import est_tokens

S = {"type": "string"}


def _edge_end(e, side: str, hubs) -> str:
    if side == "out":
        t = e.target_block or (f"external:{e.target_external}" if e.target_external else
                               f"?{e.target_name or '?'}" + (f" ({len(e.candidates)} candidates)" if e.candidates else ""))
    else:
        t = e.source
    return t + (" [hub]" if hubs.is_hub(t) else "")


# ---- file_outline -----------------------------------------------------------------------------------------------------------
def file_outline(ctx: ToolContext, path: str) -> str:
    r = ctx.repo
    path = path.strip().removeprefix("./")
    rec = r.index.records.get(path)
    if rec is None:
        if r.snapshot.exists(path):
            return f"{path} exists but has no indexed declarations (language not supported, or excluded from the index)."
        near = difflib.get_close_matches(path, list(r.index.records), 5)
        return f"error: no such file {path!r}." + (f" Similar: {', '.join(near)}" if near else "")
    ctx.state.coverage.touch(path)
    entry = {e.block_id: f"{e.level}/{e.kind}" for e in r.entries}
    lines = [f"{path} ({rec.language}, {len(rec.blocks)} blocks)"]
    for b in sorted(rec.blocks, key=lambda b: (b["start"] or 0, b["id"])):
        if b["kind"] == "file":
            lines.append(f"file-level block: {b['id']}")
            continue
        bf = r.facts.blocks.get(b["id"])
        sig = (bf.signature if bf else b.get("signature")) or ""
        flags = (" exported" if bf and bf.exported else "") + (f" TRIGGER:{entry[b['id']]}" if b["id"] in entry else "")
        lines.append(f"{'  ' * b['name_path'].count('.')}L{b['start']}-{b['end']} {b['kind']} {b['name_path']} [{b['id']}]"
                     f"{flags}" + (f"  {sig}" if sig else ""))
    return "\n".join(lines)


# ---- get_block ----------------------------------------------------------------------------------------------------------------
def get_block(ctx: ToolContext, id: str) -> str:
    r = ctx.repo
    b = r.blocks.get(id)
    if b is None:
        near = r.similar_blocks(id)
        return f"error: unknown block {id!r}." + (f" Did you mean: {', '.join(near)}" if near else " Use file_outline to see a file's block ids.")
    ctx.state.coverage.touch(id.split("::", 1)[0])
    bf = r.facts.blocks.get(id)
    head = [f"id: {id}", f"kind: {b['kind']}   lines: {b['start']}-{b['end']}"]
    if bf:
        if bf.signature:
            head.append(f"signature: {bf.signature}")
        if bf.decorators:
            head.append("decorators: " + "; ".join(f"@{d.text}{' (external)' if d.external else ''}" for d in bf.decorators))
        head.append(f"exported: {'yes' if bf.exported else 'no'}   known callers: {bf.known_callers} "
                    f"({bf.known_callers_non_test} outside tests)" + ("   test file" if bf.is_test_path else "")
                    + ("   generated path" if bf.is_generated_path else ""))
        if bf.passed_into:
            head.append("passed into: " + "; ".join(f"{p.callee}(arg {p.keyword or p.position}) at line {p.line}" for p in bf.passed_into[:5]))
    hub = r.facts.hubs.hubs.get(id)
    if hub:
        head.append(f"HUB: {hub.incoming} incoming edges from {hub.dirs} directories ({hub.reason})")
    trig = r.facts.triggers.of(id)
    if trig:
        head.append("triggers: " + "; ".join(f"{t.level}/{t.kind} via {t.source}" for t in trig))
    if id in r.confirmed:
        c = r.confirmed[id]
        head.append(f"confirmed by agent: {c.kind} ({c.label})")
    if r.reach is not None and id in r.reach.blocks:
        br = r.reach.blocks[id]
        if br.triggers:
            head.append(f"reach: {len(br.triggers)} trigger(s), nearest {br.min_distance} edge(s) away; kinds {dict(sorted(br.kind_counts.items()))}")
        if br.tests:
            head.append(f"reached by {br.test_count} test(s)")
    code = block_text(r.index, id, max_chars=8000) or "(no source)"
    return "\n".join(head) + "\ncode:\n" + code


# ---- neighbors ----------------------------------------------------------------------------------------------------------------
def neighbors(ctx: ToolContext, id: str, direction: str = "both", kinds: list[str] | None = None, limit: int = 40) -> str:
    r = ctx.repo
    if id not in r.blocks:
        near = r.similar_blocks(id)
        return f"error: unknown block {id!r}." + (f" Did you mean: {', '.join(near)}" if near else "")
    g, hubs = r.graph, r.facts.hubs
    rows = []
    if direction in ("out", "both"):
        rows += [("->", e) for e in g.outgoing(id, kinds=kinds)]
    if direction in ("in", "both"):
        rows += [("<-", e) for e in g.incoming(id, kinds=kinds)]
    rows.sort(key=lambda x: (-g.strength(x[1]), x[1].kind, x[0], _edge_end(x[1], "out" if x[0] == "->" else "in", hubs)))
    counts = Counter(f"{d}{e.kind}/{e.status}" for d, e in rows)
    head = f"{id}: {len(rows)} edges" + (f" ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))})" if rows else "")
    out = [head + ("   [hub]" if hubs.is_hub(id) else "")]
    for d, e in rows[:limit]:
        out.append(f"{d} {_edge_end(e, 'out' if d == '->' else 'in', hubs)}  {e.kind} {e.status} strength={g.strength(e):.2f}"
                   + (f" line {e.line}" if e.line else ""))
    if len(rows) > limit:
        out.append(f"... {len(rows) - limit} more edges not shown (raise limit, or filter with kinds / direction)")
    return "\n".join(out)


# ---- grep ---------------------------------------------------------------------------------------------------------------------
def grep(ctx: ToolContext, pattern: str, scope: str | None = None, max_results: int = 40, ignore_case: bool = False) -> str:
    r = ctx.repo
    try:
        rx = re.compile(pattern, re.I if ignore_case else 0)
    except re.error as e:
        return f"error: invalid regex ({e})"
    paths = r._all_paths()
    if scope:
        sc = scope.strip().removeprefix("./")
        paths = [p for p in paths if (fnmatch(p, sc) if any(c in sc for c in "*?[") else p == sc or p.startswith(sc.rstrip("/") + "/"))]
        if not paths:
            return f"error: no files match scope {scope!r}"
    rg = shutil.which("rg") if r.repo_path else None
    if rg:                                                  # ripgrep narrows the files; the snapshot (not the work tree) supplies the lines
        p = subprocess.run([rg, "-l", "--no-messages", *(["-i"] if ignore_case else []), "-e", pattern, "."], cwd=r.repo_path, capture_output=True)
        if p.returncode in (0, 1):
            hit = {ln[2:] if ln.startswith("./") else ln for ln in p.stdout.decode("utf8", "replace").splitlines()}
            paths = [x for x in paths if x in hit]
    shown, total, files = [], 0, 0
    for path in paths:
        data = r.snapshot.read(path)
        if not data or b"\0" in data[:4096]:
            continue
        per_file = 0
        for n, line in enumerate(data.decode("utf8", "replace").splitlines(), 1):
            if rx.search(line):
                if per_file == 0:
                    files += 1
                per_file += 1
                total += 1
                if len(shown) < max_results and per_file <= 5:
                    shown.append(f"{path}:{n}: {line.strip()[:200]}")
    if not total:
        return f"no matches for {pattern!r}" + (f" under {scope}" if scope else "")
    tail = f"{total} matches in {files} files" + (f" (showing {len(shown)}; at most 5 per file; narrow the scope or the pattern)" if len(shown) < total else "")
    return "\n".join([*shown, tail])


# ---- read_doc -----------------------------------------------------------------------------------------------------------------
def read_doc(ctx: ToolContext, path: str | None = None, section: str | None = None) -> str:
    r = ctx.repo
    if not path:
        docs = r.doc_files()
        return "\n".join(f"{p} (~{est_tokens(r.read_text(p) or '')} tokens)" for p in docs) or "no doc files in this repository"
    path = path.strip().removeprefix("./")
    text = r.read_text(path)
    if text is None:
        near = difflib.get_close_matches(path, r.doc_files(), 5)
        return f"error: no such file {path!r}." + (f" Similar: {', '.join(near)}" if near else " Call read_doc with no path to list docs.")
    secs = doc_sections(text, path)
    lines = text.splitlines()
    if not section:
        out = [f"{path} (~{est_tokens(text)} tokens, {len(lines)} lines). Sections (pass section=<title> to read one):"]
        out += [f"{'  ' * (s.level - 1)}L{s.start} {s.title} (~{est_tokens(chr(10).join(lines[s.start - 1:s.end]))} tokens)" for s in secs]
        return "\n".join(out)
    want = section.strip().lower()
    hits = [s for s in secs if s.title.lower() == want] or [s for s in secs if want in s.title.lower()]
    if not hits:
        return f"error: no section matching {section!r} in {path}. Sections: " + "; ".join(s.title for s in secs[:30])
    if len(hits) > 1:
        return f"error: {len(hits)} sections match {section!r}: " + "; ".join(f"{s.title} (L{s.start})" for s in hits) + ". Use a longer title."
    s = hits[0]
    return f"{path} L{s.start}-{s.end}\n" + "\n".join(lines[s.start - 1:s.end])


# ---- list_entry_points ---------------------------------------------------------------------------------------------------------
def list_entry_points(ctx: ToolContext, kind: str | None = None, prefix: str | None = None) -> str:
    ents = [e for e in ctx.repo.entries if (not kind or e.kind == kind)
            and (not prefix or e.group == prefix or e.group.startswith(prefix.rstrip("/") + "/") or e.group.startswith(prefix))]
    if not ents:
        return "no entry points" + (f" of kind {kind}" if kind else "") + (f" under {prefix}" if prefix else "") + \
            " (root candidates are not listed until the agent confirms them)"
    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for e in ents:
        groups[e.kind][e.group].append(e)
    out = [f"{len(ents)} entry points"]
    members = bool(prefix) or len(ents) <= 25
    for k, g in groups.items():
        out.append(f"{k}: {sum(len(v) for v in g.values())}")
        for grp, es in sorted(g.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            out.append(f"  {grp}: {len(es)}")
            if members:
                out += [f"    [{e.level}] {e.block_id}  {e.text[:100]}  ({e.source})" for e in es]
    if not members:
        out.append("(more than 25: pass kind and prefix to list the members of one group)")
    return "\n".join(out)


# ---- expand_folder (stub) -------------------------------------------------------------------------------------------------------
def expand_folder(ctx: ToolContext, path: str = "") -> str:
    r = ctx.repo
    path = path.strip().strip("/")
    if path and path not in r.folders:
        near = difflib.get_close_matches(path, [f for f in r.folders if f], 5)
        return f"error: no such folder {path!r}." + (f" Similar: {', '.join(near)}" if near else "")
    if path:
        ctx.state.coverage.touch(path)
    dirs, files = r.children(path)
    out = [f"{path or '.'}/ (STUB: patterns come later; terms are the folder's most frequent identifier words)"]
    out.append("folders:")
    for d in dirs:
        s = r.folders.get(d, FolderStat())
        out.append(f"  {d.rsplit('/', 1)[-1]}/ ({s.files} files, {s.blocks} blocks) [{', '.join(top_terms(s.terms, 4))}]")
    out.append("files:")
    for f in files:
        rec = r.index.records.get(f)
        out.append(f"  {posixpath.basename(f)}" + (f" ({len(rec.blocks)} blocks)" if rec else ""))
    return "\n".join(out)


# ---- notes, hypotheses, questions, issues ---------------------------------------------------------------------------------------
def set_hypothesis(ctx: ToolContext, scope: str, text: str) -> str:
    ctx.state.set_hypothesis(scope, text)
    ctx.run.append_note(ctx.agent, ctx.state.step, "hypothesis", text, scope)
    return f"recorded hypothesis for {scope}"


def add_question(ctx: ToolContext, text: str, est_blocks: int = 0) -> str:
    q = ctx.state.add_question(text, est_blocks)
    ctx.run.append_note(ctx.agent, ctx.state.step, f"question {q.id} (~{q.est_blocks} blocks)", text)
    return f"added {q.id} (~{q.est_blocks} blocks)"


def resolve_question(ctx: ToolContext, question_id: str, answer: str = "") -> str:
    q = ctx.state.resolve_question(question_id, answer)
    if q is None:
        return f"error: no question {question_id!r}. Open: {', '.join(x.id for x in ctx.state.open_questions()) or 'none'}"
    ctx.run.append_note(ctx.agent, ctx.state.step, f"answer to {q.id}", f"{q.text}\n=> {answer}")
    return f"{q.id} answered"


def note(ctx: ToolContext, text: str) -> str:
    ctx.state.add_note(text)
    ctx.run.append_note(ctx.agent, ctx.state.step, "note", text)
    return "noted"


def expand_issue(ctx: ToolContext, issue_id: str) -> str:
    i = ctx.state.issues.get(issue_id)
    if i is None:
        return f"error: no issue {issue_id!r}. Open issues: {', '.join(x.id for x in ctx.state.open_issues()) or 'none'}"
    return f"{i.id} (severity {i.severity:g}, {i.status}): {i.summary}\n{i.evidence or '(no evidence recorded)'}"


# ---- registration -----------------------------------------------------------------------------------------------------------------
def register_shared_tools(reg: ToolRegistry) -> ToolRegistry:
    T = lambda *a, **k: reg.register(Tool(*a, **k))                                                       # noqa: E731
    T("file_outline", "Declarations in a file with block ids, kinds, line ranges, signatures, and which are entry points.",
      obj({"path": {**S, "description": "repo-relative file path"}}, ["path"]), file_outline, "low", 1500, "get_block on one declaration id")
    T("get_block", "Source code of one block (numbered lines) plus facts: decorators, callers, triggers, hub status, reach.",
      obj({"id": {**S, "description": "block id, e.g. src/a.py::Foo.bar"}}, ["id"]), get_block, "medium", 1800,
      "file_outline, then get_block on a smaller child block")
    T("neighbors", "Edges into and out of a block with kind, status and strength, strongest first.",
      obj({"id": S, "direction": {"type": "string", "enum": ["in", "out", "both"]},
           "kinds": {"type": "array", "items": {"type": "string", "enum": list(EDGE_KINDS)}},
           "limit": {"type": "integer", "minimum": 1, "maximum": 200}}, ["id"]), neighbors, "low", 1500,
      "kinds=[...], direction='in' or 'out', or a larger limit")
    T("grep", "Regex search over the repository files (ripgrep), capped.",
      obj({"pattern": S, "scope": {**S, "description": "folder, file or glob to search under"},
           "max_results": {"type": "integer", "minimum": 1, "maximum": 200}, "ignore_case": {"type": "boolean"}}, ["pattern"]),
      grep, "medium", 1200, "a narrower scope or a more specific pattern")
    T("read_doc", "No path: list doc files. A path: its outline. A path and section: that section's text.",
      obj({"path": S, "section": {**S, "description": "heading title (or part of it)"}}), read_doc, "medium", 2000,
      "read_doc(path, section=<title>) for one section")
    T("list_entry_points", "Entry points (triggers) grouped by kind, then by route prefix or folder; pass both to list members.",
      obj({"kind": S, "prefix": {**S, "description": "route prefix such as /orders, or a folder"}}), list_entry_points, "low", 1200,
      "the kind and prefix filters")
    T("expand_folder", "STUB. Child folders and files of a folder with file counts, block counts and top terms.",
      obj({"path": {**S, "description": "folder; empty for the repo root"}}), expand_folder, "low", 1200, "expand_folder on one child folder")
    T("set_hypothesis", "Record a claim about a scope (a folder, a component). Replaces the earlier claim for that scope.",
      obj({"scope": S, "text": S}, ["scope", "text"]), set_hypothesis, "low", 200, inline=True)
    T("add_question", "Record something you still need to find out, with an estimate of how many blocks it affects.",
      obj({"text": S, "est_blocks": {"type": "integer", "minimum": 0}}, ["text"]), add_question, "low", 200, inline=True)
    T("resolve_question", "Close a question you have answered.",
      obj({"question_id": S, "answer": S}, ["question_id"]), resolve_question, "low", 200, inline=True)
    T("note", "Keep a note for later (written to the run's notes.md).", obj({"text": S}, ["text"]), note, "low", 200, inline=True)
    T("expand_issue", "Full evidence for one issue from the issue list.", obj({"issue_id": S}, ["issue_id"]), expand_issue, "medium", 2500)
    return reg


SHARED_TOOL_NAMES = ("file_outline", "get_block", "neighbors", "grep", "read_doc", "list_entry_points", "expand_folder",
                     "set_hypothesis", "add_question", "resolve_question", "note", "expand_issue")
