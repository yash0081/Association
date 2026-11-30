"""Turn one version of one file into segments (the units changed lines are mapped onto).

Modes, decided per file version (first match wins):
  generated  one block for the file   (.gitattributes linguist-generated, "DO NOT EDIT"/"generated" header
                                       in a leading comment, path patterns such as dist/, build/, *_pb2.py, *.gen.*)
  binary     one block for the file   (NUL byte)
  markdown   one block per heading section (+ one for text before the first heading)
  config     one block for the file   (json/yaml/toml/ini/... and a few well-known names)
  code       tree-sitter blocks       (python, js/jsx, ts, tsx) via adapter.parse_source = Graphify + tree-sitter pass
  lines      no grammar: blocks are built from the diff hunks, each changed range +/- `context_lines` lines
"""
from __future__ import annotations

import fnmatch
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from adapter import parse_source
from adapter.parse import ParsedFile


@dataclass
class Config:
    target_branch: str = "main"
    base: str | None = None                  # explicit base commit (overrides merge-base)
    head: str = "HEAD"
    git_rename_threshold: str = "50%"        # git's own file-rename similarity
    similarity_threshold: float = 0.8        # block move/rename near-match threshold (1.0 = exact only)
    min_tokens_for_near_match: int = 6       # tiny bodies only ever match exactly
    context_lines: int = 3                   # unknown-grammar files: changed lines +/- this many
    generated_path_patterns: tuple[str, ...] = (
        "dist/", "build/", "*_pb2.py", "*_pb2_grpc.py", "*.gen.*", "*.generated.*", "*.pb.go",
        "*.min.js", "*.min.css", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock",
    )
    generated_header_lines: int = 10
    config_suffixes: tuple[str, ...] = (
        ".json", ".jsonc", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env", ".properties", ".lock",
    )
    config_names: tuple[str, ...] = (
        "Dockerfile", "Procfile", ".gitignore", ".gitattributes", ".editorconfig", ".npmrc", ".dockerignore",
    )
    markdown_suffixes: tuple[str, ...] = (".md", ".markdown", ".mdx")


@dataclass
class Seg:
    id: str
    file: str
    name_path: str
    kind: str
    start: int
    end: int
    hash: str
    digest: str | None
    tokens: tuple[str, ...]
    has_content: bool = True       # owns at least one non-blank line (or has no own lines at all: one-liner container)
    owns_lines: bool = True        # False when every line of it belongs to nested declarations (`class C { m() {} }`)


@dataclass
class Segmentation:
    file: str
    mode: str
    lines: list[str]
    segs: dict[str, Seg] = field(default_factory=dict)
    line_owner: list[str | None] = field(default_factory=list)      # per line; None = metadata / ignored
    imports: list[tuple[int, str]] = field(default_factory=list)
    exports: list[tuple[int, str]] = field(default_factory=list)
    reason: str = ""                # why generated / which grammar
    diagnostics: list[str] = field(default_factory=list)


_HEADER = re.compile(r"do\s+not\s+edit|@generated|auto-?generated|\bgenerated\b|code generated", re.I)
_COMMENT_START = ("#", "//", "/*", "*", "--", "<!--", '"""', "'''", ";")


def _h(tokens) -> str:
    return hashlib.sha256("\x1f".join(tokens).encode()).hexdigest()[:16]


def _split_lines(data: bytes) -> list[str]:
    text = data.decode("utf8", "replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def path_is_generated(path: str, patterns) -> str | None:
    parts = path.split("/")
    for pat in patterns:
        if pat.endswith("/"):
            if pat[:-1] in parts[:-1]:
                return f"path pattern {pat}"
        elif fnmatch.fnmatch(parts[-1], pat) or fnmatch.fnmatch(path, pat):
            return f"path pattern {pat}"
    return None


def header_is_generated(lines: list[str], n: int) -> str | None:
    for ln in lines[:n]:
        s = ln.strip()
        if s.startswith(_COMMENT_START) and _HEADER.search(s):
            return f"header comment: {s[:60]}"
    return None


def segment(path: str, data: bytes, cfg: Config, *, attr_generated: bool | None) -> Segmentation:
    lines = _split_lines(data)
    n = max(len(lines), 1)

    def whole(mode: str, reason: str = "") -> Segmentation:
        toks = tuple(" ".join(lines).split())
        seg = Seg(id=f"{path}::", file=path, name_path="", kind=mode, start=1, end=n,
                  hash=_h(toks), digest=None, tokens=toks, has_content=bool(toks))
        return Segmentation(path, mode, lines, {seg.id: seg}, [seg.id] * len(lines), reason=reason)

    if b"\0" in data[:8000]:
        seg = whole("binary")
        s = seg.segs[f"{path}::"]
        s.hash, s.tokens = hashlib.sha256(data).hexdigest()[:16], ()
        s.has_content = True
        return seg
    if attr_generated is not False:
        why = ("attribute linguist-generated" if attr_generated else None) \
            or path_is_generated(path, cfg.generated_path_patterns) \
            or header_is_generated(lines, cfg.generated_header_lines)
        if why:
            return whole("generated", why)
    p = PurePosixPath(path)
    if p.suffix.lower() in cfg.markdown_suffixes:
        return _markdown(path, lines)
    if p.suffix.lower() in cfg.config_suffixes or p.name in cfg.config_names:
        return whole("config")
    parsed = parse_source(path, data)
    if parsed is not None:
        return _from_parsed(path, lines, parsed)
    return Segmentation(path, "lines", lines, reason="no grammar for this file type")


def _from_parsed(path: str, lines: list[str], pf: ParsedFile) -> Segmentation:
    seg = Segmentation(path, "code", lines, line_owner=pf.line_owner[:], imports=pf.imports, exports=pf.exports,
                       diagnostics=list(pf.diagnostics))
    if pf.syntax_errors:
        seg.diagnostics.append(f"{path}: syntax errors; tree-sitter recovered, blocks may be approximate")
    nonblank_owned: set[str] = set()
    owned_any: set[str] = set()
    for i, o in enumerate(pf.line_owner):
        if o is not None:
            owned_any.add(o)
            if i < len(lines) and lines[i].strip():
                nonblank_owned.add(o)
    for b in pf.blocks:
        if b.end_line is None:
            continue
        seg.segs[b.id] = Seg(id=b.id, file=path, name_path=b.name_path, kind=b.kind, start=b.start_line,
                             end=b.end_line, hash=b.content_hash or "", digest=b.param_sig_digest,
                             tokens=pf.tokens.get(b.id, ()),
                             has_content=b.id in nonblank_owned or (b.id not in owned_any and b.kind != "file"),
                             owns_lines=b.id in owned_any or b.kind == "file")
    return seg


_FENCE = re.compile(r"^\s{0,3}(```|~~~)")
_ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")


def _markdown(path: str, lines: list[str]) -> Segmentation:
    """One block per ATX heading section (a section runs to the next heading of ANY level, like the innermost
    declaration rule); text before the first heading is the file-level block. Headings in fenced code are ignored.
    Name path = heading path joined by '/'; a repeated heading path gets '#2', '#3'.
    """
    sections: list[dict] = []
    stack: list[tuple[int, str]] = []
    fence = None
    cur = {"title": None, "path": "", "level": 0, "start": 1, "lines": []}
    for i, ln in enumerate(lines, 1):
        m = _FENCE.match(ln)
        if m:
            fence = None if fence == m.group(1) else (fence or m.group(1))
        h = None if fence else _ATX.match(ln)
        if h:
            sections.append(cur)
            level, title = len(h.group(1)), h.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            cur = {"title": title, "path": "/".join(t for _, t in stack), "level": level, "start": i, "lines": []}
        cur["lines"].append((i, ln))
    sections.append(cur)
    seg = Segmentation(path, "markdown", lines, line_owner=[None] * len(lines))
    seen: dict[str, int] = {}
    for s in sections:
        if not s["lines"]:
            continue
        body = [ln for _, ln in s["lines"][(1 if s["title"] is not None else 0):]]
        toks = tuple(" ".join(body).split())
        if s["title"] is None:
            if not any(ln.strip() for _, ln in s["lines"]):
                continue
            sid, name, kind = f"{path}::", "", "file"
        else:
            name = s["path"]
            seen[name] = seen.get(name, 0) + 1
            sid = f"{path}::{name}" + (f"#{seen[name]}" if seen[name] > 1 else "")
            kind = "section"
            toks = ("#" * s["level"],) + toks             # heading text elided: a retitled section keeps its hash
        start, end = s["lines"][0][0], s["lines"][-1][0]
        seg.segs[sid] = Seg(id=sid, file=path, name_path=name, kind=kind, start=start, end=end,
                            hash=_h(toks), digest=None, tokens=toks,
                            has_content=any(ln.strip() for _, ln in s["lines"]))
        for i, _ in s["lines"]:
            seg.line_owner[i - 1] = sid
    return seg
