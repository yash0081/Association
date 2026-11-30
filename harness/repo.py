"""What the agent tools read: ``RepoContext`` wraps the Phase 1-10 results (blocks, edges, facts, folders, docs, entry points).
The initial-context summaries built from it live in ``harness/initial_context.py``."""
from __future__ import annotations

import posixpath
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from edges import EdgeSet
from facts import Facts
from facts.triggers import KINDS
from symbols.resolve import SKIP_DIRS
from symbols.table import SymbolIndex

from .words import split_words

ROUTE_KINDS = ("http_route", "unknown")      # a decorator trigger the agent has not typed yet is grouped by its path string too
DOC_EXTS = (".md", ".mdx", ".rst", ".txt")
_ROUTE = re.compile(r"""["'`](/[^"'`\s]*)["'`]""")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def top_terms(counter: Counter, n: int = 5) -> list[str]:
    return [w for w, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


# ---- docs -------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Section:
    level: int
    title: str
    start: int               # 1-based first line (the heading)
    end: int                 # last line: before the next heading of the same or a higher level (subsections are inside)


_UNDERLINE = re.compile(r"^([=\-~^\"*+#`:.'_])\1{2,}\s*$")


def doc_sections(text: str, path: str = "") -> list[Section]:
    """Headings of a doc: ATX (``#``) and setext (underlined) for markdown, adornment style (under- or over-and-underlined, level by
    order of first use) for ``.rst``; code fences and a leading YAML front matter are skipped. A file with no heading is one section."""
    lines = text.splitlines()
    rst = path.lower().endswith(".rst")
    first = 0
    if lines and lines[0].strip() == "---":                         # front matter
        end = next((i for i in range(1, min(len(lines), 80)) if lines[i].strip() in ("---", "...")), None)
        first = 0 if end is None else end + 1
    heads, fence, order = [], False, {}
    skip = -1

    def level_of(key) -> int:
        if rst:
            return order.setdefault(key, len(order) + 1)
        return 1 if key == "=" else 2
    for i in range(first, len(lines)):
        ln = lines[i]
        if i <= skip:
            continue
        if not rst and ln.lstrip().startswith(("```", "~~~")):
            fence = not fence
            continue
        if fence:
            continue
        if not rst and (m := _HEADING.match(ln)):
            heads.append((len(m.group(1)), m.group(2), i + 1))
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        title = ln.strip()
        if rst and _UNDERLINE.match(ln) and i + 2 < len(lines) and lines[i + 1].strip() and lines[i + 2].strip() == ln.strip():
            heads.append((level_of((ln.strip()[0], "over")), lines[i + 1].strip(), i + 2))          # over- and underlined title
            skip = i + 2
            continue
        if title and not _UNDERLINE.match(ln) and (um := _UNDERLINE.match(nxt)) and not title.startswith(("-", "*", "+", ">", "|")):
            ch = um.group(1)
            if (rst and len(nxt.strip()) >= len(title)) or (not rst and ch in "=-"):
                heads.append((level_of(ch), title, i + 1))
                skip = i + 1
    if not heads:
        return [Section(1, "(whole file)", 1, max(1, len(lines)))]
    out = []
    for lvl, title, start in heads:                      # a section runs to the next heading at its level or above: it owns its subsections
        nxt_start = next((h[2] for h in heads if h[2] > start and h[0] <= lvl), len(lines) + 1)
        out.append(Section(lvl, title, start, nxt_start - 1))
    return out


def route_prefix(text: str) -> str | None:
    """"/orders" for ``@app.get("/orders/{id}")``: the first literal segment of the first path-looking string."""
    m = _ROUTE.search(text or "")
    if not m:
        return None
    seg = [s for s in m.group(1).split("/") if s]
    return "/" + seg[0] if seg and not seg[0].startswith(("{", ":", "<", "*")) else "/"


@dataclass(frozen=True)
class EntryPoint:
    block_id: str
    kind: str
    level: str                # certain | likely | confirmed (agent)
    source: str
    text: str                 # the evidence line or label
    group: str                # route prefix (http) or folder


@dataclass
class FolderStat:
    files: int = 0
    blocks: int = 0
    terms: Counter = field(default_factory=Counter)


class RepoContext:
    """The indexed repository as the tools see it. ``confirmed``: agent-confirmed triggers from the cards stage (optional)."""

    def __init__(self, index: SymbolIndex, graph: EdgeSet, facts: Facts, repo_path: str | None = None, reach=None,
                 confirmed: dict | None = None):
        self.index, self.graph, self.facts, self.repo_path = index, graph, facts, repo_path
        self.reach, self.confirmed = reach, confirmed or {}
        self._blocks: dict[str, dict] | None = None
        self._folders: dict[str, FolderStat] | None = None
        self._entries: list[EntryPoint] | None = None
        self._paths: list[str] | None = None

    @classmethod
    def from_capture(cls, cap: dict, repo_path: str | None = None) -> "RepoContext":
        """From the dict ``pipeline.run_index(..., capture=cap)`` fills."""
        return cls(cap["index"], cap["graph"], cap["facts"], repo_path, cap.get("reach"), cap.get("confirmed"))

    @property
    def snapshot(self):
        return self.index.snapshot

    # -- blocks -------------------------------------------------------------------------------------------------------------
    @property
    def blocks(self) -> dict[str, dict]:
        if self._blocks is None:
            self._blocks = {b["id"]: b for rec in self.index.records.values() for b in rec.blocks}
        return self._blocks

    def similar_blocks(self, block_id: str, n: int = 5) -> list[str]:
        import difflib
        file, _, name = block_id.partition("::")
        pool = [b for b in self.blocks if b.startswith(file + "::")] if file in self.index.records else list(self.blocks)
        near = difflib.get_close_matches(block_id, pool, n=n, cutoff=0.5)
        if not near and name:                                        # right name, wrong file
            near = [f"{f}::{np}" for f, np, _ in self.index.definitions_of(name.split(".")[-1])][:n]
        return near

    # -- folders ------------------------------------------------------------------------------------------------------------
    def _all_paths(self) -> list[str]:
        if self._paths is None:
            self._paths = [p for p in self.snapshot.paths if not any(s in p.split("/") for s in SKIP_DIRS)]
        return self._paths

    @property
    def folders(self) -> dict[str, FolderStat]:
        """Every folder ("" = repo root) -> file count (all files), block count, identifier-word counts (indexed files)."""
        if self._folders is None:
            f: dict[str, FolderStat] = defaultdict(FolderStat)
            for p in self._all_paths():
                for d in self.ancestors(p):
                    f[d].files += 1
            for path, rec in self.index.records.items():
                words = Counter(w for b in rec.blocks if b["name_path"] for part in b["name_path"].split(".") for w in split_words(part))
                for d in self.ancestors(path):
                    f[d].blocks += len(rec.blocks)
                    f[d].terms.update(words)
            self._folders = dict(f)
        return self._folders

    @staticmethod
    def ancestors(path: str) -> list[str]:
        parts = path.split("/")[:-1]
        return [""] + ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]

    def children(self, folder: str) -> tuple[list[str], list[str]]:
        """(child folders, child files) of ``folder`` ("" = root), sorted."""
        prefix = folder.strip("/") + "/" if folder.strip("/") else ""
        dirs, files = set(), []
        for p in self._all_paths():
            if p.startswith(prefix):
                rest = p[len(prefix):]
                if "/" in rest:
                    dirs.add(prefix + rest.split("/", 1)[0])
                else:
                    files.append(p)
        return sorted(dirs), sorted(files)

    # -- docs ---------------------------------------------------------------------------------------------------------------
    def doc_files(self) -> list[str]:
        return [p for p in self._all_paths() if p.lower().endswith(DOC_EXTS)]

    def read_text(self, path: str) -> str | None:
        data = self.snapshot.read(path)
        return None if data is None else data.decode("utf8", "replace")

    # -- entry points -------------------------------------------------------------------------------------------------------
    @property
    def entries(self) -> list[EntryPoint]:
        """Certain and likely triggers, plus agent-confirmed ones. Root candidates are not entry points until confirmed."""
        if self._entries is None:
            out: dict[tuple[str, str], EntryPoint] = {}
            for bid, c in self.confirmed.items():
                file = bid.split("::", 1)[0]
                ev = (c.evidence or {}).get("text", "") if isinstance(c.evidence, dict) else ""
                group = (route_prefix(ev) if c.kind in ROUTE_KINDS else None) or (posixpath.dirname(file) or ".")
                out[(bid, c.kind)] = EntryPoint(bid, c.kind, "confirmed", "agent", c.label or ev.strip(), group)
            for t in self.facts.triggers.all:
                if t.level == "root_candidate" or (t.kind == "unknown" and t.block_id in self.confirmed):   # the agent's typing replaces "unknown"
                    continue
                file = t.block_id.split("::", 1)[0]
                group = (route_prefix(t.evidence.text) if t.kind in ROUTE_KINDS else None) or (posixpath.dirname(file) or ".")
                out.setdefault((t.block_id, t.kind), EntryPoint(t.block_id, t.kind, t.level, t.source, t.evidence.text.strip(), group))
            self._entries = sorted(out.values(), key=lambda e: (KINDS.index(e.kind) if e.kind in KINDS else 99, e.group, e.block_id))
        return self._entries
