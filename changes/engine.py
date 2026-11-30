"""Changed blocks between base and HEAD (docs/spec_indexing.md: "Parse old and new version of changed file"
through "What tree sitter can't parse").

    result = compute_changed_blocks("/path/to/repo", Config(target_branch="main"))
    for b in result.blocks: print(b.status, b.kind, b.file, b.old_range, b.new_range, b.old_hash, b.new_hash)

Algorithm
  1. base = merge-base(HEAD, target) (empty tree for a repo without commits); changed files from
     `git diff --raw -M`; hunks from `git diff -U0 -M`.
  2. Each file version is segmented (changes/segment.py). Deleted lines map onto the OLD segmentation, added
     lines onto the NEW one: every non-blank changed line touches the innermost named declaration containing it
     (or the file-level block, or nothing for imports/exports metadata and blank lines).
  3. Old and new declarations of one file are paired by name path (unique name -> paired; overloads -> paired by
     parameter digest). Paired + touched -> "modified" (or "moved_renamed" when the file itself was renamed).
     Unpaired + touched -> deleted / added candidates.
  4. Deleted and added candidates are matched across ALL files by content hash, then by token similarity
     (>= similarity_threshold): matches become one "moved_renamed" block; the rest are "deleted" / "added".
"""
from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass, field

from . import gitio
from .segment import Config, Seg, Segmentation, segment

WHOLE_FILE_KINDS = {"generated", "binary", "config", "lines"}
NO_MOVE_KINDS = {"file"} | WHOLE_FILE_KINDS


@dataclass
class ChangedBlock:
    id: str                          # identity key (new key; old key for deleted blocks)
    status: str                      # added | modified | deleted | moved_renamed
    kind: str                        # function | method | class | interface | type | enum | file | section | lines
                                     # | generated | config | binary
    file: str                        # new path (old path for deleted)
    old_file: str | None
    new_file: str | None
    old_id: str | None
    new_id: str | None
    name_path: str
    old_range: tuple[int, int] | None
    new_range: tuple[int, int] | None
    old_hash: str | None
    new_hash: str | None
    body_changed: bool | None        # hashes differ (None for added/deleted)
    param_sig_digest: str | None = None
    moved: bool = False              # file differs (moved_renamed only)
    renamed: bool = False            # name path differs (moved_renamed only)
    similarity: float | None = None  # 1.0 = same content hash (moved_renamed only)


@dataclass
class FileChange:
    path: str
    old_path: str | None
    status: str                      # A | D | M | R
    mode: str                        # code | markdown | generated | config | binary | lines
    reason: str = ""
    imports_old: list[str] = field(default_factory=list)
    imports_new: list[str] = field(default_factory=list)
    exports_old: list[str] = field(default_factory=list)
    exports_new: list[str] = field(default_factory=list)
    imports_changed: bool = False
    exports_changed: bool = False


@dataclass
class ChangeSet:
    base: str
    head: str
    base_desc: str
    blocks: list[ChangedBlock] = field(default_factory=list)
    files: list[FileChange] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)


def _touched(seg: Segmentation, line_ranges: list[range]) -> set[str]:
    out: set[str] = set()
    for rng in line_ranges:
        for ln in rng:
            if not 1 <= ln <= len(seg.line_owner):
                continue
            owner = seg.line_owner[ln - 1]
            if owner is None:
                continue
            if seg.mode in ("code", "markdown") and not seg.lines[ln - 1].strip():
                continue                       # blank lines are not changes
            out.add(owner)
    # a declaration whose every line belongs to nested declarations (one-liner `class C { m() {} }`) is touched
    # when anything inside it is
    hollow = [s for s in seg.segs.values() if not s.owns_lines and s.id not in out]
    changed = True
    while changed and hollow:
        changed = False
        for h in list(hollow):
            if any(o != h.id and h.start <= seg.segs[o].start and seg.segs[o].end <= h.end for o in out):
                out.add(h.id)
                hollow.remove(h)
                changed = True
    return out


def _pair(old: dict[str, Seg], new: dict[str, Seg]) -> list[tuple[Seg, Seg]]:
    """Old/new segments that are the same declaration: unique name path -> paired; otherwise by param digest."""
    og: dict[str, list[Seg]] = {}
    ng: dict[str, list[Seg]] = {}
    for s in old.values():
        og.setdefault(s.name_path, []).append(s)
    for s in new.values():
        ng.setdefault(s.name_path, []).append(s)
    pairs = []
    for path, olds in og.items():
        news = ng.get(path)
        if not news:
            continue
        if len(olds) == 1 and len(news) == 1:
            if olds[0].kind == news[0].kind:
                pairs.append((olds[0], news[0]))
            continue
        used = set()
        for o in olds:
            for n in news:
                if id(n) not in used and n.kind == o.kind and n.digest == o.digest:
                    used.add(id(n))
                    pairs.append((o, n))
                    break
    return pairs


def _lines_blocks(path_old, path_new, seg_old, seg_new, hunks, cfg) -> list[ChangedBlock]:
    """Unknown grammar: each hunk becomes [changed lines +/- context], overlapping windows merge."""
    c = cfg.context_lines
    n_old = len(seg_old.lines) if seg_old else 0
    n_new = len(seg_new.lines) if seg_new else 0

    def window(start, count, n):
        lo, hi = (start, start + count - 1) if count else (start + 1, start)   # insertion lies after `start`
        return max(lo - c, 1), min(hi + c, n)

    merged: list[list] = []
    for h in hunks:
        ow = window(h.old_start, h.old_count, n_old) if seg_old else None
        nw = window(h.new_start, h.new_count, n_new) if seg_new else None
        if merged and (
            (nw and merged[-1][1] and nw[0] <= merged[-1][1][1] + 1)
            or (ow and merged[-1][0] and ow[0] <= merged[-1][0][1] + 1)
        ):
            m = merged[-1]
            m[0] = (m[0][0], max(m[0][1], ow[1])) if ow and m[0] else m[0] or ow
            m[1] = (m[1][0], max(m[1][1], nw[1])) if nw and m[1] else m[1] or nw
        else:
            merged.append([ow, nw])
    out = []
    for ow, nw in merged:
        def digest(seg, w):
            if not seg or not w or w[1] < w[0]:
                return None
            toks = " ".join(seg.lines[w[0] - 1:w[1]]).split()
            return hashlib.sha256("\x1f".join(toks).encode()).hexdigest()[:16]
        oh, nh = digest(seg_old, ow), digest(seg_new, nw)
        status = "added" if not seg_old else "deleted" if not seg_new else "modified"
        old_id = f"{path_old}::lines:{ow[0]}-{ow[1]}" if seg_old and ow else None
        new_id = f"{path_new}::lines:{nw[0]}-{nw[1]}" if seg_new and nw else None
        out.append(ChangedBlock(
            id=new_id or old_id, status=status, kind="lines", file=path_new or path_old,
            old_file=path_old if seg_old else None, new_file=path_new if seg_new else None,
            old_id=old_id, new_id=new_id, name_path="",
            old_range=ow if seg_old and ow else None, new_range=nw if seg_new and nw else None,
            old_hash=oh, new_hash=nh, body_changed=None if status != "modified" else oh != nh))
    return out


def _ratio(a: tuple, b: tuple) -> float:
    if a == b:
        return 1.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if sm.real_quick_ratio() < 0.5 or sm.quick_ratio() < 0.5:
        return 0.0
    return sm.ratio()


def _match_moves(deleted: list[Seg], added: list[Seg], cfg: Config) -> list[tuple[Seg, Seg, float]]:
    pairs: list[tuple[Seg, Seg, float]] = []
    d_left = [d for d in deleted if d.kind not in NO_MOVE_KINDS]
    a_left = [a for a in added if a.kind not in NO_MOVE_KINDS]

    def tie(d: Seg, a: Seg):       # prefer same file, same name path, nearest position
        return (d.file != a.file, d.name_path != a.name_path, abs(d.start - a.start), d.id, a.id)

    # exact content hash
    cand = sorted(((d, a) for d in d_left for a in a_left
                   if d.kind == a.kind and d.hash and d.hash == a.hash), key=lambda p: tie(*p))
    used_d, used_a = set(), set()
    for d, a in cand:
        if id(d) not in used_d and id(a) not in used_a:
            used_d.add(id(d)), used_a.add(id(a))
            pairs.append((d, a, 1.0))
    if cfg.similarity_threshold >= 1.0:
        return pairs
    # near match
    scored = []
    for d in d_left:
        if id(d) in used_d or len(d.tokens) < cfg.min_tokens_for_near_match:
            continue
        for a in a_left:
            if id(a) in used_a or d.kind != a.kind or len(a.tokens) < cfg.min_tokens_for_near_match:
                continue
            r = _ratio(d.tokens, a.tokens)
            if r >= cfg.similarity_threshold:
                scored.append((-r, tie(d, a), d, a))
    for negr, _, d, a in sorted(scored, key=lambda t: (t[0], t[1])):
        if id(d) not in used_d and id(a) not in used_a:
            used_d.add(id(d)), used_a.add(id(a))
            pairs.append((d, a, round(-negr, 4)))
    return pairs


def _rng(s: Seg | None) -> tuple[int, int] | None:
    return (s.start, s.end) if s else None


def compute_changed_blocks(repo: str, cfg: Config | None = None) -> ChangeSet:
    cfg = cfg or Config()
    revs = gitio.resolve_revs(repo, cfg.target_branch, cfg.base, cfg.head)
    result = ChangeSet(base=revs.base, head=revs.head, base_desc=revs.base_desc)
    entries = gitio.changed_files(repo, revs, cfg.git_rename_threshold)

    new_attr = gitio.generated_attr(repo, revs.head, [e.new_path for e in entries if e.new_path])
    old_attr = gitio.generated_attr(repo, revs.base, [e.old_path for e in entries if e.old_path])

    out: list[ChangedBlock] = []
    deleted_c: list[Seg] = []
    added_c: list[Seg] = []
    file_of_seg: dict[int, str] = {}

    for e in entries:
        old_data = gitio.read_blob(repo, revs.base, e.old_path) if e.old_path else None
        new_data = gitio.read_blob(repo, revs.head, e.new_path) if e.new_path else None
        if e.old_path and old_data is None or e.new_path and new_data is None:
            result.diagnostics.append(f"{e.old_path or ''} -> {e.new_path or ''}: could not read blob (submodule?); skipped")
            continue
        hunks, _ = gitio.hunks(repo, revs, e, cfg.git_rename_threshold)
        s_old = segment(e.old_path, old_data, cfg, attr_generated=old_attr.get(e.old_path)) if old_data is not None else None
        s_new = segment(e.new_path, new_data, cfg, attr_generated=new_attr.get(e.new_path)) if new_data is not None else None
        for s in (s_old, s_new):
            if s:
                result.diagnostics.extend(s.diagnostics)
        path = e.new_path or e.old_path
        fc = FileChange(path=path, old_path=e.old_path, status=e.status, mode=(s_new or s_old).mode,
                        reason=(s_new or s_old).reason)
        fc.imports_old = [t for _, t in s_old.imports] if s_old else []
        fc.imports_new = [t for _, t in s_new.imports] if s_new else []
        fc.exports_old = [t for _, t in s_old.exports] if s_old else []
        fc.exports_new = [t for _, t in s_new.exports] if s_new else []
        fc.imports_changed = sorted(fc.imports_old) != sorted(fc.imports_new)
        fc.exports_changed = sorted(fc.exports_old) != sorted(fc.exports_new)
        result.files.append(fc)

        if (s_old and s_old.mode == "lines") or (s_new and s_new.mode == "lines"):
            out.extend(_lines_blocks(e.old_path, e.new_path, s_old if s_old and s_old.mode == "lines" else None,
                                     s_new if s_new and s_new.mode == "lines" else None, hunks, cfg))
            if (s_old and s_old.mode != "lines") or (s_new and s_new.mode != "lines"):
                result.diagnostics.append(f"{path}: grammar changed across versions; only the line-based side is reported")
            continue

        # old line ranges come from deleted/modified lines, new ones from added/modified lines
        t_old = _touched(s_old, [h.old_lines() for h in hunks]) if s_old else set()
        t_new = _touched(s_new, [h.new_lines() for h in hunks]) if s_new else set()
        file_renamed = e.status == "R" and e.old_path != e.new_path
        if s_old and e.status == "D":
            t_old = {k for k, s in s_old.segs.items() if s.has_content}
        if s_new and e.status == "A":
            t_new = {k for k, s in s_new.segs.items() if s.has_content}
        if file_renamed and s_old and s_new:                 # identity keys changed for every block in the file
            t_old |= {k for k, s in s_old.segs.items() if s.has_content}
            t_new |= {k for k, s in s_new.segs.items() if s.has_content}

        paired = _pair(s_old.segs if s_old else {}, s_new.segs if s_new else {})
        p_old = {id(o) for o, _ in paired}
        p_new = {id(n) for _, n in paired}
        for o, n in paired:
            if o.id in t_old or n.id in t_new:
                moved = o.file != n.file
                out.append(ChangedBlock(
                    id=n.id, status="moved_renamed" if moved else "modified", kind=n.kind, file=n.file,
                    old_file=o.file, new_file=n.file, old_id=o.id, new_id=n.id, name_path=n.name_path,
                    old_range=_rng(o), new_range=_rng(n), old_hash=o.hash, new_hash=n.hash,
                    body_changed=o.hash != n.hash, param_sig_digest=n.digest, moved=moved,
                    renamed=False, similarity=(1.0 if o.hash == n.hash else None) if moved else None))
        if s_old:
            deleted_c += [s for s in s_old.segs.values() if id(s) not in p_old and s.id in t_old]
        if s_new:
            added_c += [s for s in s_new.segs.values() if id(s) not in p_new and s.id in t_new]

    # cross-file move / rename detection among the leftovers
    moves = _match_moves(deleted_c, added_c, cfg)
    moved_d = {id(d) for d, _, _ in moves}
    moved_a = {id(a) for _, a, _ in moves}
    for d, a, sim in moves:
        out.append(ChangedBlock(
            id=a.id, status="moved_renamed", kind=a.kind, file=a.file, old_file=d.file, new_file=a.file,
            old_id=d.id, new_id=a.id, name_path=a.name_path, old_range=_rng(d), new_range=_rng(a),
            old_hash=d.hash, new_hash=a.hash, body_changed=d.hash != a.hash, param_sig_digest=a.digest,
            moved=d.file != a.file, renamed=d.name_path != a.name_path, similarity=sim))
    for d in deleted_c:
        if id(d) not in moved_d:
            out.append(ChangedBlock(
                id=d.id, status="deleted", kind=d.kind, file=d.file, old_file=d.file, new_file=None,
                old_id=d.id, new_id=None, name_path=d.name_path, old_range=_rng(d), new_range=None,
                old_hash=d.hash, new_hash=None, body_changed=None, param_sig_digest=d.digest))
    for a in added_c:
        if id(a) not in moved_a:
            out.append(ChangedBlock(
                id=a.id, status="added", kind=a.kind, file=a.file, old_file=None, new_file=a.file,
                old_id=None, new_id=a.id, name_path=a.name_path, old_range=None, new_range=_rng(a),
                old_hash=None, new_hash=a.hash, body_changed=None, param_sig_digest=a.digest))

    out.sort(key=lambda b: (b.file, (b.new_range or b.old_range or (0, 0))[0], b.id))
    result.blocks = out
    return result
