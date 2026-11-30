"""Levels 0 and 1: which multi-cell blocks to leave whole, and the coarse-to-fine labeling of the sections of the others. Pure code.

Level 0 (``skip_reason``, stored data only): a block stays whole in its home cell (references elsewhere) when it is shorter than
``min_lines`` (config), or has neither a row-exclusive callee nor a line using another column's fingerprint.

Level 1 (``label_block``): the block is cut into chunks, breadth first, and every chunk is labeled with the rows that execute it.

  chunks   the arms of the branches (if / elif / else, match, switch; also the shallowest ones inside loops and try blocks) plus the code
           between them; without any branch, up to ``max_subchunks`` roughly equal pieces cut at blank or comment lines
  rows     1. the union of the row sets of the row-exclusive callees called inside the chunk (a callee is exclusive when its row set is a
              strict subset of the block's rows)
           2. an arm whose condition is decided by the constant / typed arguments the row's callers pass: the rows for which it is true
           3. an arm still undecided is UNKNOWN (``rows`` None); a chunk outside any branch is shared by every row that reaches it
  split    a decided chunk with branches inside is cut again at them; a chunk outside any branch that holds exclusive callees and is at least
           ``2 x min_chunk_lines`` long is cut into line chunks; an UNKNOWN arm is never cut. Depth <= ``max_depth``, at most ``max_chunks``
           chunks are examined per block; whatever is left in the queue then keeps the rows of its enclosing section (method ``default``)

``finalize`` then gives UNKNOWN sections the rows of their enclosing section (method ``default``), splits sections by column (a line that
directly uses another column's fingerprint belongs to that column; a line that only calls a function of another column stays), merges
neighbors with the same label and turns rows x column into cell ids.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

from .cond import UNDEF, const_of, evaluate
from .config import SectionsConfig
from .model import CALL_KINDS, BlockCtx, Caller, Ref, Sec, SectionsInput
from .syntax import Arm, Branch, CallArgs, Param, Syntax, Tree, body_nodes, calls_at, find_branches, find_function, params_of

_COMMENT = re.compile(r"^\s*(#|//|/\*|\*)")


# ---- per-block facts ---------------------------------------------------------------------------------------------------------------
@dataclass
class BlockFacts:
    ctx: BlockCtx
    tree: Tree | None
    fn: object | None
    refs: dict[int, list[Ref]]
    exclusive: dict[int, tuple[frozenset[str], tuple[str, ...]]]            # line -> (union of exclusive callee rows, their names)
    foreign: dict[int, tuple[str, tuple[str, ...]]]                         # line -> (the other column, the fingerprint things it uses)
    all_rows: frozenset[str]
    names: dict[str, str] = field(default_factory=dict)


def _thing_columns(inp: SectionsInput) -> dict[str, str]:
    out: dict[str, str] = {}
    for col, things in sorted(inp.fingerprints.items()):
        for t in things:
            out.setdefault(t, col)
    return out


def _callee_name(inp: SectionsInput, ref: Ref) -> str:
    m = inp.meta.get(ref.target) if ref.target else None
    return (m.name_path if m else None) or ref.name or ref.target or ref.external or "?"


def block_facts(ctx: BlockCtx, inp: SectionsInput, syn: Syntax) -> BlockFacts:
    tree = syn.tree(ctx.file)
    fn = find_function(tree, ctx.start, ctx.end) if tree is not None else None
    rows = frozenset(ctx.rows)
    thing_col = _thing_columns(inp)
    refs: dict[int, list[Ref]] = {}
    exclusive: dict[int, tuple[frozenset[str], list[str]]] = {}
    foreign: dict[int, tuple[str, list[str]]] = {}
    other_cols = frozenset(ctx.columns) - {ctx.column} if len(ctx.columns) > 1 else frozenset()
    for r in ctx.refs:
        if not (ctx.start <= r.line <= ctx.end):
            continue
        refs.setdefault(r.line, []).append(r)
        if r.kind in CALL_KINDS and r.target and r.target != ctx.id:
            rs = inp.rows_of(r.target)
            if rs and rs < rows:                                          # a strict subset of the block's rows
                have = exclusive.get(r.line, (frozenset(), []))
                exclusive[r.line] = (have[0] | rs, have[1] + [_callee_name(inp, r)])
        count: dict[str, list[str]] = {}
        for t in r.things:
            c = thing_col.get(t)
            if c is not None and c != ctx.column:
                count.setdefault(c, []).append(t)
        if other_cols and r.kind in CALL_KINDS and r.target and r.target != ctx.id:
            tc = inp.block_columns.get(r.target)
            if tc in other_cols:
                count.setdefault(tc, []).append(_callee_name(inp, r))
        if count:
            col = sorted(count, key=lambda c: (-len(count[c]), c))[0]
            have = foreign.get(r.line)
            if have is None or have[0] == col:
                foreign[r.line] = (col, (have[1] if have else []) + count[col])
    return BlockFacts(ctx, tree, fn, refs, {k: (v[0], tuple(dict.fromkeys(v[1]))) for k, v in exclusive.items()},
                      {k: (v[0], tuple(dict.fromkeys(v[1]))) for k, v in foreign.items()}, rows)


# ---- level 0 -----------------------------------------------------------------------------------------------------------------------
def skip_reason(f: BlockFacts, cfg: SectionsConfig) -> str | None:
    """Why the block is kept whole (None: go on to level 1)."""
    if f.ctx.lines < cfg.min_lines:
        return f"short block ({f.ctx.lines} < {cfg.min_lines} lines)"
    if not f.exclusive and not f.foreign:
        return "no row-exclusive callee and no line using another column's fingerprint"
    return None


# ---- call sites: the values each row's callers pass -----------------------------------------------------------------------------------
def _bind(params: list[Param], call: CallArgs, is_method: bool, lang: str | None, classes: dict) -> dict:
    ps = list(params)
    if is_method and ps and ps[0].name in ("self", "cls"):
        ps = ps[1:]
    env: dict = {}
    passed: set[str] = set()
    positional = [p for p in ps if not p.rest and not p.keyword_only]
    if not call.spread:
        for i, text in enumerate(call.positional):
            if i >= len(positional):
                break
            p = positional[i]
            if p.name:
                passed.add(p.name)
                v = const_of(text, lang, classes)
                if v is not UNDEF:
                    env[p.name] = v
    names = {p.name for p in ps if p.name and not p.rest}
    for k, text in call.keywords.items():
        if k in names:
            passed.add(k)
            v = const_of(text, lang, classes)
            if v is not UNDEF:
                env[k] = v
    if not call.spread:
        for p in ps:
            if p.name and p.name not in passed and p.default is not None and not p.rest:
                v = const_of(p.default, lang, classes)
                if v is not UNDEF:
                    env[p.name] = v
    return env


MAX_SITES_PER_ROW = 50


def call_sites(f: BlockFacts, inp: SectionsInput, syn: Syntax) -> dict[str, list[dict | None]]:
    """Row -> one environment per call site of the block inside that row (None: a site whose arguments cannot be read). A row without a site
    is missing: its callers are unknown (a trigger, or only unknown / indirect calls)."""
    ctx = f.ctx
    name = ctx.name_path.rsplit(".", 1)[-1]
    params = params_of(f.tree, f.fn) if f.tree is not None and f.fn is not None else None
    envs: dict[Caller, list[dict | None]] = {}
    for cl in sorted(set(ctx.callers), key=lambda c: (c.block, c.file, c.line)):
        tree = syn.tree(cl.file)
        calls = calls_at(tree, cl.line, {name}) if tree is not None else []
        if not calls or params is None:
            envs[cl] = [None]
        else:
            envs[cl] = [_bind(params, c, ctx.kind == "method", tree.language, inp.classes) for c in calls]
    out: dict[str, list[dict | None]] = {}
    for r in ctx.rows:
        have = inp.row_blocks.get(r, ())
        for cl, es in envs.items():
            if cl.block in have and cl.block != ctx.id and len(out.setdefault(r, [])) < MAX_SITES_PER_ROW:
                out[r].extend(es)
    return {r: v for r, v in out.items() if v}


def decide_branch(f: BlockFacts, br: Branch, rows: frozenset[str], sites: dict[str, list[dict | None]]) -> list[tuple[frozenset[str] | None, str]]:
    """For every arm: (the rows that run it, how it was decided) or (None, why not). ``rows`` are the rows that reach the branch."""
    lang = f.tree.language if f.tree is not None else None
    yes: list[set[str]] = [set() for _ in br.arms]
    maybe: list[set[str]] = [set() for _ in br.arms]
    for r in sorted(rows):
        for env in sites.get(r) or [None]:
            certain = True                                           # every earlier arm's condition is known to be false
            taken = False
            for i, arm in enumerate(br.arms):
                if taken:
                    continue
                v = None if env is None or arm.cond is None else evaluate(arm.cond, env, lang)
                if v is True and certain:
                    yes[i].add(r)
                    taken = True
                elif v is False:
                    continue
                else:
                    maybe[i].add(r)
                    certain = False
    out: list[tuple[frozenset[str] | None, str]] = []
    for i, arm in enumerate(br.arms):
        undecided = maybe[i] - yes[i]
        if undecided:
            out.append((None, f"{arm.label}: not decided for {', '.join(sorted(undecided)[:3])}" + (" ..." if len(undecided) > 3 else "")))
        elif not yes[i]:
            out.append((None, f"{arm.label}: no row's call sites reach it"))
        else:
            out.append((frozenset(yes[i]), f"{arm.label}: true for the arguments the callers of {', '.join(sorted(yes[i])[:3])} pass"))
    return out


# ---- chunks ------------------------------------------------------------------------------------------------------------------------
@dataclass
class Item:
    lo: int
    hi: int
    kind: str                                  # root | arm | gap | line
    scope: frozenset[str]                      # the rows that reach the enclosing section
    depth: int
    nodes: list = field(default_factory=list)  # statement nodes to look for branches in (root and arms)
    arm: Arm | None = None
    decided: tuple[frozenset[str] | None, str] | None = None


def line_cuts(lines: list[str] | None, lo: int, hi: int, n: int) -> list[tuple[int, int]]:
    """lo..hi as ``n`` roughly equal ranges, each cut moved to the nearest blank / comment boundary within a third of a piece."""
    size = hi - lo + 1
    n = max(1, min(n, size))
    starts = [lo]
    for k in range(1, n):
        target = lo + round(k * size / n)
        window = max(1, size // (3 * n))
        best = target
        if lines:
            for d in range(window + 1):
                hit = next((c for c in (target - d, target + d)
                            if starts[-1] < c <= hi and 1 <= c <= len(lines) and (not lines[c - 2].strip() or _COMMENT.match(lines[c - 1]))), None)
                if hit is not None:
                    best = hit
                    break
        if starts[-1] < best <= hi:
            starts.append(best)
    return [(s, (starts[i + 1] - 1 if i + 1 < len(starts) else hi)) for i, s in enumerate(starts)]


def _branch_children(f: BlockFacts, it: Item, scope: frozenset[str], sites_of) -> list[Item]:
    if f.tree is None or not it.nodes:
        return []
    branches = find_branches(f.tree, it.nodes, it.lo, it.hi, True)
    kids: list[Item] = []
    pos = it.lo
    for br in branches:
        if br.start < pos:
            continue
        if br.start > pos:
            kids.append(Item(pos, br.start - 1, "gap", scope, it.depth + 1))
        for arm, dec in zip(br.arms, decide_branch(f, br, scope, sites_of())):
            kids.append(Item(arm.start, arm.end, "arm", scope, it.depth + 1, list(arm.body), arm, dec))
        pos = br.end + 1
    if not kids:
        return []
    if pos <= it.hi:
        kids.append(Item(pos, it.hi, "gap", scope, it.depth + 1))
    return kids


def _line_children(f: BlockFacts, it: Item, cfg: SectionsConfig) -> list[Item]:
    n = min(cfg.max_subchunks, (it.hi - it.lo + 1) // max(1, cfg.min_chunk_lines))
    if n < 2:
        return []
    text = f.tree.lines if f.tree is not None else None
    return [Item(a, b, "line", it.scope, it.depth + 1) for a, b in line_cuts(text, it.lo, it.hi, n)]


def _exclusive_in(f: BlockFacts, lo: int, hi: int) -> tuple[frozenset[str], tuple[str, ...]]:
    rows: frozenset[str] = frozenset()
    names: list[str] = []
    for ln, (rs, ns) in f.exclusive.items():
        if lo <= ln <= hi:
            rows |= rs
            names += ns
    return rows, tuple(dict.fromkeys(names))


def _label(f: BlockFacts, it: Item) -> Sec:
    rows, names = _exclusive_in(f, it.lo, it.hi)
    cond = it.arm.label if it.arm is not None else None
    if rows:
        rows = (rows & it.scope) or rows
        return Sec(it.lo, it.hi, rows, "level1", f"calls {', '.join(names[:3])}, exclusive to {', '.join(sorted(rows)[:4])}", cond, scope=it.scope)
    if it.arm is not None:
        dec_rows, why = it.decided or (None, "not evaluated")
        if dec_rows is None:
            return Sec(it.lo, it.hi, None, "unknown", why, cond, scope=it.scope)
        return Sec(it.lo, it.hi, dec_rows, "level1", why, cond, scope=it.scope)
    shared = "outside any branch: shared by every row" if it.scope == f.all_rows else "outside any branch of its arm: shared by the arm's rows"
    return Sec(it.lo, it.hi, it.scope, "level1", shared, None, scope=it.scope)


def label_block(f: BlockFacts, inp: SectionsInput, syn: Syntax, cfg: SectionsConfig) -> tuple[list[Sec], int]:
    """(sections tiling the block, chunks examined). Sections with ``rows`` None are UNKNOWN."""
    ctx = f.ctx
    cache: dict = {}

    def sites():
        if "s" not in cache:
            cache["s"] = call_sites(f, inp, syn)
        return cache["s"]

    root = Item(ctx.start, ctx.end, "root", f.all_rows, 0, body_nodes(f.tree, f.fn) if f.tree is not None and f.fn is not None else [])
    queue, out, examined = deque([root]), [], 0
    while queue:
        it = queue.popleft()
        if examined >= cfg.max_chunks:
            out.append(Sec(it.lo, it.hi, it.scope, "default", f"chunk limit ({cfg.max_chunks}) reached: shares the rows of its enclosing section",
                           it.arm.label if it.arm is not None else None, scope=it.scope))
            continue
        examined += 1
        if it.kind == "root":
            kids = _branch_children(f, it, it.scope, sites) or _line_children(f, it, cfg)
            if kids:
                queue.extend(kids)
            else:
                out.append(_label(f, it))
            continue
        sec = _label(f, it)
        if sec.rows is not None and it.depth < cfg.max_depth:
            kids = _branch_children(f, it, sec.rows, sites) if it.nodes else []
            if not kids and it.kind != "arm" and _exclusive_in(f, it.lo, it.hi)[0] and it.hi - it.lo + 1 >= 2 * cfg.min_chunk_lines:
                kids = _line_children(f, it, cfg)
            if kids:
                queue.extend(kids)
                continue
        out.append(sec)
    out.sort(key=lambda s: s.start)
    return out, examined


# ---- finalizing ----------------------------------------------------------------------------------------------------------------
def _own_run_blank(lines: list[str] | None, ln: int) -> bool:
    return bool(lines) and 1 <= ln <= len(lines) and (not lines[ln - 1].strip() or bool(_COMMENT.match(lines[ln - 1])))


def column_split(f: BlockFacts, sec: Sec) -> list[Sec]:
    """The section cut where a line directly uses another column's fingerprint (blank / comment lines between such lines go with them)."""
    lab: dict[int, str | None] = {ln: (f.foreign[ln][0] if ln in f.foreign else None) for ln in range(sec.start, sec.end + 1)}
    if not any(lab.values()):
        return [sec]
    lines = f.tree.lines if f.tree is not None else None
    for ln in range(sec.start, sec.end + 1):
        if lab[ln] is None and _own_run_blank(lines, ln):
            before = next((lab[k] for k in range(ln - 1, sec.start - 1, -1) if not _own_run_blank(lines, k)), None)
            after = next((lab[k] for k in range(ln + 1, sec.end + 1) if not _own_run_blank(lines, k)), None)
            if before is not None and before == after:
                lab[ln] = before
    out: list[Sec] = []
    start = sec.start
    for ln in range(sec.start, sec.end + 2):
        if ln == sec.end + 1 or (ln > start and lab[ln] != lab[start]):
            col = lab[start]
            ev = sec.evidence
            if col is not None:
                things = list(dict.fromkeys(t for k in range(start, ln) for t in f.foreign.get(k, ("", ()))[1]))
                ev = f"line {next(k for k in range(start, ln) if k in f.foreign)} uses {', '.join(things[:2])} (fingerprint of column {col})"
            out.append(Sec(start, ln - 1, sec.rows, sec.method, ev, sec.cond, col, sec.scope))
            start = ln
    return out


def merge(secs: list[Sec]) -> list[Sec]:
    out: list[Sec] = []
    for s in secs:
        p = out[-1] if out else None
        if p is not None and s.rows is not None and p.rows == s.rows and p.column == s.column and p.method == s.method and p.end + 1 == s.start:
            p.end = s.end
            if s.cond and not p.cond:
                p.cond = s.cond
        else:
            out.append(Sec(s.start, s.end, s.rows, s.method, s.evidence, s.cond, s.column, s.scope, s.calls))
    return out


def finalize(f: BlockFacts, secs: list[Sec], inp: SectionsInput) -> list[Sec]:
    """UNKNOWN -> the rows of the enclosing section (default), then the column split and merge."""
    done: list[Sec] = []
    for s in secs:
        if s.rows is None:
            s = Sec(s.start, s.end, s.scope or f.all_rows, "default", f"undecided ({s.evidence}): shares the rows of its enclosing section", s.cond,
                    s.column, s.scope)
        done.extend(column_split(f, s))
    return merge(done)


def cells_of(f: BlockFacts, sec: Sec, doc_cells: frozenset[str]) -> list[str]:
    """rows x column as cell ids, in the block's row order. A foreign column that has no cell for a row leaves that row on the block's own column."""
    out: list[str] = []
    rows = [r for r in f.ctx.rows if r in (sec.rows or ())]
    for r in rows:
        cid = f"{r}/{sec.column}" if sec.column else None
        out.append(cid if cid and cid in doc_cells else f"{r}/{f.ctx.column}")
    return list(dict.fromkeys(out))
