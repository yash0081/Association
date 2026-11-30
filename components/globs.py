"""Glob syntax for component rules, and the segment trie that matches paths against many globs at once.

Syntax (repo-relative POSIX paths, always anchored at the repo root: write ``**/auth`` to float):

  ``*``      any characters within one path segment (for ``sym`` patterns: any characters at all, dots included)
  ``?``      one character
  ``[abc]``  a character class (``[!abc]`` negates)
  ``**``     a whole segment: any number of folders, including none
  ``{a,b}``  alternatives, expanded before matching (``*.{ts,tsx}``)

Anything else is literal and case-sensitive. A malformed pattern raises ``GlobError``; it is never half-read.

``wild`` counts how much of a pattern is wildcard (path globs: segments that are ``**`` or contain a wildcard; names: wildcard
tokens). Between rules of the same kind and depth, fewer wildcards is more specific: ``src/auth`` beats ``src/*``.
"""
from __future__ import annotations

import re

WILD = "*?["


class GlobError(ValueError):
    pass


def expand_braces(pattern: str) -> list[str]:
    """``a/{b,c}/d`` -> ``['a/b/d', 'a/c/d']`` (nested groups allowed, an alternative may be empty)."""
    i = pattern.find("{")
    if i < 0:
        if "}" in pattern:
            raise GlobError(f"unbalanced '}}' in {pattern!r}")
        return [pattern]
    depth, parts, start = 0, [], i + 1
    for j in range(i, len(pattern)):
        c = pattern[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                parts.append(pattern[start:j])
                head, tail = pattern[:i], pattern[j + 1:]
                return [r for alt in parts for r in expand_braces(head + alt + tail)]
        elif c == "," and depth == 1:
            parts.append(pattern[start:j])
            start = j + 1
    raise GlobError(f"unbalanced '{{' in {pattern!r}")


def translate(pattern: str) -> str:
    """One glob (no braces) as a regular expression for ``re.fullmatch``; ``*`` matches any characters."""
    out, i, n = [], 0, len(pattern)
    while i < n:
        c = pattern[i]
        i += 1
        if c == "*":
            while i < n and pattern[i] == "*":
                i += 1
            out.append(".*")
        elif c == "?":
            out.append(".")
        elif c == "[":
            j = i + 1 if i < n and pattern[i] == "!" else i
            if j < n and pattern[j] == "]":                          # a leading ']' is a member
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                raise GlobError(f"unclosed '[' in {pattern!r}")
            body = pattern[i:j]
            neg = body.startswith("!")
            body = body[1:] if neg else body
            if not body:
                raise GlobError(f"empty character class in {pattern!r}")
            out.append("[" + ("^" if neg else "") + body.replace("\\", "\\\\").replace("^", "\\^") + "]")
            i = j + 1
        else:
            out.append(re.escape(c))
    return "".join(out)


def wild_name(alt: str) -> int:
    """Wildcard tokens in a name glob without braces: a run of ``*``, a ``?`` or a ``[...]`` is one each."""
    n, i = 0, 0
    while i < len(alt):
        c = alt[i]
        if c == "*":
            while i + 1 < len(alt) and alt[i + 1] == "*":
                i += 1
            n += 1
        elif c in "?[":
            n += 1
            if c == "[":
                j = alt.find("]", i + 2 if alt[i + 1:i + 2] == "!" else i + 1)
                i = j if j > 0 else i
        i += 1
    return n


def wild_segments(segs: list[str]) -> int:
    return sum(1 for s in segs if s == "**" or any(c in s for c in WILD))


def compile_name(pattern: str) -> list[re.Pattern]:
    """A ``sym`` pattern: one regex per brace alternative."""
    if not pattern:
        raise GlobError("empty pattern")
    return [re.compile(translate(p), re.DOTALL) for p in expand_braces(pattern)]


def segments(path: str, *, is_dir: bool) -> list[str]:
    """Normalise a path glob into segments. A dir glob already covers everything below it, so a trailing ``**`` is dropped;
    ``''`` / ``.`` is the repo root (no segments)."""
    p = path.strip().replace("\\", "/")
    if not p:
        if is_dir:
            return []
        raise GlobError("empty pattern")
    segs: list[str] = []
    for s in p.split("/"):
        if s in ("", "."):
            continue
        if s == "..":
            raise GlobError(f"'..' is not allowed in {path!r}")
        if len(s) >= 2 and not s.replace("*", ""):          # ``**`` (or ``***``) as a whole segment
            if not segs or segs[-1] != "**":
                segs.append("**")
        else:
            segs.append(s)
    if not is_dir and p.endswith("/"):
        raise GlobError(f"a file glob cannot end with '/': {path!r}")
    if is_dir:
        while segs and segs[-1] == "**":
            segs.pop()
    elif not segs:
        raise GlobError("empty pattern")
    return segs


class Node:
    __slots__ = ("lit", "rx", "star", "is_star", "dir_rules", "file_rules")

    def __init__(self, is_star: bool = False):
        self.lit: dict[str, Node] = {}
        self.rx: list[tuple[re.Pattern, Node]] = []
        self.star: Node | None = None            # the ``**`` child: matches any number of segments, including none
        self.is_star = is_star
        self.dir_rules: list[tuple[int, int]] = []     # (rule, wild) whose dir glob ends here
        self.file_rules: list[tuple[int, int]] = []    # (rule, wild) whose file glob ends here


class GlobTrie:
    """Segment trie over dir and file globs. ``match_dirs`` / ``match_file`` walk one path through it, with the set of live
    nodes as an NFA state so ``**`` and wildcard segments cost the same as literals. Directory prefixes are memoised: files in
    one folder share the walk to that folder."""

    def __init__(self):
        self.root = Node()
        self._dirs: dict[tuple[str, ...], tuple[frozenset, dict[int, tuple[int, int]]]] = {}

    def add(self, rule: int, pattern: str, *, is_dir: bool) -> None:
        for alt in expand_braces(pattern):
            node = self.root
            segs = segments(alt, is_dir=is_dir)
            for seg in segs:
                if seg == "**":
                    node.star = node.star or Node(is_star=True)
                    node = node.star
                elif not any(c in seg for c in WILD):
                    node = node.lit.setdefault(seg, Node())
                else:
                    rx = re.compile(translate(seg), re.DOTALL)
                    for r, child in node.rx:
                        if r.pattern == rx.pattern:
                            node = child
                            break
                    else:
                        child = Node()
                        node.rx.append((rx, child))
                        node = child
            (node.dir_rules if is_dir else node.file_rules).append((rule, wild_segments(segs)))
        self._dirs.clear()

    @staticmethod
    def _closure(states: set) -> frozenset:
        for n in list(states):
            s = n.star
            while s is not None:
                states.add(s)
                s = s.star
        return frozenset(states)

    def _step(self, states, seg: str) -> frozenset:
        nxt: set = set()
        for n in states:
            if n.is_star:
                nxt.add(n)
            c = n.lit.get(seg)
            if c is not None:
                nxt.add(c)
            for rx, c in n.rx:
                if rx.fullmatch(seg):
                    nxt.add(c)
        return self._closure(nxt)

    def match_dirs(self, parts: tuple[str, ...]) -> tuple[frozenset, dict[int, tuple[int, int]]]:
        """(live nodes, {dir rule: (depth, -wild)}) for the folder ``parts``: per rule the best (deepest, then least wild) of
        the ancestor folders it matches. Higher tuples are more specific."""
        hit = self._dirs.get(parts)
        if hit is not None:
            return hit
        if not parts:
            states = self._closure({self.root})
            matched: dict[int, tuple[int, int]] = {}
        else:
            pstates, matched = self.match_dirs(parts[:-1])
            states = self._step(pstates, parts[-1])
            if any(n.dir_rules for n in states):
                matched = dict(matched)
        for n in states:
            for r, w in n.dir_rules:
                key = (len(parts), -w)
                if key > matched.get(r, (-1, 0)):
                    matched[r] = key
        self._dirs[parts] = (states, matched)
        return states, matched

    def match_file(self, path: str) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
        """({dir rule: (depth, -wild)}, {file rule: wild}) for one file path."""
        *folders, name = path.split("/")
        states, dir_matched = self.match_dirs(tuple(folders))
        files: dict[int, int] = {}
        for n in self._step(states, name):
            for r, w in n.file_rules:
                if w < files.get(r, 1 << 30):
                    files[r] = w
        return dir_matched, files
