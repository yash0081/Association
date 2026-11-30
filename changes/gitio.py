"""Everything that talks to git: base resolution, blob reads, rename-aware diff, hunks, attributes.

Only the `git` CLI is used (tested against git 2.23, so no `--source` for check-attr).
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass


class GitError(RuntimeError):
    pass


def git(repo: str, *args: str, input: bytes | None = None, env: dict | None = None, check: bool = True) -> bytes:
    p = subprocess.run(["git", "-C", repo, *args], input=input, capture_output=True,
                       env={**os.environ, **(env or {})})
    if check and p.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout if p.returncode == 0 else b""


def _ok(repo: str, *args: str) -> bool:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True).returncode == 0


@dataclass(frozen=True)
class Revs:
    base: str            # tree-ish all "old" content is read from
    head: str            # tree-ish all "new" content is read from
    base_desc: str       # human-readable how base was chosen
    has_commits: bool


def resolve_revs(repo: str, target_branch: str = "main", base: str | None = None, head: str = "HEAD") -> Revs:
    """base = merge-base(HEAD, target_branch); an empty repository uses git's empty tree as base.

    In a repository with no commits there is no HEAD, so the new side is the index (`git write-tree`).
    A missing target branch is an error, not a guess; pass `base` or another `target_branch`.
    """
    if not _ok(repo, "rev-parse", "--verify", "-q", "HEAD^{commit}"):
        empty = git(repo, "hash-object", "-t", "tree", "/dev/null").decode().strip()
        tree = git(repo, "write-tree").decode().strip()
        return Revs(empty, tree, "empty tree (repository has no commits); new side = index", False)
    head_sha = git(repo, "rev-parse", "--verify", f"{head}^{{commit}}").decode().strip()
    if base is not None:
        return Revs(git(repo, "rev-parse", "--verify", f"{base}^{{commit}}").decode().strip(), head_sha,
                    f"explicit base {base}", True)
    if not _ok(repo, "rev-parse", "--verify", "-q", f"{target_branch}^{{commit}}"):
        raise GitError(f"target branch {target_branch!r} not found; set target_branch= or base=")
    mb = git(repo, "merge-base", head_sha, target_branch, check=False).decode().strip()
    if not mb:
        raise GitError(f"no merge-base between HEAD and {target_branch!r}")
    return Revs(mb, head_sha, f"merge-base(HEAD, {target_branch})", True)


@dataclass(frozen=True)
class FileEntry:
    status: str          # A | D | M | R  (type changes count as M, copies as A)
    old_path: str | None
    new_path: str | None
    similarity: int | None = None
    new_sha: str | None = None      # blob sha of the new side (None for deletions)


def changed_files(repo: str, revs: Revs, rename_threshold: str = "50%") -> list[FileEntry]:
    out = git(repo, "diff", "--raw", "-z", f"-M{rename_threshold}", "--no-abbrev", "--no-color", "--no-ext-diff",
              revs.base, revs.head)
    toks = out.split(b"\0")
    entries: list[FileEntry] = []
    i = 0
    while i < len(toks) and toks[i]:
        meta = toks[i].decode().split()
        status, new_sha = meta[-1], meta[-2]
        letter = status[0]
        if letter in ("R", "C"):
            old, new = toks[i + 1].decode("utf8", "replace"), toks[i + 2].decode("utf8", "replace")
            i += 3
            entries.append(FileEntry("R", old, new, int(status[1:] or 0), new_sha) if letter == "R"
                           else FileEntry("A", None, new, None, new_sha))
        else:
            path = toks[i + 1].decode("utf8", "replace")
            i += 2
            entries.append({"A": FileEntry("A", None, path, None, new_sha), "D": FileEntry("D", path, None)}.get(
                letter, FileEntry("M", path, path, None, new_sha)))
    return entries


def read_blob(repo: str, treeish: str, path: str) -> bytes | None:
    p = subprocess.run(["git", "-C", repo, "cat-file", "blob", f"{treeish}:{path}"], capture_output=True)
    return p.stdout if p.returncode == 0 else None


_HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int       # 0 = pure insertion (old_start is the line AFTER WHICH the insertion happens)
    new_start: int
    new_count: int

    def old_lines(self) -> range:
        return range(self.old_start, self.old_start + self.old_count)

    def new_lines(self) -> range:
        return range(self.new_start, self.new_start + self.new_count)


def hunks(repo: str, revs: Revs, entry: FileEntry, rename_threshold: str = "50%") -> tuple[list[Hunk], bool]:
    """(-U0 hunks, is_binary) for one file, with rename detection on."""
    paths = [p for p in dict.fromkeys([entry.old_path, entry.new_path]) if p]
    out = git(repo, "diff", "-U0", "--no-color", "--no-ext-diff", f"-M{rename_threshold}", revs.base, revs.head,
              "--", *paths)
    binary = b"Binary files" in out or b"GIT binary patch" in out
    res = [Hunk(int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1),
                int(m.group(3)), int(m.group(4) if m.group(4) is not None else 1)) for m in _HUNK.finditer(out)]
    return res, binary


def generated_attr(repo: str, treeish: str, paths: list[str]) -> dict[str, bool | None]:
    """`linguist-generated` as set by .gitattributes *in that tree* (True / False / None = unspecified).

    git 2.23 has no `check-attr --source`, so the tree is loaded into a throwaway index and read with --cached.
    """
    if not paths:
        return {}
    with tempfile.TemporaryDirectory() as td:
        env = {"GIT_INDEX_FILE": os.path.join(td, "index")}
        git(repo, "read-tree", treeish, env=env)
        out = git(repo, "check-attr", "--cached", "-z", "--stdin", "linguist-generated",
                  input=b"\0".join(p.encode() for p in paths) + b"\0", env=env)
    toks = out.split(b"\0")
    res: dict[str, bool | None] = {}
    for i in range(0, len(toks) - 2, 3):
        path, _, value = toks[i].decode("utf8", "replace"), toks[i + 1], toks[i + 2].decode()
        res[path] = True if value in ("set", "true") else False if value in ("unset", "false") else None
    return res


def list_tree(repo: str, treeish: str) -> dict[str, str]:
    """path -> blob sha for every file in the tree (submodules skipped)."""
    out = git(repo, "ls-tree", "-r", "-z", "--full-tree", treeish)
    res: dict[str, str] = {}
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, _, path = rec.partition(b"\t")
        mode, typ, sha = meta.decode().split()
        if typ == "blob":
            res[path.decode("utf8", "replace")] = sha
    return res


def read_sha(repo: str, sha: str) -> bytes | None:
    p = subprocess.run(["git", "-C", repo, "cat-file", "blob", sha], capture_output=True)
    return p.stdout if p.returncode == 0 else None


def read_shas(repo: str, shas: list[str]) -> dict[str, bytes]:
    """Many blobs in one ``git cat-file --batch`` process (one subprocess per file is the slow way). Missing shas are omitted."""
    uniq = sorted(set(shas))
    if not uniq:
        return {}
    p = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input=("\n".join(uniq) + "\n").encode(), capture_output=True)
    out, buf, pos = {}, p.stdout, 0
    for sha in uniq:
        end = buf.index(b"\n", pos)
        header = buf[pos:end].split()
        pos = end + 1
        if len(header) == 3 and header[1] == b"blob":
            size = int(header[2])
            out[sha] = buf[pos:pos + size]
            pos += size + 1
    return out
