"""The repo the symbol table indexes: the base commit with the PR's changes overlaid.

    snap = RepoSnapshot.from_git(repo_path, revs)       # base tree + (base -> head changes) overlay
    snap = RepoSnapshot.from_files({"a.py": b"..."})    # in-memory (tests, tools)

Every file has a content hash: the git blob sha (identical for identical bytes, known without reading the file),
which is what the per-file cache is keyed on. Unchanged files keep their base-commit sha; added/modified/renamed
files take the sha of the PR's version; deleted files are gone.
"""
from __future__ import annotations

import hashlib
from typing import Callable

from changes import gitio


def blob_sha(data: bytes) -> str:
    """git's blob id for `data`."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class RepoSnapshot:
    def __init__(self, shas: dict[str, str], read: Callable[[str], bytes | None], description: str = "",
                 overlaid: frozenset[str] = frozenset(), read_many: Callable[[list[str]], dict[str, bytes]] | None = None):
        self._shas = dict(shas)
        self._read = read
        self._read_many = read_many         # optional: paths -> {path: bytes} in one go (see prefetch)
        self.description = description
        self.overlaid = overlaid            # paths whose content comes from the PR, not the base commit
        self._cache: dict[str, bytes | None] = {}

    # ---- constructors ----------------------------------------------------------------------------------
    @classmethod
    def from_files(cls, files: dict[str, bytes | str]) -> "RepoSnapshot":
        data = {p: (c.encode() if isinstance(c, str) else c) for p, c in files.items()}
        return cls({p: blob_sha(c) for p, c in data.items()}, data.get, "in-memory")

    @classmethod
    def from_git(cls, repo: str, revs: gitio.Revs, rename_threshold: str = "50%") -> "RepoSnapshot":
        shas = gitio.list_tree(repo, revs.base)
        overlaid: set[str] = set()
        for e in gitio.changed_files(repo, revs, rename_threshold):
            if e.old_path and e.old_path != e.new_path:
                shas.pop(e.old_path, None)
            if e.new_path and e.new_sha:
                shas[e.new_path] = e.new_sha
                overlaid.add(e.new_path)
        by_sha = dict(shas)
        return cls(shas, lambda p: gitio.read_sha(repo, by_sha[p]) if p in by_sha else None,
                   f"{revs.base_desc} + PR changes", frozenset(overlaid),
                   lambda paths: {p: b for p, b in zip(paths, map(gitio.read_shas(repo, [by_sha[p] for p in paths]).get,
                                                                  [by_sha[p] for p in paths])) if b is not None})

    # ---- access ----------------------------------------------------------------------------------------
    @property
    def paths(self) -> list[str]:
        return sorted(self._shas)

    def sha(self, path: str) -> str | None:
        return self._shas.get(path)

    def exists(self, path: str) -> bool:
        return path in self._shas

    def prefetch(self, paths) -> None:
        """Load many files into the read cache at once (one batched git process instead of one per file)."""
        want = [p for p in dict.fromkeys(paths) if p in self._shas and p not in self._cache]
        if self._read_many and want:
            self._cache.update(self._read_many(want))

    def read(self, path: str) -> bytes | None:
        if path not in self._cache:
            self._cache[path] = self._read(path) if path in self._shas else None
        return self._cache[path]
