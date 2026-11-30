"""Text search for the ripgrep fallback. A searcher answers one question: which files mention this identifier?

``RipgrepSearcher`` runs ``rg -l -w -F`` in the repository's working tree and keeps only paths that exist in the
snapshot (the snapshot, not the working tree, is what gets parsed). Without a repository path, or without an ``rg``
binary, it scans the snapshot in Python with the same whole-word rule; ``backend`` says which one answered.
Every call is recorded in ``calls`` so callers (and tests) can see exactly when the fallback fired.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from typing import Protocol

from symbols.snapshot import RepoSnapshot


class Searcher(Protocol):
    calls: list[str]

    def files_with(self, name: str) -> list[str]: ...


class RipgrepSearcher:
    def __init__(self, snapshot: RepoSnapshot, repo: str | None = None, binary: str = "rg"):
        self.snapshot, self.repo = snapshot, repo
        self.binary = shutil.which(binary) if repo else None
        self.backend = "ripgrep" if self.binary else "python-scan"
        self.calls: list[str] = []

    def files_with(self, name: str) -> list[str]:
        self.calls.append(name)
        if self.binary:
            p = subprocess.run([self.binary, "-l", "-w", "-F", "--no-messages", "--", name, "."],
                               cwd=self.repo, capture_output=True)
            if p.returncode in (0, 1):                       # 1 = no match
                found = {ln[2:] if ln.startswith("./") else ln for ln in p.stdout.decode(errors="replace").splitlines()}
                return sorted(f for f in found if self.snapshot.exists(f))
            self.backend = "python-scan"                     # rg failed: do not give up, scan instead
        pat = re.compile(rf"(?<![\w]){re.escape(name)}(?![\w])")
        out = []
        for path in self.snapshot.paths:
            data = self.snapshot.read(path)
            if data and pat.search(data.decode("utf8", "replace")):
                out.append(path)
        return out
