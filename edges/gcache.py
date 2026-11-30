"""Incremental Graphify: a stable work directory and a cache of its per-file extraction.

The vendored ``extract()`` is two passes: per-file extraction, then cross-file passes (import -> symbol, member calls,
the shared direct-call pass) that resolve some names by looking at EVERY file, so they always run over the whole snapshot.
The per-file pass is about half of the time and only looks at the file's own bytes, tsconfig/package.json style configs and
which files exist (it probes paths to resolve imports). So its result is reusable while

    the file's blob sha, the set of paths the run sees, and the config files' contents are unchanged.

``GraphifyCache`` keeps that result per file (pickled next to the other caches) and wraps the vendored
``_extract_sequential`` for the duration of one run; it also keeps the throwaway directory stable (``<dir>/work``), because
Graphify's per-file ids embed the absolute path. A wrapper around a private function of the vendored copy is a deliberate
trade: nothing in ``vendor/graphify_core`` is edited, and tests/test_pipeline.py asserts that a run with the cache equals a
run without it, for cold, warm and edited snapshots.
"""
from __future__ import annotations

import copy
import hashlib
import os
import pickle
import shutil
from dataclasses import dataclass, field
from pathlib import Path

ENV_VERSION = "gcache-1"


@dataclass
class GraphifyCacheStats:
    extracted: list[str] = field(default_factory=list)        # files Graphify extracted this run
    reused: list[str] = field(default_factory=list)           # files served from the cache


class GraphifyCache:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.work = (self.dir / "work").resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._file = self.dir / "per_file.pkl"
        self.entries: dict[str, tuple[str, str, dict]] = {}       # rel path -> (sha, env digest, per-file result)
        self.stats = GraphifyCacheStats()
        if self._file.exists():
            try:
                self.entries = pickle.loads(self._file.read_bytes())
            except Exception:
                self.entries = {}

    def save(self) -> None:
        tmp = self._file.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self.entries))
        os.replace(tmp, self._file)

    # ---- the work directory ------------------------------------------------------------------------------------
    def sync(self, files: dict[str, bytes], configs: dict[str, bytes]) -> Path:
        """Make ``work`` hold exactly these files (rewriting only what differs)."""
        want = {**configs, **files}
        self.work.mkdir(parents=True, exist_ok=True)
        for dirpath, _, names in os.walk(self.work):
            for n in names:
                rel = os.path.relpath(os.path.join(dirpath, n), self.work).replace(os.sep, "/")
                if rel not in want:
                    os.unlink(os.path.join(dirpath, n))
        for rel, data in want.items():
            f = self.work / rel
            if f.exists() and f.stat().st_size == len(data) and f.read_bytes() == data:
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        for dirpath, dirs, names in os.walk(self.work, topdown=False):      # prune directories left empty
            if dirpath != str(self.work) and not os.listdir(dirpath):
                shutil.rmtree(dirpath, ignore_errors=True)
        return self.work

    def env_digest(self, files: dict[str, bytes], configs: dict[str, bytes]) -> str:
        h = hashlib.sha256(f"{ENV_VERSION}\0{self.work}".encode())
        for rel in sorted({**configs, **files}):
            h.update(rel.encode() + b"\0")                       # which files exist ...
        for rel in sorted(configs):
            h.update(rel.encode() + b"\0" + hashlib.sha256(configs[rel]).digest())   # ... and what the configs say
        return h.hexdigest()

    # ---- wrapping the vendored per-file pass ------------------------------------------------------------------
    def wrapper(self, original, shas: dict[str, str], env: str):
        root_str = str(self.work)
        stats = self.stats

        def cached_sequential(work, per_file, root):
            miss = []
            for idx, path in work:
                rel = os.path.relpath(str(path), root_str).replace(os.sep, "/")
                hit = self.entries.get(rel)
                if hit and hit[0] == shas.get(rel) and hit[1] == env:
                    per_file[idx] = copy.deepcopy(hit[2])
                    stats.reused.append(rel)
                else:
                    miss.append((idx, path))
            original(miss, per_file, root)
            for idx, path in miss:
                rel = os.path.relpath(str(path), root_str).replace(os.sep, "/")
                stats.extracted.append(rel)
                res = per_file[idx]
                if res is not None and not res.get("error") and shas.get(rel):
                    self.entries[rel] = (shas[rel], env, copy.deepcopy(res))
                else:
                    self.entries.pop(rel, None)
        return cached_sequential

    def prune(self, keep: set[str]) -> None:
        for rel in [r for r in self.entries if r not in keep]:
            del self.entries[rel]
