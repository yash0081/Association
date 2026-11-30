"""Label cache: validated labels keyed by content hash + pattern key (+ which agent and prompt produced them).

    key = sha256(namespace | content_hash | pattern_key)

``namespace`` is the agent's name and prompt version (``mock/1``, ``gateway:<model>/1``): a label from another model or
another prompt is not reused. In memory, or in a JSON file when a path is given (``save()`` writes it).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading


def cache_key(namespace: str, content_hash: str, pattern_key: str) -> str:
    return hashlib.sha256(f"{namespace}\x00{content_hash}\x00{pattern_key}".encode()).hexdigest()


class LabelCache:
    def __init__(self, path: str | None = None):
        self.path = path
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        if path and os.path.exists(path):
            with open(path, encoding="utf8") as f:
                self._data = json.load(f)

    def get(self, key: str) -> dict | None:
        with self._lock:
            v = self._data.get(key)
            self.hits += v is not None
            self.misses += v is None
            return json.loads(json.dumps(v)) if v is not None else None

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = json.loads(json.dumps(value))

    def drop(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)

    def __len__(self) -> int:
        return len(self._data)

    def save(self) -> None:
        if self.path:
            with self._lock, open(self.path, "w", encoding="utf8") as f:
                json.dump(self._data, f, indent=1, sort_keys=True)
