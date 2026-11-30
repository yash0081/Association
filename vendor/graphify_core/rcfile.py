# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# NEW FILE (not part of Graphify). Project-level (.graphifyrc) extension remaps are not supported: no overrides.
# Stands in for / is derived from: graphify/rcfile.py
from __future__ import annotations

from pathlib import Path


def effective_suffix(path: "Path | str") -> str:
    """The suffix to treat ``path`` as having. Upstream applies .graphifyrc remaps; we have none."""
    return Path(path).suffix


def get_language_overrides() -> dict[str, str]:
    return {}
