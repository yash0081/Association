# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# NEW FILE (not part of Graphify). Only _find_vcs_root is needed (by resolution._find_js_project_anchor).
# Stands in for / is derived from: graphify/detect.py
from __future__ import annotations

from pathlib import Path


def _find_vcs_root(start: Path) -> Path | None:
    """Upstream walks up looking for .git/.hg/... markers. We are handed the scan root, so use it."""
    from .base import active_scan_root

    root = active_scan_root()
    if root is None:
        return None
    try:
        Path(start).resolve().relative_to(Path(root).resolve())
    except ValueError:
        return None
    return Path(root).resolve()
