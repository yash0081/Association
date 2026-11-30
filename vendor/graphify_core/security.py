# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# NEW FILE (not part of Graphify). Label/secret scrubbing is not applied: pass-through (see open question in the Phase 2 summary).
# Stands in for / is derived from: graphify/security.py
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def sanitize_metadata(metadata: "Mapping[str, Any] | None") -> dict[str, object]:
    """Upstream HTML-escapes, truncates and control-char-strips metadata; this stub copies it verbatim."""
    if metadata is None:
        return {}
    return dict(metadata)


def redact_secrets(text: "str | None") -> str:
    """Upstream replaces credential-shaped substrings with [redacted]; this stub is the identity."""
    if text is None:
        return ""
    return text
