# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/cargo_introspect.py
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Partial copy: only package_name (+helper) called by _rewire_unique_stub_nodes (user-approved, manifest gap).

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found,no-redef]
        except ModuleNotFoundError:
            raise ImportError(
                "--cargo on Python 3.10 needs tomli. Install with: pip install tomli"
            ) from None

    with path.open("rb") as manifest:
        return tomllib.load(manifest)


def package_name(manifest: Path) -> str | None:
    """A Cargo.toml's `[package] name` as Rust spells it in a path (`-` -> `_`).

    Returns None when the manifest has no package name, cannot be read, or
    cannot be parsed. Callers that scope a Rust import to a crate treat "no
    name" as "no crate", never as an error, so this stays silent.
    """
    try:
        package = _load_toml(manifest).get("package")
    except (OSError, ValueError):
        return None
    except ImportError:  # Python 3.10 without tomli: recover the one key we need
        try:
            text = manifest.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        match = re.search(r'^\[package\][^\[]*?^name\s*=\s*"([^"]+)"', text, re.M | re.S)
        name = match.group(1) if match else None
    else:
        name = package.get("name") if isinstance(package, dict) else None
    return name.replace("-", "_") if isinstance(name, str) and name else None
