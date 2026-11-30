"""Shared by the golden generator (runs under _ref/.venv) and the parity test. Stdlib only."""
from __future__ import annotations

from pathlib import Path

TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS / "fixtures"
GOLDEN = TESTS / "golden"
LANGS = ["python", "javascript", "typescript", "tsx"]
SUFFIXES = {".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"}


def fixture_files(lang: str) -> list[Path]:
    root = FIXTURES / lang
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in SUFFIXES)
