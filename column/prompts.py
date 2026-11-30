"""The column loop's prompt files (``prompts/column_base.md``, ``prompts/column_role.md``), read from the repository's prompts folder.

The system prompt of the loop is: base + role + initial context (Phase 13); the status header follows it as its own message
(see harness/prompt.py). Subagents get the same base and the same initial context with their own role."""
from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(name: str, directory: str | Path | None = None) -> str:
    return (Path(directory) if directory else PROMPTS_DIR).joinpath(name).read_text(encoding="utf-8")


def column_base(directory: str | Path | None = None) -> str:
    return load_prompt("column_base.md", directory)


def column_role(directory: str | Path | None = None) -> str:
    return load_prompt("column_role.md", directory)
