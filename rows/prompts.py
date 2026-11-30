"""The row loop's prompt files (``prompts/row_base.md``, ``prompts/row_role.md``), read from the repository's prompts folder. The system
prompt of the main loop is: base + role + initial context (the repo's initial context, then the compressed trigger view and the shared-function
candidates); the status header follows it as its own message (harness/prompt.py), exactly as in the column loop."""
from __future__ import annotations

from pathlib import Path

from column.prompts import load_prompt


def row_base(directory: str | Path | None = None) -> str:
    return load_prompt("row_base.md", directory)


def row_role(directory: str | Path | None = None) -> str:
    return load_prompt("row_role.md", directory)
