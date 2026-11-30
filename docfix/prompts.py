"""The correction loop's prompt files (``prompts/critic.md``, ``prompts/correction.md``)."""
from __future__ import annotations

from column.prompts import load_prompt


def critic_prompt(directory=None) -> str:
    return load_prompt("critic.md", directory)


def correction_prompt(directory=None) -> str:
    return load_prompt("correction.md", directory)
