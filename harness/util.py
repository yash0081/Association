"""Small shared helpers: token estimate, stable JSON, truncation."""
from __future__ import annotations

import hashlib
import json


def est_tokens(text: str) -> int:
    """About 4 characters per token. No tokenizer dependency; good enough for caps and budgets (the API reports real counts)."""
    return (len(text) + 3) // 4


def dumps(obj) -> str:
    """Compact, key-sorted, non-ASCII-preserving JSON: the same object is always the same bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()[:16]


def truncate_tokens(text: str, cap: int, more_hint: str = "") -> tuple[str, bool]:
    """Cut ``text`` at a line boundary so it fits ``cap`` tokens; append a note saying how to see more.

    Returns (text, truncated). A single line longer than the cap is cut by characters."""
    if est_tokens(text) <= cap:
        return text, False
    lines = text.split("\n")
    kept: list[str] = []
    size = 0
    for ln in lines:
        cost = est_tokens(ln) + 1
        if size + cost > cap and kept:
            break
        if size + cost > cap:                         # one huge line: cut it
            ln = ln[: max(1, cap * 4)]
            cost = cap
        kept.append(ln)
        size += cost
    shown = len(kept)
    note = (f"[truncated: showed {shown} of {len(lines)} lines (~{size} of ~{est_tokens(text)} tokens)"
            + (f"; use {more_hint} to see more" if more_hint else "") + "]")
    return "\n".join(kept) + "\n" + note, True
