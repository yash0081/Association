"""Cards: what an agent sees about one candidate block (docs/spec_indexing.md, "Give agents cards ...").

card    per block facts (signature, decorators + external flag, exported, test path, passed_into, known callers) plus the
        trigger that made it a candidate, with its evidence line located in the file.
header  short and shared by every card of a call: repo types, dependencies (package.json / pyproject / Cargo), manifest
        lines (the targets of facts/manifests.py), top-level directories. Capped (``HeaderConfig``) so it stays short.

Both are plain JSON-serialisable dicts: they go to the model as they are and into the jsonl log as they are.
"""
from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass

from facts import Facts
from symbols.table import SymbolIndex

_WS = re.compile(r"\s+")


def norm(text: str) -> str:
    return _WS.sub(" ", text or "").strip()


@dataclass
class HeaderConfig:
    max_deps: int = 40
    max_manifest_lines: int = 20
    max_top_dirs: int = 20


def _deps(index: SymbolIndex, manifests, cfg: HeaderConfig) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {"python": set(), "js": set(), "rust": set()}
    for m in sorted({rt.manifest for rt in manifests.repo_types.values()}):
        raw = (index.snapshot.read(m) or b"").decode("utf8", "replace")
        try:
            if m.endswith("package.json"):
                pj = json.loads(raw)
                for k in ("dependencies", "devDependencies", "peerDependencies"):
                    out["js"] |= set((pj.get(k) or {}))
            elif m.endswith("pyproject.toml"):
                t = tomllib.loads(raw)
                for d in (t.get("project") or {}).get("dependencies") or []:
                    if (mm := re.match(r"[A-Za-z0-9_.-]+", d.strip())):
                        out["python"].add(mm.group(0).lower())
                out["python"] |= {k.lower() for k in (((t.get("tool") or {}).get("poetry") or {}).get("dependencies") or {})
                                  if k.lower() != "python"}
            elif m.endswith("Cargo.toml"):
                out["rust"] |= set(tomllib.loads(raw).get("dependencies") or {})
        except (ValueError, AttributeError):
            continue
    return {k: sorted(v)[:cfg.max_deps] for k, v in out.items() if v}


def build_header(index: SymbolIndex, facts: Facts, cfg: HeaderConfig | None = None) -> dict:
    cfg = cfg or HeaderConfig()
    m = facts.manifests
    lines = [f"{t.source}: {t.text}" for t in sorted(m.targets, key=lambda t: (t.source, t.manifest, t.line))]
    tops = sorted({p.split("/")[0] for p in index.records if "/" in p})
    return {"repo_types": {(root or "."): rt.kind for root, rt in sorted(m.repo_types.items())},
            "deps": _deps(index, m, cfg), "manifest_lines": lines[:cfg.max_manifest_lines], "top_dirs": tops[:cfg.max_top_dirs]}


# ---- locating lines / code ------------------------------------------------------------------------------------
def file_lines(index: SymbolIndex, path: str) -> list[str]:
    return (index.snapshot.read(path) or b"").decode("utf8", "replace").splitlines()


def locate(index: SymbolIndex, file: str, text: str, line: int | None, start: int | None, end: int | None) -> int | None:
    """`line` when it holds `text` (first line of it, whitespace-normalised); else the first line in [start, end] that does;
    else `line` unchanged (the caller keeps what the trigger rules said)."""
    lines = file_lines(index, file)
    want = norm(text.splitlines()[0] if text else "")
    if not want or (line and 0 < line <= len(lines) and want in norm(lines[line - 1])):
        return line
    lo = max(1, start or 1)
    for n in range(lo, min(len(lines), end or (lo + 40)) + 1):
        if want in norm(lines[n - 1]):
            return n
    return line


def block_text(index: SymbolIndex, block_id: str, max_chars: int = 6000) -> str | None:
    """Source of a block, numbered (``12| code``), for the agent's read_block tool."""
    file = block_id.split("::", 1)[0]
    rec = index.records.get(file)
    b = next((b for b in rec.blocks if b["id"] == block_id), None) if rec else None
    if b is None:
        return None
    lines = file_lines(index, file)
    start = b["start"] or 1
    end = b["end"] or min(len(lines), start + 60)
    out, size = [], 0
    for n in range(start, end + 1):
        row = f"{n}| {lines[n - 1]}"
        size += len(row) + 1
        if size > max_chars:
            out.append("... (truncated)")
            break
        out.append(row)
    return "\n".join(out)


def content_hash(index: SymbolIndex, block_id: str) -> str:
    """The parse's content hash of the block (whitespace/comments/name normalised); the block text if the parse has none."""
    file = block_id.split("::", 1)[0]
    b = next((b for b in index.records[file].blocks if b["id"] == block_id), None)
    if b and b.get("content_hash"):
        return b["content_hash"]
    return hashlib.sha256((block_text(index, block_id, 10**6) or block_id).encode()).hexdigest()[:16]


def build_card(index: SymbolIndex, facts: Facts, cand, group_size: int) -> dict:
    bf = facts.blocks[cand.block_id]
    t = cand.trigger
    b = next(b for b in index.records[bf.file].blocks if b["id"] == bf.block_id)
    line = locate(index, t.evidence.file, t.evidence.text, t.evidence.line, bf.start, b["end"]) if t.evidence.file == bf.file \
        else t.evidence.line
    return {
        "id": bf.block_id, "pattern_key": cand.pattern_key, "group_size": group_size, "content_hash": content_hash(index, bf.block_id),
        "file": bf.file, "name_path": bf.name_path, "kind": bf.kind, "signature": bf.signature, "exported": bf.exported,
        "is_test_path": bf.is_test_path, "known_callers": bf.known_callers, "known_callers_non_test": bf.known_callers_non_test,
        "decorators": [{"text": d.text, "external": d.external} for d in bf.decorators],
        "passed_into": [{"callee": p.callee, "callee_external": p.callee_external, "position": p.position, "keyword": p.keyword,
                         "line": p.line} for p in bf.passed_into],
        "trigger": {"level": t.level, "source": t.source,
                    "evidence": {"file": t.evidence.file, "line": line, "text": t.evidence.text}},
    }
