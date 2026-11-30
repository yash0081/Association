"""label_trigger_cards: batches, parallel calls, code checks, retry, cache, log (docs/spec_indexing.md).

    labeler = Labeler(agent, index, cfg, cache=LabelCache(path), log_path="labels.jsonl")
    results = labeler.label_trigger_cards(header, cards)      # [{id, trigger, kind, label, evidence, confidence, flags}]

Per call
  * cards whose (content hash, pattern key) is cached skip the agent. Identical bodies share an entry, so evidence that was
    the trigger line is re-anchored to this card's own trigger line (it moves with the code and differs per block); other
    cited evidence is re-checked against today's files and the entry is dropped (a miss) if it is gone;
  * the rest go out in batches of 15-30 cards (``make_batches``: balanced, never one under 15 unless there is only one
    batch), up to ``parallel`` batches at a time;
  * every batch gets its own ``read_block`` budget (3 reads);
  * code checks on each answer: the card id is in the batch; trigger in yes|no|unsure; for yes a kind of the fixed list;
    confidence a number in 0..1; evidence required for yes and, when present, must exist: the file has that line and
    the line holds the cited text (whitespace-normalised). A rejected answer is retried ONCE (only the rejected cards, with
    the reason attached as ``card["rejection"]``); rejected twice -> ``unsure`` with the flag ``evidence_rejected`` /
    ``invalid_answer`` (or ``agent_error``), never trusted, never cached;
  * trigger=yes on a block with >= 3 known internal callers is flagged ``yes_with_known_callers`` (kept, not changed);
  * ``unsure`` is a result like any other: the block stays a root (cards/run.py).
Every card and every label (attempt, accepted or not, from agent or cache) is appended to the jsonl log.
"""
from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from facts.triggers import KINDS
from symbols.table import SymbolIndex

from .agent import PROMPT_VERSION, Agent, AgentError, BlockReader
from .cache import LabelCache, cache_key
from .card import block_text, file_lines, norm

TRIGGERS = ("yes", "no", "unsure")


@dataclass
class LabelConfig:
    batch_min: int = 15
    batch_max: int = 30
    parallel: int = 4
    max_reads: int = 3
    retries: int = 1
    flag_callers: int = 3          # trigger=yes with at least this many known internal callers is flagged


def make_batches(cards: list, lo: int = 15, hi: int = 30) -> list[list]:
    """Balanced batches of lo..hi cards (a single batch when there are at most `hi`; below `lo` only then)."""
    n = len(cards)
    if n == 0:
        return []
    nb = -(-n // hi)
    size, extra = divmod(n, nb)
    out, i = [], 0
    for b in range(nb):
        k = size + (1 if b < extra else 0)
        out.append(cards[i:i + k])
        i += k
    return out


def check_evidence(index: SymbolIndex, ev) -> str | None:
    """None when the cited line exists and holds the cited text, else the reason it does not."""
    if not isinstance(ev, dict) or not all(k in ev for k in ("file", "line", "text")):
        return "evidence must be {file, line, text}"
    file, line, text = ev["file"], ev["line"], ev["text"]
    if not isinstance(line, int) or isinstance(line, bool) or not isinstance(text, str) or not isinstance(file, str):
        return "evidence file/line/text have the wrong types"
    if index.snapshot.read(file) is None:
        return f"file {file!r} does not exist"
    rows = file_lines(index, file)
    if not 1 <= line <= len(rows):
        return f"{file} has no line {line} ({len(rows)} lines)"
    want, got = norm(text), norm(rows[line - 1])
    if not want or not got:
        return f"line {line} of {file} is blank or the cited text is empty"
    if want not in got and got not in want:
        return f"line {line} of {file} does not contain the cited text"
    return None


def _same_line_of_code(ev: dict | None, cur: dict | None) -> bool:
    return bool(ev and cur and ev.get("file") == cur.get("file") and norm(ev.get("text") or "") == norm(cur.get("text") or ""))


class Labeler:
    def __init__(self, agent: Agent, index: SymbolIndex, cfg: LabelConfig | None = None, cache: LabelCache | None = None,
                 log_path: str | None = None):
        self.agent, self.index, self.cfg = agent, index, cfg or LabelConfig()
        self.cache = cache if cache is not None else LabelCache()
        self.log_path = log_path
        self.namespace = f"{agent.name}/{PROMPT_VERSION}"
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "retries": 0, "cache_hits": 0, "rejected": 0}
        if log_path:
            open(log_path, "w").close()

    # ---- log -------------------------------------------------------------------------------------------------
    def log(self, card: dict, label: dict | None, source: str, attempt: int = 1, accepted: bool = True, reason: str | None = None):
        if not self.log_path:
            return
        row = {"card": card, "label": label, "source": source, "attempt": attempt, "accepted": accepted, "reason": reason}
        with self._lock, open(self.log_path, "a", encoding="utf8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    # ---- checks ----------------------------------------------------------------------------------------------
    def _validate(self, card: dict, raw) -> tuple[dict | None, str | None]:
        if not isinstance(raw, dict):
            return None, "answer is not an object"
        trig, kind = raw.get("trigger"), raw.get("kind", "unknown")
        if trig not in TRIGGERS:
            return None, f"trigger must be one of {TRIGGERS}"
        if trig == "yes" and kind not in KINDS:
            return None, f"kind must be one of {KINDS} when trigger is yes"
        if trig != "yes" and kind not in KINDS + ("unknown",):
            return None, "kind is not in the fixed list"
        conf = raw.get("confidence")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
            return None, "confidence must be a number in 0..1"
        ev = raw.get("evidence")
        if ev is not None or trig == "yes":
            why = check_evidence(self.index, ev) if ev is not None else "trigger=yes needs cited evidence"
            if why:
                return None, f"evidence rejected: {why}"
        label = raw.get("label")
        out = {"id": card["id"], "trigger": trig, "kind": kind, "label": label if isinstance(label, str) else "",
               "evidence": ev, "confidence": float(conf), "flags": []}
        if trig == "yes" and card.get("known_callers", 0) >= self.cfg.flag_callers:
            out["flags"].append("yes_with_known_callers")
        return out, None

    @staticmethod
    def _fallback(card: dict, reason: str, flag: str) -> dict:
        return {"id": card["id"], "trigger": "unsure", "kind": "unknown", "label": "", "evidence": None, "confidence": 0.0,
                "flags": [flag], "reason": reason}

    # ---- one batch -------------------------------------------------------------------------------------------
    def _call(self, header: dict, cards: list[dict]) -> dict[str, object]:
        reader = BlockReader(lambda i: block_text(self.index, i), self.cfg.max_reads)
        with self._lock:
            self.stats["calls"] += 1
        try:
            raw = self.agent.label_trigger_cards(header, cards, reader)
        except (AgentError, OSError, ValueError) as e:
            return {c["id"]: ("agent_error", str(e)) for c in cards}
        ids = {c["id"] for c in cards}
        by_id: dict[str, object] = {}
        for r in raw if isinstance(raw, list) else []:
            if isinstance(r, dict) and r.get("id") in ids and r["id"] not in by_id:
                by_id[r["id"]] = r
        return {c["id"]: by_id.get(c["id"], ("invalid_answer", "no answer for this card")) for c in cards}

    def _run_batch(self, header: dict, batch: list[dict]) -> dict[str, dict]:
        done: dict[str, dict] = {}
        pending = batch
        for attempt in range(1, self.cfg.retries + 2):
            if not pending:
                break
            if attempt > 1:
                with self._lock:
                    self.stats["retries"] += 1
            answers = self._call(header, pending)
            nxt = []
            for card in pending:
                raw = answers[card["id"]]
                if isinstance(raw, tuple):
                    res, why, flag = None, raw[1], raw[0]
                else:
                    res, why = self._validate(card, raw)
                    flag = "evidence_rejected" if why and why.startswith("evidence") else "invalid_answer"
                self.log(card, res if res else (raw if isinstance(raw, dict) else None), "agent", attempt, res is not None, why)
                if res is not None:
                    done[card["id"]] = res
                    continue
                with self._lock:
                    self.stats["rejected"] += 1
                if attempt <= self.cfg.retries:
                    retry = copy.deepcopy(card)
                    retry["rejection"] = why
                    nxt.append(retry)
                else:
                    done[card["id"]] = self._fallback(card, why, flag)
            pending = nxt
        return done

    # ---- the interface ---------------------------------------------------------------------------------------
    def label_trigger_cards(self, header: dict, cards: list[dict]) -> list[dict]:
        results: dict[str, dict] = {}
        todo: list[dict] = []
        for card in cards:
            key = cache_key(self.namespace, card["content_hash"], card["pattern_key"])
            hit = self.cache.get(key)
            if hit is not None:
                cur = card.get("trigger", {}).get("evidence")
                if hit.get("evidence_anchor") == "trigger" and cur:
                    hit["evidence"] = dict(cur)
                res, _ = self._validate(card, {**hit, "id": card["id"]})
                if res is not None:
                    results[card["id"]] = res
                    with self._lock:
                        self.stats["cache_hits"] += 1
                    self.log(card, res, "cache")
                    continue
                self.cache.drop(key)
            todo.append(card)
        batches = make_batches(todo, self.cfg.batch_min, self.cfg.batch_max)
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.parallel)) as pool:
            for done in pool.map(lambda b: self._run_batch(header, b), batches):
                results.update(done)
        for card in todo:
            res = results[card["id"]]
            if all(f == "yes_with_known_callers" for f in res["flags"]):          # rejected / errored answers are never cached
                entry = {k: v for k, v in res.items() if k not in ("id", "flags")}
                if _same_line_of_code(res.get("evidence"), card.get("trigger", {}).get("evidence")):
                    entry["evidence_anchor"] = "trigger"
                self.cache.put(cache_key(self.namespace, card["content_hash"], card["pattern_key"]), entry)
        self.cache.save()
        return [results[c["id"]] for c in cards]
