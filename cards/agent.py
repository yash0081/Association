"""The agent behind ``label_trigger_cards(header, cards)``: a real LLM client (config flag) and a mock for tests.

    agent.label_trigger_cards(header, cards, read_block=None) -> list[{id, trigger: yes|no|unsure, kind, label,
                                                                       evidence: {file, line, text}, confidence}]

``read_block(id)`` is the tool that returns a block's full code. It is budgeted per batch (``BlockReader``, 3 reads): the
fourth read raises ``BudgetExceeded`` and the model is told the budget is spent. Nothing in here checks the answer: that is
cards/label.py (evidence must exist, kind must be in the fixed list, ...).

Backends (``AgentConfig.backend``):
  ``mock``        ``MockAgent`` (default): deterministic, records its calls; tests give it a responder.
  ``gateway``  ``GatewayAgent``: OpenAI-compatible chat completions with a ``read_block`` function tool, stdlib HTTP only
                  (no new dependency). Needs ``AI_GATEWAY_API_KEY`` (environment, or a ``.env`` file in the working
                  directory) and a model (``AgentConfig.model`` or ``ASSOC_LLM_MODEL``); it never picks one for you.
"""
from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol

from facts.triggers import KINDS

PROMPT_VERSION = 1


class BudgetExceeded(Exception):
    pass


class AgentError(Exception):
    pass


class BlockReader:
    """read_block(id) with a budget; one per batch."""

    def __init__(self, fetch: Callable[[str], str | None], max_reads: int = 3):
        self._fetch, self.max_reads, self.reads, self._lock = fetch, max_reads, [], threading.Lock()

    def __call__(self, block_id: str) -> str:
        with self._lock:
            if len(self.reads) >= self.max_reads:
                raise BudgetExceeded(f"read_block budget of {self.max_reads} per batch is spent")
            self.reads.append(block_id)
        return self._fetch(block_id) or f"error: unknown block {block_id}"


class Agent(Protocol):
    name: str

    def label_trigger_cards(self, header: dict, cards: list[dict], read_block: BlockReader | None = None) -> list[dict]: ...


@dataclass
class AgentConfig:
    backend: str = "mock"                      # mock | gateway
    model: str | None = None                   # gateway: required (or ASSOC_LLM_MODEL)
    api_key_env: str = "AI_GATEWAY_API_KEY"
    base_url: str = "https://ai-gateway.vercel.sh/v1"
    timeout: float = 120.0


# ---- mock -----------------------------------------------------------------------------------------------------
_KIND_HINTS = (("http_route", r"(^|\.)(get|post|put|patch|delete|head|options|route|api_route|websocket|all|use)$"),
               ("cli", r"(^|\.)(command|group|callback|option|argument)$"),
               ("scheduled", r"(^|\.)(task|periodic_task|schedule|cron|scheduled_job|every)$"),
               ("event", r"(^|\.)(on|on_event|listener|subscribe|receiver|connect|event_handler|add_event_handler)$"))


def default_responder(card: dict, header: dict, read_block=None) -> dict:
    """A rule of thumb standing in for a model: external decorator / callee names decide the kind; 0-caller roots are "no"."""
    ev = card["trigger"]["evidence"]
    key = card["pattern_key"]
    if key.startswith(("decorator:", "passed_into:")):
        name = key.split(":", 1)[1].split("#")[0]
        kind = next((k for k, rx in _KIND_HINTS if re.search(rx, name)), "process_entry")
        return {"id": card["id"], "trigger": "yes", "kind": kind, "label": f"{name} -> {card['name_path']}",
                "evidence": dict(ev), "confidence": 0.8}
    return {"id": card["id"], "trigger": "no", "kind": "unknown", "label": "internal helper", "evidence": dict(ev),
            "confidence": 0.6}


class MockAgent:
    """Deterministic agent for tests. ``calls`` lists, per call, the ids of the cards it was given."""
    name = "mock"

    def __init__(self, responder: Callable[..., dict] | None = None):
        self.responder = responder or default_responder
        self.calls: list[list[str]] = []
        self.seen: list[dict] = []                       # every card dict received, in order
        self._lock = threading.Lock()

    def label_trigger_cards(self, header, cards, read_block=None):
        with self._lock:
            self.calls.append([c["id"] for c in cards])
            self.seen.extend(cards)
        return [self.responder(c, header, read_block) for c in cards]


# ---- real client ----------------------------------------------------------------------------------------------
SYSTEM_PROMPT = f"""You review candidate entry points ("triggers") of a code repository: places where execution starts that no
other code in the repo calls (a web route, a CLI command, a scheduled job, an event handler, a UI page, a plugin hook, an
exported public API, a process entry, a test).

You get a repo header (dependencies, manifest lines, top-level dirs) and a list of cards, one per candidate block. Cards were
chosen as representatives of a pattern group (card.pattern_key): your answer applies to the whole group, so judge the pattern,
not just the one block.

For every card answer:
  id          the card id
  trigger     "yes" (it is an entry point), "no" (an ordinary internal function nobody happens to call), or "unsure"
  kind        one of {", ".join(KINDS)} ("unknown" if trigger is not yes)
  label       a short human label, e.g. "POST /orders", "cli: db migrate", "nightly cleanup"
  evidence    {{"file", "line", "text"}}: ONE source line that proves it (a decorator line, the call that registers the
              handler, the manifest line). It is checked mechanically: the text must be on that line of that file.
              card.trigger.evidence is a line already known to exist; read_block shows numbered code.
  confidence  0..1
Use the read_block(id) tool only when a card is unclear (at most 3 reads per batch). Answer with a JSON array only, one
object per card, no prose."""

READ_BLOCK_TOOL = {"type": "function", "function": {
    "name": "read_block", "description": "Full source code of a block (numbered lines). At most 3 reads per batch.",
    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}


def _dotenv(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:
        for ln in open(".env", encoding="utf8"):
            k, _, v = ln.strip().partition("=")
            if k == name and v:
                return v.strip().strip("\"'")
    except OSError:
        pass
    return None


def _http(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_json_array(text: str) -> list[dict]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        data = json.loads(text)
    except ValueError:
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            raise AgentError("the model's answer holds no JSON array")
        data = json.loads(m.group(0))
    if not isinstance(data, list):
        raise AgentError("the model's answer is not a JSON array")
    return data


class GatewayAgent:
    def __init__(self, cfg: AgentConfig, transport: Callable[[str, dict, dict, float], dict] | None = None):
        self.cfg = cfg
        self.model = cfg.model or os.environ.get("ASSOC_LLM_MODEL")
        if not self.model:
            raise AgentError("no model: set AgentConfig.model or ASSOC_LLM_MODEL (none is chosen for you)")
        self.name = f"gateway:{self.model}"
        self._transport = transport or _http
        self._key = None if transport else _dotenv(cfg.api_key_env)
        if transport is None and not self._key:
            raise AgentError(f"no API key: set {cfg.api_key_env}")

    def label_trigger_cards(self, header, cards, read_block=None):
        user = json.dumps({"repo": header, "cards": cards}, indent=1)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        budget = read_block.max_reads if read_block else 0
        for _ in range(budget + 4):
            payload = {"model": self.model, "messages": messages}
            if read_block is not None:
                payload["tools"] = [READ_BLOCK_TOOL]
            msg = self._transport(f"{self.cfg.base_url}/chat/completions", headers, payload, self.cfg.timeout)["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            if not calls:
                return parse_json_array(msg.get("content") or "")
            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
            for tc in calls:
                try:
                    block_id = json.loads(tc["function"].get("arguments") or "{}").get("id", "")
                    result = read_block(block_id) if read_block and tc["function"]["name"] == "read_block" else "error: no such tool"
                except BudgetExceeded as e:
                    result = f"error: {e}"
                except ValueError:
                    result = "error: arguments must be JSON {\"id\": ...}"
                messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": result})
        raise AgentError("the model kept calling tools and never answered")


def make_agent(cfg: AgentConfig | None = None, responder=None) -> Agent:
    cfg = cfg or AgentConfig()
    if cfg.backend == "mock":
        return MockAgent(responder)
    if cfg.backend == "gateway":
        return GatewayAgent(cfg)
    raise ValueError(f"unknown agent backend {cfg.backend!r} (mock | gateway)")
