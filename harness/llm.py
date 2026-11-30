"""LLM client: Vercel AI Gateway (OpenAI-compatible chat completions) behind one interface, plus a scripted mock for tests.

    cfg = ModelConfig.load()                       # config/models.yaml (+ ASSOC_MODEL_<TIER> overrides)
    llm = GatewayClient(cfg, CallLog(run.llm_log))
    resp = await llm.chat(messages, tier="cheap", tools=[...], schema=None, budget=b)

* ``tier`` ("cheap" / "strong") picks the model. Nothing else in the code names a model.
* Tools and the JSON schema go in the standard OpenAI fields (``tools``, ``response_format``); model ids are the gateway's
  ``creator/model`` slugs. Nothing gateway-specific is sent.
* Every call (including failed ones) is appended to ``runs/<id>/llm.jsonl``: tier, model, tokens in/out, cost, latency, which
  agent asked and why (step / retry / escalated), a hash of the static prompt prefix (equal hashes = the prefix cache can hit).
* Cost: ``usage.cost`` when the API reports one; else tokens x the tier's price in models.yaml; else 0
  with ``cost_source: "unknown"``.
* ``settle_json`` / ``chat_json``: structured answers. Invalid JSON (or JSON that fails the schema) is retried once on the same
  tier; a second failure escalates once to the next tier (cheap -> strong), which also gets one retry; then ``InvalidJSON``.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .schema import validate
from .util import dumps, est_tokens, sha
from .yamlmini import parse_yaml

DEFAULT_MODELS_FILE = Path(__file__).resolve().parent.parent / "config" / "models.yaml"


class LLMError(Exception):
    pass


class InvalidJSON(LLMError):
    def __init__(self, message: str, attempts: list[str]):
        super().__init__(message)
        self.attempts = attempts


# ---- config -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TierConfig:
    name: str
    model: str
    max_tokens: int = 4096
    cache_control: bool = False
    price_in_per_mtok: float | None = None
    price_out_per_mtok: float | None = None


@dataclass
class ModelConfig:
    tiers: dict[str, TierConfig]
    escalation: dict[str, str] = field(default_factory=dict)
    base_url: str = "https://ai-gateway.vercel.sh/v1"
    api_key_env: str = "AI_GATEWAY_API_KEY"
    timeout: float = 120.0
    http_retries: int = 2

    @classmethod
    def load(cls, path: str | os.PathLike | None = None, env: dict | None = None) -> "ModelConfig":
        env = os.environ if env is None else env
        data = parse_yaml(Path(path or DEFAULT_MODELS_FILE).read_text(encoding="utf8"))
        tiers = {}
        for name, t in (data.get("tiers") or {}).items():
            model = env.get(f"ASSOC_MODEL_{name.upper()}") or t.get("model")
            if not model:
                raise ValueError(f"tier {name!r} has no model")
            tiers[name] = TierConfig(name, model, int(t.get("max_tokens") or 4096), bool(t.get("cache_control")),
                                     t.get("price_in_per_mtok"), t.get("price_out_per_mtok"))
        if not tiers:
            raise ValueError("models.yaml defines no tiers")
        esc = dict(data.get("escalation") or {})
        for a, b in esc.items():
            if a not in tiers or b not in tiers:
                raise ValueError(f"escalation {a} -> {b}: both must be tiers")
        return cls(tiers, esc, data.get("base_url") or cls.base_url, data.get("api_key_env") or cls.api_key_env,
                   float(data.get("timeout") or 120), int(data.get("http_retries") or 0))

    def tier(self, name: str) -> TierConfig:
        if name not in self.tiers:
            raise ValueError(f"unknown tier {name!r} (have {sorted(self.tiers)})")
        return self.tiers[name]


# ---- request / response -----------------------------------------------------------------------------------------------
@dataclass
class ChatRequest:
    messages: list[dict]
    tier: str
    tools: list[dict] | None = None
    schema: dict | None = None
    schema_name: str = "answer"
    max_tokens: int | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None               # None when the model's arguments were not valid JSON
    raw: str = ""
    error: str | None = None


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall]
    tier: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    cost_source: str = "api"             # api | computed | unknown
    latency: float = 0.0
    finish_reason: str | None = None

    def assistant_message(self) -> dict:
        """The message to append to the conversation for this reply."""
        msg: dict = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.raw or "{}"}}
                                 for c in self.tool_calls]
        return msg


def build_payload(cfg: ModelConfig, req: ChatRequest) -> dict:
    t = cfg.tier(req.tier)
    messages = list(req.messages)
    if t.cache_control and messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        # an explicit cache breakpoint after the static prefix (anthropic models, via the gateway's message-level field); the text is untouched
        messages[0] = {**messages[0], "cache_control": {"type": "ephemeral"}}
    if req.schema and not req.tools and messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):
        # some gateway-routed models do not enforce response_format; put the schema in the message body as well so they know the exact keys
        hint = "\n\nRequired JSON schema (reply with ONLY valid JSON matching this schema):\n" + json.dumps(req.schema, separators=(",", ":"))
        if hint not in messages[-1]["content"]:
            messages[-1] = {**messages[-1], "content": messages[-1]["content"] + hint}
    payload: dict = {"model": t.model, "messages": messages, "max_tokens": req.max_tokens or t.max_tokens}
    if req.tools:
        payload["tools"] = req.tools
    if req.schema:
        payload["response_format"] = {"type": "json_schema",
                                      "json_schema": {"name": req.schema_name, "strict": True, "schema": req.schema}}
    return payload


def parse_tool_calls(raw_calls: list[dict] | None) -> list[ToolCall]:
    out = []
    for i, c in enumerate(raw_calls or []):
        fn = c.get("function") or {}
        raw = fn.get("arguments")
        raw_s = raw if isinstance(raw, str) else json.dumps(raw or {})
        args, err = None, None
        try:
            args = json.loads(raw_s) if raw_s.strip() else {}
            if not isinstance(args, dict):
                args, err = None, "arguments must be a JSON object"
        except ValueError as e:
            err = f"arguments are not valid JSON ({e})"
        out.append(ToolCall(c.get("id") or f"call_{i}", fn.get("name", ""), args, raw_s, err))
    return out


def prefix_hash(messages: list[dict], tools: list[dict] | None) -> str | None:
    """Hash of what the provider can cache: the leading system message and the tool declarations."""
    if not messages or messages[0].get("role") != "system":
        return None
    return sha(dumps([messages[0], tools or []]))


# ---- log --------------------------------------------------------------------------------------------------------------------
class CallLog:
    """One JSON object per model call, appended to ``runs/<id>/llm.jsonl`` (and kept in memory)."""

    def __init__(self, path: str | os.PathLike | None = None, run_id: str | None = None):
        self.path = Path(path) if path else None
        self.run_id = run_id
        self.records: list[dict] = []
        self._lock = threading.Lock()

    def write(self, rec: dict) -> None:
        rec = {"ts": round(time.time(), 3), "run": self.run_id, **rec}
        with self._lock:
            self.records.append(rec)
            if self.path:
                with open(self.path, "a", encoding="utf8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def totals(self) -> dict:
        r = self.records
        return {"calls": len(r), "tokens_in": sum(x.get("tokens_in", 0) for x in r), "tokens_out": sum(x.get("tokens_out", 0) for x in r),
                "cost": round(sum(x.get("cost", 0.0) for x in r), 6)}


# ---- clients ----------------------------------------------------------------------------------------------------------------
class LLMBase:
    """``chat`` does the bookkeeping (concurrency cap, log, budget); subclasses implement ``_complete``."""

    def __init__(self, cfg: ModelConfig | None = None, log: CallLog | None = None, max_parallel: int = 4):
        self.cfg = cfg or ModelConfig.load()
        self.log = log or CallLog()
        self._sem = asyncio.Semaphore(max_parallel)

    async def _complete(self, req: ChatRequest) -> LLMResponse:  # pragma: no cover - interface
        raise NotImplementedError

    async def chat(self, messages: list[dict], *, tier: str, tools: list[dict] | None = None, schema: dict | None = None,
                   schema_name: str = "answer", max_tokens: int | None = None, budget=None, agent: str = "main",
                   purpose: str = "step") -> LLMResponse:
        req = ChatRequest(messages, tier, tools, schema, schema_name, max_tokens)
        base = {"agent": agent, "purpose": purpose, "tier": tier, "model": self.cfg.tier(tier).model,
                "prefix_sha": prefix_hash(messages, tools)}
        t0 = time.perf_counter()
        try:
            async with self._sem:
                resp = await self._complete(req)
        except Exception as e:
            self.log.write({**base, "ok": False, "error": f"{type(e).__name__}: {e}", "latency_s": round(time.perf_counter() - t0, 4),
                            "tokens_in": 0, "tokens_out": 0, "cost": 0.0})
            raise
        resp.latency = resp.latency or time.perf_counter() - t0
        self.log.write({**base, "model": resp.model, "ok": True, "tokens_in": resp.tokens_in, "tokens_out": resp.tokens_out,
                        "cost": resp.cost, "cost_source": resp.cost_source, "latency_s": round(resp.latency, 4),
                        "finish_reason": resp.finish_reason, "tool_calls": [c.name for c in resp.tool_calls]})
        if budget is not None:
            budget.charge(resp.tokens_in + resp.tokens_out, resp.cost)
        return resp


class ScopedLLM(LLMBase):
    """A view of ``base`` for one loop: calls go to the same client and share its concurrency cap, but they are logged to this view's
    own ``CallLog`` (so each loop's ``llm.jsonl`` and cost breakdown contain only its own calls)."""

    def __init__(self, base: LLMBase, log: CallLog):
        self.base, self.cfg, self.log, self._sem = base, base.cfg, log, base._sem

    async def _complete(self, req: ChatRequest) -> LLMResponse:
        return await self.base._complete(req)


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
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code}: {e.read()[:2000].decode('utf8', 'replace')}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"network error: {e.reason}") from e


_RETRYABLE = re.compile(r"HTTP (408|429|5\d\d)|network error|timed out")


class GatewayClient(LLMBase):
    """Vercel AI Gateway, OpenAI-compatible chat completions over stdlib HTTP. Needs AI_GATEWAY_API_KEY (environment or ``.env``)."""

    def __init__(self, cfg: ModelConfig | None = None, log: CallLog | None = None, max_parallel: int = 4,
                 transport: Callable[[str, dict, dict, float], dict] | None = None, sleep: Callable[[float], None] = time.sleep):
        super().__init__(cfg, log, max_parallel)
        self._transport, self._sleep = transport or _http, sleep
        self._key = None if transport else _dotenv(self.cfg.api_key_env)
        if transport is None and not self._key:
            raise LLMError(f"no API key: set {self.cfg.api_key_env}")

    def _post(self, payload: dict) -> dict:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        attempt = 0
        while True:
            try:
                body = self._transport(f"{self.cfg.base_url}/chat/completions", headers, payload, self.cfg.timeout)
                if body.get("error"):
                    raise LLMError(f"HTTP {body['error'].get('code', 500)}: {body['error'].get('message', body['error'])}")
                return body
            except LLMError as e:
                if attempt >= self.cfg.http_retries or not _RETRYABLE.search(str(e)):
                    raise
                self._sleep(0.5 * 2 ** attempt)
                attempt += 1

    async def _complete(self, req: ChatRequest) -> LLMResponse:
        payload = build_payload(self.cfg, req)
        t0 = time.perf_counter()
        body = await asyncio.to_thread(self._post, payload)
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = body.get("usage") or {}
        tin, tout = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        t = self.cfg.tier(req.tier)
        if usage.get("cost") is not None:
            cost, src = float(usage["cost"]), "api"
        elif t.price_in_per_mtok is not None and t.price_out_per_mtok is not None:
            cost, src = (tin * t.price_in_per_mtok + tout * t.price_out_per_mtok) / 1e6, "computed"
        else:
            cost, src = 0.0, "unknown"
        return LLMResponse(msg.get("content"), parse_tool_calls(msg.get("tool_calls")), req.tier, body.get("model") or t.model,
                           tin, tout, cost, src, time.perf_counter() - t0, choice.get("finish_reason"))


# ---- mock ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Reply:
    """One scripted answer. ``tool_calls``: ``("name", {args})`` pairs (args may be a raw string to script bad JSON)."""
    content: str | None = None
    tool_calls: tuple = ()
    tokens_in: int | None = None         # default: estimated from the prompt
    tokens_out: int | None = None        # default: estimated from the answer
    cost: float = 0.0
    finish_reason: str | None = None


def json_reply(obj: Any, **kw) -> Reply:
    return Reply(content=json.dumps(obj), **kw)


class MockExhausted(LLMError):
    pass


class MockLLM(LLMBase):
    """Scripted client. ``script``: a list of replies consumed in call order (str, ``Reply``, an Exception to raise, or a
    callable ``f(request) -> reply``); or a dict ``tier -> list`` to script each tier on its own. ``responder`` replaces the
    script entirely (``f(request) -> reply``), for tests where parallel callers make the order unpredictable.
    Every request is kept in ``calls``."""

    def __init__(self, script=None, *, responder: Callable[[ChatRequest], Any] | None = None, cfg: ModelConfig | None = None,
                 log: CallLog | None = None, max_parallel: int = 4):
        super().__init__(cfg, log, max_parallel)
        self.responder = responder
        self.script = {k: list(v) for k, v in script.items()} if isinstance(script, dict) else list(script or [])
        self.calls: list[ChatRequest] = []
        self._n = 0
        self._lock = threading.Lock()

    def _next(self, req: ChatRequest):
        if self.responder:
            return self.responder(req)
        queue = self.script.get(req.tier) if isinstance(self.script, dict) else self.script
        if not queue:
            raise MockExhausted(f"no scripted reply left for tier {req.tier!r} (call #{len(self.calls)})")
        return queue.pop(0)

    async def _complete(self, req: ChatRequest) -> LLMResponse:
        with self._lock:
            self.calls.append(req)
            item = self._next(req)
            self._n += 1
            n = self._n
        if callable(item):
            item = item(req)
        if isinstance(item, BaseException):
            raise item
        rep = Reply(content=item) if isinstance(item, str) else item
        calls = []
        for i, (name, args) in enumerate(rep.tool_calls):
            calls.append({"id": f"call_{n}_{i}", "type": "function",
                          "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}})
        text = rep.content or ""
        tin = rep.tokens_in if rep.tokens_in is not None else est_tokens(dumps(req.messages))
        tout = rep.tokens_out if rep.tokens_out is not None else est_tokens(text + json.dumps(calls))
        return LLMResponse(rep.content, parse_tool_calls(calls), req.tier, self.cfg.tier(req.tier).model, tin, tout, rep.cost,
                           "api", 0.0, rep.finish_reason or ("tool_calls" if calls else "stop"))


# ---- structured answers -------------------------------------------------------------------------------------------------------
@dataclass
class JsonResult:
    data: Any
    response: LLMResponse
    attempts: int
    escalated: bool


def parse_reply(text: str | None, schema: dict | None) -> tuple[Any, str | None]:
    """(data, None) when ``text`` is JSON that satisfies ``schema``; else (None, a short reason)."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        data = json.loads(t)
    except ValueError as e:
        return None, f"not valid JSON ({e})"
    errs = validate(data, schema) if schema else []
    return (data, None) if not errs else (None, "; ".join(errs[:3]))


async def settle_json(llm: LLMBase, messages: list[dict], first: LLMResponse | None, schema: dict, tier: str, *,
                      tools: list[dict] | None = None, schema_name: str = "answer", budget=None, agent: str = "main",
                      max_tokens: int | None = None) -> JsonResult:
    """Turn a reply into validated JSON. ``first`` is the reply already in hand (None = make the first call here).

    Same tier: one retry (the bad answer and the reason go back to the model). Then one escalation to
    ``cfg.escalation[tier]``, a fresh call with the original messages, which also gets one retry. Then ``InvalidJSON``."""
    kw = dict(schema=schema, schema_name=schema_name, budget=budget, agent=agent, max_tokens=max_tokens)
    chain = [tier] + ([llm.cfg.escalation[tier]] if tier in llm.cfg.escalation else [])
    resp, attempts, errors = first, 0, []
    for hop, t in enumerate(chain):
        if resp is None or hop > 0:
            resp = await llm.chat(messages, tier=t, tools=tools, purpose="initial" if hop == 0 else "escalated", **kw)
        convo = messages
        for retry in range(2):
            attempts += 1
            data, err = parse_reply(resp.content, schema)
            if err is None:
                return JsonResult(data, resp, attempts, hop > 0)
            errors.append(f"{t}: {err}")
            if retry == 0:
                convo = messages + [{"role": "assistant", "content": resp.content or ""},
                                    {"role": "user", "content": f"Your reply was invalid: {err}. Reply again with ONLY valid JSON "
                                                                "that matches the schema."}]
                resp = await llm.chat(convo, tier=t, purpose="retry_invalid_json", **kw)
    raise InvalidJSON("no valid JSON after retry and escalation: " + " | ".join(errors), errors)


async def chat_json(llm: LLMBase, messages: list[dict], schema: dict, tier: str, **kw) -> JsonResult:
    return await settle_json(llm, messages, None, schema, tier, **kw)
