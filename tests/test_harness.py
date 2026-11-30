"""Phase 12: the agent harness (harness/), with the mock client. No network, no real model.

One indexed repository is built once (the Phase 5 test repo + an `api/v1` package with FastAPI-style routes + docs) and shared by
the tool and loop tests; everything model-shaped is scripted with ``MockLLM``.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_changes as t5  # noqa: E402
import test_context as t8  # noqa: E402
from cards import MockAgent  # noqa: E402
from harness import (Budget, CallLog, Coverage, Harness, InvalidJSON, Issue, LLMError, LoopSpec, LoopState, MockLLM, ModelConfig,  # noqa: E402
                     GatewayClient, PromptParts, RepoContext, Reply, Role, Run, StopConfig, SubagentKind, Tool, ToolContext,
                     ToolRegistry, assemble, build_initial_context, chat_json, check_stop, json_reply, register_shared_tools,
                     render_status_header, settle_json)
from harness.llm import build_payload, ChatRequest  # noqa: E402
from harness.loop import ELIDED, elide_old_tool_results  # noqa: E402
from harness.schema import validate  # noqa: E402
from harness.shared_tools import SHARED_TOOL_NAMES  # noqa: E402
from harness.tools import obj  # noqa: E402
from harness.util import truncate_tokens  # noqa: E402
from harness.yamlmini import parse_yaml  # noqa: E402
from pipeline import PipelineConfig, run_index  # noqa: E402

TEST_MODELS = Path(__file__).resolve().parent / "fixtures" / "models_two_tier.yaml"
CFG = ModelConfig.load(TEST_MODELS)
ROLE = Role("tester", good_result="a correct answer", exploration="look at things", decision="pick the biggest", stop="when done")
ANSWER = {"type": "object", "properties": {"summary": {"type": "string"}, "n": {"type": "integer"}},
          "required": ["summary", "n"], "additionalProperties": False}

ORDERS = '''from fastapi import FastAPI

app = FastAPI()


@app.get("/orders/{order_id}")
def get_order(order_id):
    return {"id": order_id}


@app.post("/orders")
def create_order(body):
    return body
'''
USERS = '''from api.v1.orders import app


@app.get("/users")
def list_users():
    return []
'''
README = "# Demo shop\n\nA tiny shop used by the tests.\n\n## Install\n\nrun it\n\n## Usage\n\n### CLI\n\nsome text\n\n### API\n\nmore text\n"
FILES = {**t8.BASE, "api/__init__.py": "", "api/v1/__init__.py": "", "api/v1/orders.py": ORDERS, "api/v1/users.py": USERS,
         "README.md": README}

_S: dict = {}


def tearDownModule():
    if _S:
        _S["repo"].cleanup()
        shutil.rmtree(_S["tmp"], ignore_errors=True)


def setup_repo() -> dict:
    if not _S:
        r = t5.Repo()
        r.commit("base", FILES)
        r.git("checkout", "-q", "-b", "feature")
        r.commit("feature", t8.FEATURE)
        tmp = Path(tempfile.mkdtemp(prefix="harness-test-"))
        cap: dict = {}
        run_index(r.path, str(tmp / "out"), PipelineConfig(base="main", head="feature"), str(tmp / "cache"), agent=MockAgent(), capture=cap)
        _S.update(repo=r, tmp=tmp, ctx=RepoContext.from_capture(cap, r.path), cap=cap, n=0)
    return _S


def new_run() -> Run:
    s = setup_repo()
    s["n"] += 1
    return Run(s["tmp"] / "runs", f"r{s['n']}")


def make_harness(script=None, responder=None, budget=None, llm_cls=MockLLM, **kw) -> Harness:
    s = setup_repo()
    llm = llm_cls(script, responder=responder, cfg=CFG, **kw)
    return Harness(llm, s["ctx"], new_run(), budget=budget)


def run(coro):
    return asyncio.run(coro)


def tc(*calls) -> Reply:
    return Reply(tool_calls=tuple(calls))


def tool_ctx(state=None) -> ToolContext:
    s = setup_repo()
    return ToolContext(s["ctx"], state or LoopState("t", coverage=Coverage("folders", ["app", "py", "api"])), new_run(), "main")


async def call(name, args, state=None, registry=None, ctx_repo=None):
    reg = registry or register_shared_tools(ToolRegistry())
    ctx = tool_ctx(state)
    if ctx_repo is not None:
        ctx.repo = ctx_repo
    return await reg.call(name, args, ctx)


def confirmed_ctx() -> RepoContext:
    """The shared repo with one agent-confirmed trigger (list_users, an http route) and the reach recomputed from it."""
    from cards.run import Confirmed
    from reach import compute_reach, trigger_kinds
    base = setup_repo()["ctx"]
    bid = "api/v1/users.py::list_users"
    conf = {bid: Confirmed(bid, "http_route", "GET /users", 0.9, "root", {"file": "api/v1/users.py", "line": 5, "text": '@app.get("/users")'}, "agent")}
    reach = compute_reach(base.graph, trigger_kinds(base.facts, conf), base.facts.hubs.is_hub)
    return RepoContext(base.index, base.graph, base.facts, base.repo_path, reach, conf)


# ---------------------------------------------------------------------------------------------------------------------------
class Config(unittest.TestCase):
    def test_the_shipped_models_yaml_has_the_two_tiers_and_escalation(self):
        shipped = ModelConfig.load()
        self.assertEqual(set(shipped.tiers), {"cheap", "strong"})
        self.assertEqual(shipped.escalation, {"cheap": "strong"})

    def test_the_test_models_file_has_the_two_tiers_and_escalation(self):
        self.assertEqual(CFG.tier("cheap").model, "deepseek/deepseek-v4.1-flash")
        self.assertEqual(CFG.tier("strong").model, "anthropic/claude-opus-5.5")
        self.assertEqual(CFG.escalation, {"cheap": "strong"})
        self.assertTrue(CFG.tier("strong").cache_control)
        self.assertFalse(CFG.tier("cheap").cache_control)

    def test_environment_overrides_the_model(self):
        c = ModelConfig.load(env={"ASSOC_MODEL_STRONG": "x/other"})
        self.assertEqual(c.tier("strong").model, "x/other")
        self.assertEqual(c.tier("cheap").model, "deepseek/deepseek-v4.1-flash")

    def test_bad_config_is_rejected(self):
        with self.assertRaises(ValueError):
            CFG.tier("middle")
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (d / "m.yaml").write_text("tiers:\n  cheap:\n    model: a/b\nescalation:\n  cheap: nope\n")
        with self.assertRaises(ValueError):
            ModelConfig.load(d / "m.yaml")

    def test_yaml_subset(self):
        d = parse_yaml("a: 1  # c\nb:\n  c: x/y.z\n  d: 'q # r'\n  e: null\n  f: 1.5\n  g: true\nl:\n  - one\n  - 2\n")
        self.assertEqual(d, {"a": 1, "b": {"c": "x/y.z", "d": "q # r", "e": None, "f": 1.5, "g": True}, "l": ["one", 2]})
        for bad in ("a: [1, 2]\n", "a: 1\n   b: 2\n", "just a line\n"):
            with self.assertRaises(ValueError):
                parse_yaml(bad)


class Schema(unittest.TestCase):
    def test_validator(self):
        self.assertEqual(validate({"summary": "x", "n": 1}, ANSWER), [])
        self.assertIn("missing required 'n'", validate({"summary": "x"}, ANSWER)[0])
        self.assertIn("unexpected property", validate({"summary": "x", "n": 1, "z": 1}, ANSWER)[0])
        self.assertIn("expected integer", validate({"summary": "x", "n": True}, ANSWER)[0])
        self.assertIn("not one of", validate("c", {"type": "string", "enum": ["a", "b"]})[0])
        self.assertTrue(validate([1, "a"], {"type": "array", "items": {"type": "integer"}}))
        self.assertEqual(validate(None, {"anyOf": [{"type": "null"}, {"type": "string"}]}), [])


# ---------------------------------------------------------------------------------------------------------------------------
class Client(unittest.TestCase):
    def payload(self, **kw):
        return build_payload(CFG, ChatRequest([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], **kw))

    def test_tools_and_schema_use_the_standard_openai_fields(self):
        tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
        self.assertEqual(self.payload(tier="cheap", tools=tools)["tools"], tools)
        p = self.payload(tier="cheap", schema=ANSWER)
        self.assertNotIn("provider", p)                                              # nothing gateway-specific is sent
        self.assertEqual(p["response_format"]["type"], "json_schema")
        self.assertTrue(p["response_format"]["json_schema"]["strict"])
        self.assertEqual(self.payload(tier="cheap")["model"], "deepseek/deepseek-v4.1-flash")

    def test_only_the_basics_are_sent_as_api_parameters(self):
        for tier in ("cheap", "strong"):                                              # no temperature etc.: a model that does not take a
            self.assertEqual(set(self.payload(tier=tier)), {"model", "messages", "max_tokens"})   # a model that does not take a parameter would fail

    def test_cache_breakpoint_only_for_tiers_that_need_it(self):
        strong = self.payload(tier="strong")["messages"][0]
        self.assertEqual((strong["role"], strong["content"]), ("system", "s"))            # the gateway takes cache_control on the message
        self.assertEqual(strong["cache_control"], {"type": "ephemeral"})
        self.assertNotIn("cache_control", self.payload(tier="cheap")["messages"][0])
        self.assertNotIn("cache_control", self.payload(tier="strong")["messages"][1])

    def body(self, content="hi", tool_calls=None, cost=0.0123):
        return {"model": "m/x", "choices": [{"message": {"content": content, "tool_calls": tool_calls}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost}}

    def test_gateway_round_trip_logs_and_charges(self):
        seen = []
        tcalls = [{"id": "c1", "type": "function", "function": {"name": "grep", "arguments": '{"pattern": "x"}'}}]

        def transport(url, headers, payload, timeout):
            seen.append((url, headers, payload))
            return self.body(None, tcalls)
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        log, b = CallLog(d / "llm.jsonl", "r"), Budget(tokens=1000)
        client = GatewayClient(CFG, log, transport=transport)
        resp = run(client.chat([{"role": "system", "content": "s"}], tier="cheap", tools=[{"type": "function", "function": {"name": "grep"}}], budget=b, agent="main"))
        self.assertTrue(seen[0][0].endswith("/chat/completions"))
        self.assertEqual(resp.tool_calls[0].name, "grep")
        self.assertEqual(resp.tool_calls[0].arguments, {"pattern": "x"})
        self.assertEqual((resp.tokens_in, resp.tokens_out, resp.cost), (100, 20, 0.0123))
        self.assertEqual(b.used["tokens"], 120)
        self.assertAlmostEqual(b.used["cost"], 0.0123)
        rec = json.loads((d / "llm.jsonl").read_text().splitlines()[0])
        for k in ("tier", "model", "tokens_in", "tokens_out", "cost", "latency_s", "agent", "purpose", "prefix_sha", "ok", "tool_calls"):
            self.assertIn(k, rec)
        self.assertEqual((rec["tier"], rec["tokens_in"], rec["tokens_out"], rec["cost"], rec["tool_calls"]), ("cheap", 100, 20, 0.0123, ["grep"]))

    def test_cost_falls_back_to_price_then_unknown(self):
        cfg = ModelConfig.load(TEST_MODELS)
        cfg.tiers["cheap"] = type(cfg.tiers["cheap"])("cheap", "a/b", price_in_per_mtok=1.0, price_out_per_mtok=2.0)
        body = self.body()
        del body["usage"]["cost"]
        client = GatewayClient(cfg, transport=lambda *a: body)
        r = run(client.chat([{"role": "user", "content": "x"}], tier="cheap"))
        self.assertEqual((r.cost_source, round(r.cost, 9)), ("computed", round((100 * 1 + 20 * 2) / 1e6, 9)))
        r2 = run(GatewayClient(CFG, transport=lambda *a: body).chat([{"role": "user", "content": "x"}], tier="cheap"))
        self.assertEqual((r2.cost_source, r2.cost), ("unknown", 0.0))

    def test_http_retry_on_transient_errors_only(self):
        calls, sleeps = [], []

        def flaky(*a):
            calls.append(1)
            if len(calls) < 3:
                raise LLMError("HTTP 429: slow down")
            return self.body()
        c = GatewayClient(CFG, transport=flaky, sleep=sleeps.append)
        self.assertEqual(run(c.chat([{"role": "user", "content": "x"}], tier="cheap")).content, "hi")
        self.assertEqual((len(calls), len(sleeps)), (3, 2))
        calls.clear()

        def bad(*a):
            calls.append(1)
            raise LLMError("HTTP 400: bad request")
        c2 = GatewayClient(CFG, transport=bad, sleep=sleeps.append)
        with self.assertRaises(LLMError):
            run(c2.chat([{"role": "user", "content": "x"}], tier="cheap"))
        self.assertEqual(len(calls), 1)
        self.assertFalse(c2.log.records[-1]["ok"])                       # failed calls are logged too

    def test_a_402_is_not_retried(self):
        calls = []

        def broke(*a):
            calls.append(1)
            raise LLMError('HTTP 402: {"error":{"message":"No positive credit balance","code":"insufficient_funds"}}')
        with self.assertRaises(LLMError):
            run(GatewayClient(CFG, transport=broke, sleep=lambda s: None).chat([{"role": "user", "content": "x"}], tier="cheap"))
        self.assertEqual(len(calls), 1)

    def test_error_body_with_200_status_is_an_error(self):
        c = GatewayClient(CFG, transport=lambda *a: {"error": {"code": 400, "message": "nope"}}, sleep=lambda s: None)
        with self.assertRaises(LLMError):
            run(c.chat([{"role": "user", "content": "x"}], tier="cheap"))

    def test_missing_key_is_a_clear_error(self):
        import os
        old = os.environ.pop("AI_GATEWAY_API_KEY", None)
        cwd = os.getcwd()
        os.chdir(tempfile.gettempdir())
        try:
            with self.assertRaises(LLMError):
                GatewayClient(CFG)
        finally:
            os.chdir(cwd)
            if old:
                os.environ["AI_GATEWAY_API_KEY"] = old

    def test_bad_tool_arguments_are_kept_as_errors(self):
        llm = MockLLM([tc(("grep", "not json{"))], cfg=CFG)
        r = run(llm.chat([{"role": "user", "content": "x"}], tier="cheap"))
        self.assertIsNone(r.tool_calls[0].arguments)
        self.assertIn("not valid JSON", r.tool_calls[0].error)


class Structured(unittest.TestCase):
    MSG = [{"role": "user", "content": "go"}]

    def test_valid_json_first_time(self):
        llm = MockLLM([json_reply({"summary": "s", "n": 1})], cfg=CFG)
        r = run(chat_json(llm, self.MSG, ANSWER, "cheap"))
        self.assertEqual((r.data, r.attempts, r.escalated, len(llm.calls)), ({"summary": "s", "n": 1}, 1, False, 1))
        self.assertEqual(llm.calls[0].schema, ANSWER)

    def test_one_invalid_reply_is_retried_on_the_same_tier(self):
        llm = MockLLM(["nope", json_reply({"summary": "s", "n": 2})], cfg=CFG)
        r = run(chat_json(llm, self.MSG, ANSWER, "cheap"))
        self.assertEqual([c.tier for c in llm.calls], ["cheap", "cheap"])
        self.assertEqual((r.data["n"], r.escalated), (2, False))
        retry = llm.calls[1].messages
        self.assertEqual(retry[-2], {"role": "assistant", "content": "nope"})                 # the bad answer goes back with the reason
        self.assertIn("invalid", retry[-1]["content"])
        self.assertEqual([x["purpose"] for x in llm.log.records], ["initial", "retry_invalid_json"])

    def test_two_invalid_replies_escalate_cheap_to_strong(self):
        llm = MockLLM({"cheap": ["not json", json_reply({"summary": "s"})],                  # second one parses but fails the schema
                       "strong": [json_reply({"summary": "from strong", "n": 3})]}, cfg=CFG)
        r = run(chat_json(llm, self.MSG, ANSWER, "cheap"))
        self.assertEqual([c.tier for c in llm.calls], ["cheap", "cheap", "strong"])
        self.assertTrue(r.escalated)
        self.assertEqual(r.data["summary"], "from strong")
        self.assertEqual(llm.log.records[-1]["purpose"], "escalated")
        self.assertEqual(llm.calls[2].messages, self.MSG)                                     # strong starts from the original prompt

    def test_strong_gets_one_retry_then_it_gives_up(self):
        llm = MockLLM({"cheap": ["a", "b"], "strong": ["c", "d"]}, cfg=CFG)
        with self.assertRaises(InvalidJSON) as cm:
            run(chat_json(llm, self.MSG, ANSWER, "cheap"))
        self.assertEqual([c.tier for c in llm.calls], ["cheap", "cheap", "strong", "strong"])
        self.assertEqual(len(cm.exception.attempts), 4)

    def test_no_escalation_from_the_top_tier(self):
        llm = MockLLM({"strong": ["a", "b"]}, cfg=CFG)
        with self.assertRaises(InvalidJSON):
            run(chat_json(llm, self.MSG, ANSWER, "strong"))
        self.assertEqual(len(llm.calls), 2)

    def test_fenced_json_is_accepted(self):
        llm = MockLLM(['```json\n{"summary": "s", "n": 1}\n```'], cfg=CFG)
        self.assertEqual(run(chat_json(llm, self.MSG, ANSWER, "cheap")).data["n"], 1)

    def test_settle_json_uses_the_reply_in_hand(self):
        llm = MockLLM([json_reply({"summary": "s", "n": 1})], cfg=CFG)
        first = run(llm.chat(self.MSG, tier="cheap"))
        r = run(settle_json(llm, self.MSG, first, ANSWER, "cheap"))
        self.assertEqual((r.attempts, len(llm.calls)), (1, 1))

    def test_every_call_is_charged_to_the_budget(self):
        b = Budget()
        llm = MockLLM([Reply("x", tokens_in=10, tokens_out=5, cost=0.5), Reply("y", tokens_in=10, tokens_out=5, cost=0.5),
                       json_reply({"summary": "s", "n": 1}, tokens_in=10, tokens_out=5, cost=1.0)], cfg=CFG)
        run(chat_json(llm, self.MSG, ANSWER, "cheap", budget=b))
        self.assertEqual((b.used["tokens"], b.used["cost"]), (45, 2.0))


# ---------------------------------------------------------------------------------------------------------------------------
class Prompt(unittest.TestCase):
    def test_fixed_order_and_static_part_untouched(self):
        parts = PromptParts(ROLE, "CONTEXT-TEXT")
        conv = [{"role": "user", "content": "task"}]
        m1, m2 = assemble(parts, "budget 1%", conv), assemble(parts, "budget 99%", conv + [{"role": "assistant", "content": "x"}])
        self.assertEqual([m["role"] for m in m1], ["system", "user", "user"])
        self.assertEqual(m1[0], m2[0])
        s = m1[0]["content"]
        self.assertTrue(s.index("# Vocabulary") < s.index("# Role: tester") < s.index("# Initial context") < s.index("CONTEXT-TEXT"))
        self.assertTrue(s.index("A good result") < s.index("Exploration") < s.index("Decisions") < s.index("Stop when"))
        self.assertIn("STATUS", m1[1]["content"])
        self.assertIn("budget 1%", m1[1]["content"])
        self.assertEqual(m1[2], conv[0])
        self.assertNotIn("budget", s.split("# Initial context")[0].split("# Role")[1])         # nothing volatile in the prefix

    def test_prefix_is_byte_identical_across_the_calls_of_a_loop_and_header_changes(self):
        h = make_harness([tc(("add_question", {"text": "what is billing?", "est_blocks": 50})),
                          tc(("file_outline", {"path": "app/pricing.py"})),
                          tc(("set_hypothesis", {"scope": "app", "text": "pricing"})),
                          json_reply({"summary": "done", "n": 1})])
        spec = LoopSpec("prefix", ROLE, "survey the repo", final_schema=ANSWER, stop=StopConfig(no_change_steps=None, stop_when_idle=False))
        res = run(h.run_loop(spec))
        self.assertEqual(res.status, "final")
        calls = h.llm.calls
        self.assertEqual(len(calls), 4)
        self.assertEqual(len({c.messages[0]["content"] for c in calls}), 1)
        self.assertEqual(len({json.dumps(c.tools, sort_keys=True) for c in calls}), 1)
        self.assertEqual(len({r["prefix_sha"] for r in h.llm.log.records}), 1)
        headers = [c.messages[1]["content"] for c in calls]
        self.assertEqual(len(set(headers)), 4)                                                 # regenerated before every call
        self.assertIn("open Q: 0", headers[0])
        self.assertIn("open Q: 1 (~50 blocks) | top: Q1", headers[1])
        self.assertIn("(step 0)", headers[0])
        self.assertIn("(step 3)", headers[3])
        # the conversation grows after the header and keeps its order
        self.assertEqual(calls[3].messages[2]["content"], "survey the repo")
        self.assertEqual([m["role"] for m in calls[3].messages[2:]], ["user", "assistant", "tool", "assistant", "tool", "assistant", "tool"])

    def test_initial_context_is_deterministic_and_has_its_sections(self):
        ctx = setup_repo()["ctx"]
        a, b = build_initial_context(ctx), build_initial_context(ctx)
        self.assertEqual(a, b)
        for sec in ("## Repo stats", "## Folder tree", "## Entry points by kind", "## Docs", "## Glossary"):
            self.assertIn(sec, a)
        self.assertIn("unknown: 2 in 1 group -> /orders (2)", a)
        self.assertIn("README.md (~", a)
        self.assertIn("  v1/ -> ", a)                                                              # the largest folder is expanded

    def test_old_tool_results_are_elided_when_the_conversation_is_too_long(self):
        conv = [{"role": "user", "content": "t"}] + [m for i in range(6) for m in (
            {"role": "assistant", "content": None, "tool_calls": []}, {"role": "tool", "tool_call_id": str(i), "content": "x" * 400})]
        out = elide_old_tool_results(conv, 400, keep_recent=4)
        self.assertEqual(out[2]["content"], ELIDED)
        self.assertNotEqual(out[-1]["content"], ELIDED)
        self.assertEqual(conv[2]["content"], "x" * 400)                                        # the original is untouched
        self.assertIs(elide_old_tool_results(conv, None), conv)


# ---------------------------------------------------------------------------------------------------------------------------
class Registry(unittest.TestCase):
    def reg(self, **kw):
        r = ToolRegistry()
        r.register(Tool("echo", "echo it", obj({"text": {"type": "string"}}, ["text"]), lambda ctx, text: text * kw.get("rep", 1),
                        cost="medium", max_tokens=kw.get("cap", 50), more_hint="echo with less"))
        return r

    def test_spec_carries_schema_and_cost_hint(self):
        s = self.reg().specs()[0]["function"]
        self.assertEqual(s["name"], "echo")
        self.assertIn("[cost: medium]", s["description"])
        self.assertEqual(s["parameters"]["required"], ["text"])

    def test_results_are_truncated_with_a_note_saying_how_to_see_more(self):
        text = "\n".join(f"line {i}" for i in range(500))
        r = ToolRegistry([Tool("big", "d", obj(), lambda ctx: text, max_tokens=40, more_hint="narrow_it()")])
        res = run(r.call("big", {}, None))
        self.assertTrue(res.truncated)
        self.assertLessEqual(res.tokens, 40 + 40)
        self.assertIn("[truncated: showed", res.text)
        self.assertIn("use narrow_it() to see more", res.text)
        self.assertTrue(res.text.startswith("line 0\nline 1"))
        small = run(self.reg().call("echo", {"text": "hi"}, None))
        self.assertEqual((small.text, small.truncated), ("hi", False))

    def test_truncate_tokens_cuts_one_huge_line(self):
        t, cut = truncate_tokens("a" * 10_000, 20, "x")
        self.assertTrue(cut)
        self.assertLess(len(t), 400)

    def test_model_mistakes_come_back_as_error_results(self):
        r = self.reg()
        for name, args in (("nope", {}), ("echo", {}), ("echo", {"text": 5}), ("echo", {"text": "a", "extra": 1}), ("echo", "{bad json")):
            res = run(r.call(name, args, None))
            self.assertTrue(res.error, (name, args))
            self.assertTrue(res.text.startswith("error:"))
        boom = ToolRegistry([Tool("boom", "d", obj(), lambda ctx: 1 / 0)])
        self.assertIn("ZeroDivisionError", run(boom.call("boom", {}, None)).text)
        self.assertEqual(run(r.call("echo", '{"text": "ok"}', None)).text, "ok")                # arguments as a JSON string

    def test_async_and_inline_handlers_and_dict_results(self):
        async def a(ctx):
            return {"b": 1, "a": 2}
        r = ToolRegistry([Tool("a", "d", obj(), a), Tool("i", "d", obj(), lambda ctx: "inline", inline=True)])
        self.assertEqual(run(r.call("a", {}, None)).text, '{"a":2,"b":1}')
        self.assertEqual(run(r.call("i", {}, None)).text, "inline")

    def test_subset_duplicates_and_bad_cost(self):
        r = register_shared_tools(ToolRegistry())
        self.assertEqual(r.names, list(SHARED_TOOL_NAMES))
        self.assertEqual(r.subset(["grep", "note"]).names, ["grep", "note"])
        with self.assertRaises(ValueError):
            r.subset(["nope"])
        with self.assertRaises(ValueError):
            register_shared_tools(r)
        with self.assertRaises(ValueError):
            ToolRegistry().register(Tool("x", "d", obj(), lambda ctx: "", cost="free"))


# ---------------------------------------------------------------------------------------------------------------------------
class SharedTools(unittest.TestCase):
    def test_file_outline(self):
        res = run(call("file_outline", {"path": "app/pricing.py"})).text
        self.assertIn("app/pricing.py (python", res)
        self.assertRegex(res, r"L\d+-\d+ function total_price \[app/pricing.py::total_price\]( exported)?\s+def total_price\(items, cfg: Config\)")
        self.assertIn("file-level block: app/pricing.py::", res)
        routes = run(call("file_outline", {"path": "api/v1/orders.py"})).text
        self.assertIn("TRIGGER:likely/unknown", routes)
        self.assertIn("class", run(call("file_outline", {"path": "app/config.py"})).text)
        self.assertIn("Similar: app/pricing.py", run(call("file_outline", {"path": "app/pricin.py"})).text)
        self.assertIn("no indexed declarations", run(call("file_outline", {"path": "README.md"})).text)

    def test_file_outline_marks_coverage(self):
        st = LoopState("t", coverage=Coverage("folders", ["app", "py", "api"]))
        run(call("file_outline", {"path": "app/pricing.py"}, st))
        self.assertEqual(st.coverage.covered, {"app"})

    def test_get_block_has_code_and_facts(self):
        res = run(call("get_block", {"id": "app/pricing.py::total_price"})).text
        self.assertIn("id: app/pricing.py::total_price", res)
        self.assertIn("known callers: 4", res)
        self.assertRegex(res, r"\d+\| def total_price\(items, cfg: Config\):")
        route = run(call("get_block", {"id": "api/v1/orders.py::get_order"})).text
        self.assertIn('@app.get("/orders/{order_id}") (external)', route)
        self.assertIn("triggers: likely/unknown via decorator", route)
        self.assertNotIn("reach:", route)                                  # an untyped trigger does not start a BFS (Phase 10)
        typed = run(call("get_block", {"id": "api/v1/users.py::list_users"}, registry=None, ctx_repo=confirmed_ctx())).text
        self.assertIn("confirmed by agent: http_route (GET /users)", typed)
        self.assertIn("reach: 1 trigger(s), nearest 0 edge(s) away; kinds {'http_route': 1}", typed)
        bad = run(call("get_block", {"id": "app/pricing.py::total_pric"})).text
        self.assertIn("unknown block", bad)
        self.assertIn("Did you mean: app/pricing.py::total_price", bad)

    def test_neighbors(self):
        res = run(call("neighbors", {"id": "app/pricing.py::total_price"})).text
        lines = res.splitlines()
        self.assertIn("-> app/tax.py::tax_for", res)
        self.assertIn("<- app/cart.py::checkout", res)
        self.assertIn("strength=", lines[1])
        strengths = [float(x.split("strength=")[1].split()[0]) for x in lines[1:]]
        self.assertEqual(strengths, sorted(strengths, reverse=True))
        out = run(call("neighbors", {"id": "app/pricing.py::total_price", "direction": "out", "kinds": ["call"]})).text
        self.assertNotIn("<-", out)
        self.assertTrue(all(" call " in ln for ln in out.splitlines()[1:]))
        some = run(call("neighbors", {"id": "app/pricing.py::total_price", "limit": 1})).text
        self.assertIn("more edges not shown", some)
        self.assertIn("unknown block", run(call("neighbors", {"id": "nope::x"})).text)
        unk = run(call("neighbors", {"id": "app/pricing.py::total_price", "direction": "out"})).text
        self.assertIn("?mystery", unk)
        self.assertIn("external:requests", unk)

    def test_grep_is_capped_and_scoped(self):
        res = run(call("grep", {"pattern": "total_price"})).text
        self.assertIn("app/cart.py:", res)
        self.assertRegex(res.splitlines()[-1], r"\d+ matches in \d+ files")
        capped = run(call("grep", {"pattern": "def ", "max_results": 3})).text
        self.assertEqual(len(capped.splitlines()), 4)
        self.assertIn("narrow the scope", capped)
        scoped = run(call("grep", {"pattern": "total_price", "scope": "app/cart.py"})).text
        self.assertEqual({ln.split(":")[0] for ln in scoped.splitlines()[:-1]}, {"app/cart.py"})
        glob = run(call("grep", {"pattern": "def ", "scope": "api/**/*.py"})).text
        self.assertTrue(all(ln.startswith("api/") for ln in glob.splitlines()[:-1]))
        self.assertIn("no matches", run(call("grep", {"pattern": "zzzqqq"})).text)
        self.assertIn("invalid regex", run(call("grep", {"pattern": "("})).text)
        self.assertIn("no files match scope", run(call("grep", {"pattern": "x", "scope": "nope/"})).text)
        self.assertGreater(len(run(call("grep", {"pattern": "TOTAL_PRICE", "ignore_case": True})).text.splitlines()), 1)

    def test_read_doc_lists_outlines_and_sections(self):
        self.assertIn("README.md", run(call("read_doc", {})).text)
        out = run(call("read_doc", {"path": "README.md"})).text
        self.assertIn("Install", out)
        self.assertRegex(out, r"L\d+ Demo shop")
        sec = run(call("read_doc", {"path": "README.md", "section": "install"})).text
        self.assertIn("run it", sec)
        self.assertNotIn("Usage", sec)
        usage = run(call("read_doc", {"path": "README.md", "section": "Usage"})).text
        self.assertIn("some text", usage)
        self.assertIn("more text", usage)                                    # nested sections belong to the section's range
        self.assertIn("no section matching", run(call("read_doc", {"path": "README.md", "section": "zzz"})).text)
        self.assertIn("no such file", run(call("read_doc", {"path": "READ.md"})).text)

    def test_read_doc_ambiguous_section(self):
        res = run(call("read_doc", {"path": "README.md", "section": "a"})).text                   # "Demo shop", "Usage", "API", ... all contain "a"
        self.assertTrue(res.startswith("error:"))
        self.assertIn("sections match", res)

    def test_list_entry_points_groups_by_kind_then_prefix(self):
        res = run(call("list_entry_points", {})).text
        self.assertIn("unknown: 2", res)                                      # decorator triggers not yet typed by the agent
        self.assertIn("/orders: 2", res)
        conf = run(call("list_entry_points", {}, ctx_repo=confirmed_ctx())).text
        self.assertIn("http_route: 1", conf)
        self.assertIn("/users: 1", conf)
        self.assertIn("[confirmed] api/v1/users.py::list_users  GET /users", run(call("list_entry_points", {"kind": "http_route", "prefix": "/users"}, ctx_repo=confirmed_ctx())).text)
        one = run(call("list_entry_points", {"kind": "unknown", "prefix": "/orders"})).text
        self.assertIn("api/v1/orders.py::get_order", one)
        self.assertIn("api/v1/orders.py::create_order", one)
        self.assertNotIn("list_users", one)
        self.assertIn("no entry points of kind cli", run(call("list_entry_points", {"kind": "cli"})).text)
        self.assertNotIn("orphan", res)                                       # root candidates are not entry points yet

    def test_expand_folder_stub(self):
        res = run(call("expand_folder", {"path": "api"})).text
        self.assertIn("STUB", res)
        self.assertRegex(res, r"v1/ \(\d+ files, \d+ blocks\)")
        top = run(call("expand_folder", {"path": ""})).text
        self.assertRegex(top, r"app/ \(\d+ files, \d+ blocks\) \[")
        self.assertIn("no such folder", run(call("expand_folder", {"path": "nope"})).text)
        st = LoopState("t", coverage=Coverage("folders", ["api", "app"]))
        run(call("expand_folder", {"path": "api/v1"}, st))
        self.assertEqual(st.coverage.covered, {"api"})

    def test_notes_tools_write_state_and_notes_md(self):
        st = LoopState("t")
        ctx = tool_ctx(st)
        reg = register_shared_tools(ToolRegistry())
        st.step = 2
        self.assertEqual(run(reg.call("set_hypothesis", {"scope": "app", "text": "pricing and carts"}, ctx)).text, "recorded hypothesis for app")
        self.assertEqual(run(reg.call("add_question", {"text": "what is py/?", "est_blocks": 120}, ctx)).text, "added Q1 (~120 blocks)")
        run(reg.call("add_question", {"text": "and ts/?", "est_blocks": 30}, ctx))
        run(reg.call("note", {"text": "remember this"}, ctx))
        self.assertEqual(run(reg.call("resolve_question", {"question_id": "Q2", "answer": "a service"}, ctx)).text, "Q2 answered")
        self.assertIn("no question", run(reg.call("resolve_question", {"question_id": "Q9"}, ctx)).text)
        self.assertEqual(st.hypotheses, {"app": "pricing and carts"})
        self.assertEqual([q.id for q in st.open_questions()], ["Q1"])
        self.assertEqual(st.notes, ["remember this"])
        md = ctx.run.notes_path.read_text()
        for frag in ("## [main step 2] hypothesis: app", "pricing and carts", "## [main step 2] question Q1 (~120 blocks)", "what is py/?",
                     "## [main step 2] note", "remember this", "answer to Q2", "=> a service"):
            self.assertIn(frag, md)

    def test_expand_issue(self):
        st = LoopState("t")
        st.set_issues([Issue("I1", "unmapped blocks in jobs/", 12.5, "jobs/a.py::x has no rule\njobs/b.py::y has no rule")])
        res = run(call("expand_issue", {"issue_id": "I1"}, st)).text
        self.assertIn("severity 12.5", res)
        self.assertIn("jobs/b.py::y has no rule", res)
        self.assertIn("no issue 'I9'. Open issues: I1", run(call("expand_issue", {"issue_id": "I9"}, st)).text)

    def test_every_shared_tool_has_a_schema_and_cost(self):
        for s in register_shared_tools(ToolRegistry()).specs():
            f = s["function"]
            self.assertEqual(f["parameters"]["type"], "object")
            self.assertRegex(f["description"], r"\[cost: (low|medium|high)\]$")


# ---------------------------------------------------------------------------------------------------------------------------
class StatusAndState(unittest.TestCase):
    def test_header_format_from_the_spec(self):
        b = Budget(tokens=1000, steps=30)
        b.charge(tokens=610, steps=8)
        st = LoopState("c", "A", b, Coverage("folders", [f"f{i}" for i in range(12)]))
        for i in range(7):
            st.coverage.covered.add(f"f{i}")
        st.add_question("a", 100)
        st.add_question("b", 300)
        st.add_question("c", 120)
        self.assertEqual(render_status_header(st),
                         "budget 61% (step 8/30) | Phase A | coverage 7/12 folders (missing: f7, f8, f9, +2 more) | open Q: 3 (~520 blocks) | top: Q2")

    def test_header_for_phase_b(self):
        st = LoopState("c", "B", Budget(cost=1.0))
        st.budget.charge(cost=0.4, steps=12)
        st.set_issues([Issue(f"I{i}", "x", sev) for i, sev in enumerate([18, 3, 5, 1, 2, 4, 6])])
        st.abstraction = "shared 22% of x"
        self.assertEqual(render_status_header(st), "budget 40% (step 12) | Phase B | open Q: 0 | issues: 7 open, top severity 18 | abstraction: shared 22% of x")

    def test_header_updates_with_state(self):
        st = LoopState("c", coverage=Coverage("folders", ["a", "b"]))
        h0 = render_status_header(st)
        st.coverage.touch("a/x.py")
        q = st.add_question("q", 40)
        h1 = render_status_header(st)
        st.resolve_question(q.id, "done")
        h2 = render_status_header(st)
        self.assertEqual(len({h0, h1, h2}), 3)
        self.assertIn("coverage 1/2 folders (missing: b)", h1)
        self.assertIn("open Q: 1 (~40 blocks) | top: Q1", h1)
        self.assertIn("open Q: 0", h2)

    def test_budget_children_are_clipped_and_charge_the_parent(self):
        p = Budget(tokens=1000, cost=1.0, steps=10)
        p.charge(tokens=400)
        c = p.child(tokens=5000, steps=3)
        self.assertEqual((c.limit["tokens"], c.limit["steps"], c.limit["cost"]), (600, 3, 1.0))
        c.charge(tokens=250, cost=0.1, steps=1)
        self.assertEqual((p.used["tokens"], p.used["steps"]), (650, 1))
        self.assertEqual(c.remaining("tokens"), 350)
        g = c.child(tokens=10_000)
        self.assertEqual(g.limit["tokens"], 350)
        p.charge(tokens=350)
        self.assertEqual(c.exhausted(), "tokens")                          # the parent running dry stops the child
        self.assertIsNone(Budget().exhausted())
        self.assertEqual(Budget().fraction(), 0.0)

    def test_fingerprint_ignores_budget_and_step_but_sees_state(self):
        st = LoopState("c")
        f0 = st.fingerprint()
        st.budget.charge(tokens=5, steps=1)
        st.step = 4
        self.assertEqual(st.fingerprint(), f0)
        st.add_note("x")
        self.assertNotEqual(st.fingerprint(), f0)

    def test_stop_conditions(self):
        cfg = StopConfig()
        self.assertIsNone(check_stop(LoopState("c"), cfg))                         # nothing raised yet: not idle, keep going
        st = LoopState("c", budget=Budget(steps=2))
        st.budget.charge(steps=2)
        self.assertEqual(check_stop(st, cfg), "budget:steps")
        st = LoopState("c")
        q = st.add_question("q", 10)
        self.assertIsNone(check_stop(st, cfg))
        st.resolve_question(q.id)
        self.assertEqual(check_stop(st, cfg), "idle")
        self.assertIsNone(check_stop(st, StopConfig(stop_when_idle=False, no_change_steps=None)))
        st.set_issues([Issue("I1", "x", 3.0)])
        self.assertIsNone(check_stop(st, cfg))                                     # an open issue above the threshold
        self.assertEqual(check_stop(st, StopConfig(issue_threshold=5)), "idle")    # ... but not above a higher threshold
        st = LoopState("c")
        for _ in range(3):
            st.end_step()
        self.assertEqual(st.unchanged_steps, 2)                                    # first end_step is a change from "nothing"
        st.end_step()
        self.assertEqual(check_stop(st, StopConfig()), "no_change")
        self.assertIsNone(check_stop(st, StopConfig(no_change_steps=None)))


# ---------------------------------------------------------------------------------------------------------------------------
class Loop(unittest.TestCase):
    def spec(self, **kw):
        return LoopSpec("loop", ROLE, "survey", final_schema=ANSWER, **kw)

    def test_a_scripted_survey_end_to_end(self):
        h = make_harness([
            tc(("expand_folder", {"path": "app"}), ("add_question", {"text": "who calls tax_for?", "est_blocks": 40})),
            tc(("neighbors", {"id": "app/tax.py::tax_for", "direction": "in"}), ("resolve_question", {"question_id": "Q1", "answer": "total_price"})),
            tc(("set_hypothesis", {"scope": "app", "text": "pricing component"})),
            json_reply({"summary": "app is pricing", "n": 3})])
        state = LoopState("loop", budget=h.budget.child(), coverage=Coverage("folders", ["app", "py"]))
        res = run(h.run_loop(self.spec(stop=StopConfig(stop_when_idle=False)), state))
        self.assertEqual((res.status, res.result, res.steps), ("final", {"summary": "app is pricing", "n": 3}, 4))
        self.assertEqual(state.hypotheses, {"app": "pricing component"})
        self.assertEqual(state.coverage.covered, {"app"})
        self.assertEqual([q.status for q in state.questions.values()], ["answered"])
        roles = [m["role"] for m in res.messages]
        self.assertEqual(roles, ["user", "assistant", "tool", "tool", "assistant", "tool", "tool", "assistant", "tool", "assistant"])
        self.assertTrue(any(m["role"] == "tool" and "<- app/pricing.py::total_price" in m["content"] for m in res.messages))   # neighbors(tax_for, in)
        notes = h.run.notes_path.read_text()
        self.assertIn("who calls tax_for?", notes)
        self.assertIn("pricing component", notes)
        log = [json.loads(x) for x in h.run.llm_log.read_text().splitlines()]
        self.assertEqual(len(log), 4)
        self.assertEqual({x["agent"] for x in log}, {"main"})
        self.assertTrue(all(x["tier"] == "cheap" and x["model"] == "deepseek/deepseek-v4.1-flash" for x in log))
        self.assertEqual(log[0]["tool_calls"], ["expand_folder", "add_question"])
        self.assertEqual(h.budget.used["steps"], 4)                              # every model call is a step
        self.assertEqual(h.budget.used["tokens"], sum(x["tokens_in"] + x["tokens_out"] for x in log))

    def test_every_call_sends_tools_and_the_schema(self):
        h = make_harness([json_reply({"summary": "x", "n": 1})])
        run(h.run_loop(self.spec()))
        c = h.llm.calls[0]
        self.assertEqual([t["function"]["name"] for t in c.tools], list(h.registry.names))
        self.assertEqual(c.schema, ANSWER)
        p = build_payload(CFG, c)
        self.assertEqual(p["tools"], c.tools)
        self.assertEqual(p["response_format"]["json_schema"]["schema"], ANSWER)

    def test_bad_tool_calls_become_error_results_and_the_loop_goes_on(self):
        h = make_harness([tc(("get_block", "{broken"), ("nope", {}), ("get_block", {"id": "x"})), json_reply({"summary": "ok", "n": 0})])
        res = run(h.run_loop(self.spec()))
        tools = [m["content"] for m in res.messages if m["role"] == "tool"]
        self.assertEqual(len(tools), 3)
        self.assertIn("not valid JSON", tools[0])
        self.assertIn("no tool named 'nope'", tools[1])
        self.assertIn("unknown block", tools[2])
        self.assertEqual(res.status, "final")

    def test_too_many_parallel_tool_calls_still_get_one_result_each(self):
        h = make_harness([tc(*[("note", {"text": f"n{i}"}) for i in range(5)]), json_reply({"summary": "ok", "n": 0})])
        res = run(h.run_loop(self.spec(max_tool_calls_per_step=2, stop=StopConfig(stop_when_idle=False))))
        tools = [m["content"] for m in res.messages if m["role"] == "tool"]
        self.assertEqual(len(tools), 5)
        self.assertEqual(tools[:2], ["noted", "noted"])
        self.assertTrue(all("at most 2 tool calls" in t for t in tools[2:]))

    def test_invalid_final_answer_is_retried_then_escalated_inside_the_loop(self):
        h = make_harness({"cheap": ["not json", "still not"], "strong": [json_reply({"summary": "strong", "n": 9})]})
        res = run(h.run_loop(self.spec()))
        self.assertEqual((res.status, res.result["n"], res.escalated), ("final", 9, True))
        self.assertEqual([c.tier for c in h.llm.calls], ["cheap", "cheap", "strong"])
        self.assertEqual([x["tier"] for x in h.llm.log.records], ["cheap", "cheap", "strong"])

    def test_unrecoverable_final_answer_is_an_error_status(self):
        h = make_harness({"cheap": ["a", "b"], "strong": ["c", "d"]})
        res = run(h.run_loop(self.spec()))
        self.assertEqual(res.status, "error")
        self.assertIn("no valid JSON", res.error)

    def test_a_failing_client_is_an_error_status(self):
        h = make_harness([LLMError("HTTP 500: down")])
        res = run(h.run_loop(self.spec()))
        self.assertEqual((res.status, res.result), ("error", None))
        self.assertIn("HTTP 500", res.error)

    def test_budget_of_steps_stops_the_loop(self):
        h = make_harness(responder=lambda req: tc(("grep", {"pattern": "def "})), budget=Budget(steps=3))
        res = run(h.run_loop(self.spec()))
        self.assertEqual(res.status, "budget:steps")
        self.assertEqual(len(h.llm.calls), 3)

    def test_budget_of_tokens_stops_the_loop(self):
        # the prompt is ~1100 tokens; each scripted call costs 1000. After two calls 1000 tokens are left: not enough for the next prompt
        h = make_harness(responder=lambda req: Reply(tool_calls=(("note", {"text": "x"}),), tokens_in=900, tokens_out=100), budget=Budget(tokens=3000))
        res = run(h.run_loop(self.spec(stop=StopConfig(no_change_steps=None))))
        self.assertEqual((res.status, len(h.llm.calls), h.budget.used["tokens"]), ("budget:tokens", 2, 2000))

    def test_a_call_that_overshoots_the_budget_ends_the_loop_afterwards(self):
        h = make_harness(responder=lambda req: Reply(tool_calls=(("note", {"text": "x"}),), tokens_in=1900, tokens_out=100), budget=Budget(tokens=1500))
        res = run(h.run_loop(self.spec(stop=StopConfig(no_change_steps=None))))
        self.assertEqual((res.status, len(h.llm.calls), h.budget.used["tokens"]), ("budget:tokens", 1, 2000))

    def test_dollar_budget_stops_the_loop(self):
        h = make_harness(responder=lambda req: Reply(tool_calls=(("note", {"text": "x"}),), cost=0.4), budget=Budget(cost=1.0))
        res = run(h.run_loop(self.spec(stop=StopConfig(no_change_steps=None))))
        self.assertEqual((res.status, len(h.llm.calls)), ("budget:cost", 3))
        self.assertAlmostEqual(h.budget.used["cost"], 1.2)

    def test_a_prompt_that_cannot_fit_the_remaining_tokens_is_not_sent(self):
        h = make_harness([json_reply({"summary": "x", "n": 1})], budget=Budget(tokens=50))
        res = run(h.run_loop(self.spec()))
        self.assertEqual((res.status, len(h.llm.calls)), ("budget:tokens", 0))

    def test_idle_stop_after_everything_raised_is_resolved(self):
        h = make_harness([tc(("add_question", {"text": "q", "est_blocks": 5})), tc(("resolve_question", {"question_id": "Q1", "answer": "a"})),
                          json_reply({"summary": "never reached", "n": 0})])
        res = run(h.run_loop(self.spec()))
        self.assertEqual((res.status, len(h.llm.calls)), ("idle", 2))

    def test_no_state_change_for_n_steps_stops_the_loop(self):
        h = make_harness(responder=lambda req: tc(("grep", {"pattern": "zzzqqq"})))
        res = run(h.run_loop(self.spec(stop=StopConfig(no_change_steps=3))))
        self.assertEqual(res.status, "no_change")
        self.assertEqual(len(h.llm.calls), 4)                                      # step 1 changes nothing from "nothing"; then 3 unchanged
        h2 = make_harness(responder=lambda req: tc(("grep", {"pattern": "zzzqqq"})))
        res2 = run(h2.run_loop(self.spec(stop=StopConfig(no_change_steps=1))))
        self.assertEqual((res2.status, len(h2.llm.calls)), ("no_change", 2))

    def test_render_function_is_per_loop(self):
        h = make_harness([json_reply({"summary": "x", "n": 1})])
        run(h.run_loop(self.spec(render=lambda st: f"custom header for {st.name}")))
        self.assertIn("custom header for loop", h.llm.calls[0].messages[1]["content"])

    def test_tools_can_be_restricted_per_loop(self):
        h = make_harness([tc(("grep", {"pattern": "x"})), json_reply({"summary": "x", "n": 1})])
        res = run(h.run_loop(self.spec(tools=("note",))))
        self.assertEqual([t["function"]["name"] for t in h.llm.calls[0].tools], ["note"])
        self.assertIn("no tool named 'grep'", [m["content"] for m in res.messages if m["role"] == "tool"][0])

    def test_without_a_final_schema_the_reply_is_the_answer(self):
        h = make_harness(["all done"])
        res = run(h.run_loop(LoopSpec("free", ROLE, "go")))
        self.assertEqual((res.status, res.final_text, res.result), ("final", "all done", None))
        self.assertIsNone(h.llm.calls[0].schema)
        self.assertNotIn("response_format", build_payload(CFG, ChatRequest(h.llm.calls[0].messages, "cheap")))


# ---------------------------------------------------------------------------------------------------------------------------
EXPLORE_RESULT = {"summary": "area explored", "hypotheses": [{"scope": "app", "text": "pricing"}],
                  "new_questions": [{"text": "what is ts?", "est_blocks": 20}], "evidence_blocks": ["app/pricing.py::total_price"]}


class SlowMock(MockLLM):
    """A mock whose calls take time and which records how many were in flight at once."""

    in_flight = 0
    peak = 0

    async def _complete(self, req):
        type(self).in_flight += 1
        type(self).peak = max(type(self).peak, type(self).in_flight)
        try:
            await asyncio.sleep(0.05)
            return await super()._complete(req)
        finally:
            type(self).in_flight -= 1


def sub_responder(req):
    """Subagent replies keyed by what the subagent was asked: one note, then the final answer."""
    task = next(m["content"] for m in req.messages if m["role"] == "user" and not m["content"].startswith("STATUS"))
    done = any(m["role"] == "tool" for m in req.messages)
    if not done:
        return tc(("note", {"text": f"looking at {task}"}))
    return json_reply({**EXPLORE_RESULT, "summary": f"explored {task}"})


class Subagents(unittest.TestCase):
    def test_a_subagent_runs_a_child_loop_and_returns_a_structured_result(self):
        h = make_harness(responder=sub_responder)
        res = run(h.run_subagent("explore_area", "the app folder", {"tokens": 100_000, "steps": 6}))
        self.assertEqual((res["status"], res["kind"], res["agent"]), ("ok", "explore_area", "explore_area#1"))
        self.assertEqual(res["result"]["summary"], "explored the app folder")
        self.assertEqual(res["steps"], 2)
        self.assertEqual(res["notes"], ["looking at the app folder"])
        self.assertEqual(res["usage"]["limit"]["steps"], 6)
        self.assertEqual(res["usage"]["used"]["steps"], 2)
        self.assertEqual({r["agent"] for r in h.llm.log.records}, {"explore_area#1"})
        self.assertIn("Role: explore_area", h.llm.calls[0].messages[0]["content"])
        self.assertIn("explore_area#1 step", h.run.notes_path.read_text())

    def test_the_subagent_only_gets_its_kinds_tools(self):
        h = make_harness(responder=sub_responder)
        run(h.run_subagent("investigate_issue", "I1"))
        names = [t["function"]["name"] for t in h.llm.calls[0].tools]
        self.assertEqual(names, list(h.kinds["investigate_issue"].tools))
        self.assertNotIn("explore_area", names)
        self.assertNotIn("add_question", names)
        with self.assertRaises(ValueError):
            SubagentKind("bad", ROLE, ("grep", "explore_area"), ANSWER)
        with self.assertRaises(ValueError):
            run(h.run_subagent("nope", "x"))

    def test_subagent_budget_is_enforced(self):
        h = make_harness(responder=lambda req: Reply(tool_calls=(("note", {"text": "x"}),), tokens_in=900, tokens_out=100))
        res = run(h.run_subagent("explore_area", "t", {"tokens": 3000}))
        self.assertEqual(res["status"], "budget:tokens")
        self.assertEqual(len(h.llm.calls), 2)                                      # 1000 + 1000; the next prompt (~1300) no longer fits
        self.assertEqual(res["usage"]["used"]["tokens"], 2000)
        self.assertIsNone(res["result"])
        self.assertEqual(len(res["notes"]), 2)                                     # what it had gathered is returned

    def test_subagent_step_budget_is_enforced(self):
        h = make_harness(responder=lambda req: tc(("grep", {"pattern": "def "})))
        res = run(h.run_subagent("explore_area", "t", {"steps": 2}))
        self.assertEqual((res["status"], len(h.llm.calls)), ("budget:steps", 2))

    def test_child_spend_is_charged_to_the_parent_and_cannot_exceed_what_is_left(self):
        parent = Budget(tokens=5000)
        h = make_harness(responder=lambda req: Reply(tool_calls=(("note", {"text": "x"}),), tokens_in=900, tokens_out=100), budget=parent)
        parent.charge(tokens=500)
        res = run(h.run_subagent("explore_area", "t", {"tokens": 50_000}))
        self.assertEqual(res["usage"]["limit"]["tokens"], 4500)                    # clipped to the parent's remainder
        self.assertEqual(res["status"], "budget:tokens")
        self.assertEqual(res["usage"]["used"]["tokens"], 3000)
        self.assertEqual(parent.used["tokens"], 3500)
        self.assertLessEqual(parent.used["tokens"], 5000)
        calls_before = len(h.llm.calls)
        res2 = run(h.run_subagent("explore_area", "t", {"tokens": 50_000}))        # the parent has 1500 left: clipped to that, which buys one more call
        self.assertEqual((res2["status"], res2["usage"]["limit"]["tokens"], len(h.llm.calls) - calls_before), ("budget:tokens", 1500, 1))
        self.assertEqual(parent.used["tokens"], 4500)

    def test_a_subagent_that_fails_does_not_raise(self):
        h = make_harness([LLMError("HTTP 500: down")])
        res = run(h.run_subagent("explore_area", "t"))
        self.assertEqual(res["status"], "error")
        self.assertIn("HTTP 500", res["error"])

    def test_parallel_subagents_all_complete_and_overlap(self):
        SlowMock.in_flight = SlowMock.peak = 0
        h = make_harness(responder=sub_responder, llm_cls=SlowMock, max_parallel=4)
        jobs = [{"kind": "explore_area", "task": f"area {i}", "budget": {"tokens": 100_000, "steps": 5}} for i in range(4)]
        t0 = time.perf_counter()
        results = run(h.run_subagents(jobs))
        elapsed = time.perf_counter() - t0
        self.assertEqual([r["status"] for r in results], ["ok"] * 4)
        self.assertEqual([r["result"]["summary"] for r in results], [f"explored area {i}" for i in range(4)])     # job order
        self.assertEqual(len({r["agent"] for r in results}), 4)
        self.assertGreater(SlowMock.peak, 1)
        self.assertLess(elapsed, 4 * 2 * 0.05)                                    # serial would be 8 calls x 0.05s
        self.assertEqual(len(h.llm.calls), 8)
        self.assertEqual(h.budget.used["tokens"], sum(r["usage"]["used"]["tokens"] for r in results))

    def test_parallelism_is_capped_by_the_client(self):
        SlowMock.in_flight = SlowMock.peak = 0
        h = make_harness(responder=sub_responder, llm_cls=SlowMock, max_parallel=2)
        results = run(h.run_subagents([{"kind": "explore_area", "task": f"a{i}"} for i in range(5)]))
        self.assertEqual([r["status"] for r in results], ["ok"] * 5)
        self.assertEqual(SlowMock.peak, 2)

    def test_the_parent_starts_subagents_through_tools_in_parallel(self):
        SlowMock.in_flight = SlowMock.peak = 0

        def responder(req):
            sys_text = req.messages[0]["content"]
            if "Role: explore_area" in sys_text:
                return sub_responder(req)
            if any(m["role"] == "tool" for m in req.messages):
                return json_reply({"summary": "parent done", "n": 2})
            return tc(("explore_area", {"question": "billing", "max_steps": 4}), ("explore_area", {"question": "jobs"}))
        h = make_harness(responder=responder, llm_cls=SlowMock)
        res = run(h.run_loop(LoopSpec("parent", ROLE, "survey", final_schema=ANSWER)))
        self.assertEqual(res.status, "final")
        tool_msgs = [json.loads(m["content"]) for m in res.messages if m["role"] == "tool"]
        self.assertEqual([m["status"] for m in tool_msgs], ["ok", "ok"])
        self.assertEqual([m["result"]["summary"] for m in tool_msgs], ["explored billing", "explored jobs"])
        self.assertEqual(SlowMock.peak, 2)                                         # both subagents were in flight together
        self.assertEqual(tool_msgs[0]["usage"]["limit"]["steps"], 4)
        self.assertEqual({r["agent"] for r in h.llm.log.records}, {"main", "explore_area#1", "explore_area#2"})
        self.assertEqual(h.budget.used["tokens"], sum(r["tokens_in"] + r["tokens_out"] for r in h.llm.log.records))   # children charge the root

    def test_register_a_new_kind(self):
        h = make_harness(responder=lambda req: json_reply({"summary": "row", "n": 1}))
        h.register_kind(SubagentKind("assign_rows", ROLE, ("get_block", "neighbors"), ANSWER, tier="strong"))
        res = run(h.run_subagent("assign_rows", "group these"))
        self.assertEqual((res["status"], res["result"]["n"]), ("ok", 1))
        self.assertEqual(h.llm.calls[0].tier, "strong")
        self.assertEqual(h.llm.log.records[0]["model"], "anthropic/claude-opus-5.5")


class Integration(unittest.TestCase):
    def test_repo_context_from_the_pipeline_run(self):
        ctx = setup_repo()["ctx"]
        self.assertIn("app/pricing.py::total_price", ctx.blocks)
        self.assertIsNotNone(ctx.reach)
        self.assertEqual({e.kind for e in ctx.entries}, {"unknown"})
        self.assertEqual(sorted({e.group for e in ctx.entries}), ["/orders"])
        self.assertEqual(sorted({e.group for e in confirmed_ctx().entries}), ["/orders", "/users"])
        self.assertEqual(ctx.ancestors("a/b/c.py"), ["", "a", "a/b"])
        self.assertEqual(ctx.children("api")[0], ["api/v1"])

    def test_tool_use_does_not_break_a_run_with_a_real_registry_and_parallel_tool_calls(self):
        h = make_harness([tc(("file_outline", {"path": "app/pricing.py"}), ("grep", {"pattern": "tax_for"}),
                             ("list_entry_points", {}), ("read_doc", {"path": "README.md", "section": "Usage"})),
                          json_reply({"summary": "ok", "n": 4})])
        res = run(h.run_loop(LoopSpec("t", ROLE, "go", final_schema=ANSWER)))
        tools = [m["content"] for m in res.messages if m["role"] == "tool"]
        self.assertEqual(len(tools), 4)
        self.assertFalse(any(t.startswith("error:") for t in tools))


if __name__ == "__main__":
    unittest.main()
