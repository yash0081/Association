"""Phase 12: the agent harness both loops (column finding, row finding) are built on.

    llm.py          Vercel AI Gateway client, tiers from config/models.yaml, structured outputs, retry + escalation, call log, mock
    prompt.py       fixed-order prompt assembly (static prefix, then the status header, then the conversation)
    tools.py        tool registry: schema, handler, cost hint, per-tool truncation
    shared_tools.py file_outline, get_block, neighbors, grep, read_doc, list_entry_points, expand_folder, notes, expand_issue
    state.py        run directory, budgets, loop state, status header, stop conditions
    repo.py         what the tools read (RepoContext)
    initial_context.py  Phase 13: the model-free initial context (folder tree, entry points, docs, glossary, stats)
    words.py        identifier splitting, stopwords, language keywords
    subagents.py    subagent kinds and the tools that start them
    loop.py         Harness: run_loop, run_subagent, run_subagents
"""
from .llm import (CallLog, InvalidJSON, LLMError, MockLLM, ModelConfig, GatewayClient, Reply, ScopedLLM, chat_json, json_reply,
                  settle_json)
from .loop import Harness, LoopResult, LoopSpec
from .prompt import BASE_PROMPT, PromptParts, Role, assemble
from .initial_context import InitialContext, InitialContextConfig, build_initial_context, write_initial_context
from .repo import RepoContext
from .shared_tools import SHARED_TOOL_NAMES, register_shared_tools
from .state import Budget, Coverage, Issue, LoopState, Run, StopConfig, check_stop, render_status_header
from .subagents import SubagentKind, register_subagent_tools
from .tools import Tool, ToolContext, ToolRegistry

__all__ = ["Harness", "LoopSpec", "LoopResult", "MockLLM", "Reply", "json_reply", "GatewayClient", "ModelConfig", "CallLog", "ScopedLLM",
           "InvalidJSON", "LLMError", "chat_json", "settle_json", "PromptParts", "Role", "BASE_PROMPT", "assemble", "RepoContext",
           "build_initial_context", "InitialContext", "InitialContextConfig", "write_initial_context", "register_shared_tools", "SHARED_TOOL_NAMES", "Budget", "Coverage", "Issue", "LoopState", "Run",
           "StopConfig", "check_stop", "render_status_header", "SubagentKind", "register_subagent_tools", "Tool", "ToolContext",
           "ToolRegistry"]
