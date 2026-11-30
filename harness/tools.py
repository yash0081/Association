"""Tool registry: each tool has a name, a JSON schema for its arguments, a handler and a cost hint.

``ToolRegistry.call`` never raises for a model's mistake: bad JSON, a failed schema check, an unknown tool or a handler error all
come back as a short ``error: ...`` result the model can read and correct. Results are cut to the tool's token cap with a note
saying how to see more (``Tool.more_hint``). Handlers may be plain functions (run in a worker thread so a slow grep does not
block parallel subagents), coroutines, or ``inline=True`` (run on the loop's thread: for tools that change loop state).
"""
from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable

from .schema import validate
from .util import dumps, est_tokens, truncate_tokens

COSTS = ("low", "medium", "high")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict                          # JSON schema (type: object)
    handler: Callable[..., Any]               # handler(ctx, **arguments) -> str | dict | list (or an awaitable of one)
    cost: str = "low"                         # low | medium | high: shown to the model next to the description
    max_tokens: int = 1500                    # cap on one result
    more_hint: str = ""                       # "use X to see more" for the truncation note
    inline: bool = False

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": f"{self.description} [cost: {self.cost}]",
                                                 "parameters": self.parameters}}


@dataclass
class ToolResult:
    text: str
    truncated: bool = False
    error: bool = False

    @property
    def tokens(self) -> int:
        return est_tokens(self.text)


@dataclass
class ToolContext:
    """What a handler gets: the repository, the calling loop's state, the run, and who is calling."""
    repo: Any
    state: Any
    run: Any
    agent: str = "main"
    harness: Any = None


def obj(properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties or {}, "required": required or [], "additionalProperties": False}


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        if tool.cost not in COSTS:
            raise ValueError(f"tool {tool.name!r}: cost hint must be one of {COSTS}")
        self._tools[tool.name] = tool

    def replace(self, tool: Tool) -> None:
        """Register ``tool``, replacing a tool of the same name (a loop's own version of a shared tool). Keeps the tool's place in the order."""
        if tool.cost not in COSTS:
            raise ValueError(f"tool {tool.name!r}: cost hint must be one of {COSTS}")
        self._tools[tool.name] = tool

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def subset(self, names) -> "ToolRegistry":
        """A registry holding only ``names`` (in the order given): a subagent's restricted tool set."""
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise ValueError(f"unknown tools: {missing}")
        return ToolRegistry([self._tools[n] for n in names])

    def specs(self) -> list[dict]:
        """Tool declarations in registration order. Fixed for a run, so part of the cacheable prefix."""
        return [t.spec() for t in self._tools.values()]

    async def call(self, name: str, arguments: dict | str | None, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"error: no tool named {name!r}. Available: {', '.join(self._tools)}", error=True)
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError as e:
                return ToolResult(f"error: arguments for {name} are not valid JSON ({e})", error=True)
        arguments = arguments or {}
        errs = validate(arguments, tool.parameters)
        if errs:
            return ToolResult(f"error: bad arguments for {name}: {'; '.join(errs[:3])}. Expected: {dumps(tool.parameters)}", error=True)
        try:
            if inspect.iscoroutinefunction(tool.handler):
                out = await tool.handler(ctx, **arguments)
            elif tool.inline:
                out = tool.handler(ctx, **arguments)
            else:
                out = await asyncio.to_thread(tool.handler, ctx, **arguments)
            if inspect.isawaitable(out):
                out = await out
        except Exception as e:                                     # a handler bug must not kill the loop
            return ToolResult(f"error: {name} failed: {type(e).__name__}: {e}", error=True)
        text = out if isinstance(out, str) else dumps(out)
        text, cut = truncate_tokens(text, tool.max_tokens, tool.more_hint)
        return ToolResult(text, truncated=cut)
