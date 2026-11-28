"""Shared fakes for the /chat tests: a counting LLM and a dispatching tool runner."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from vehicle_server.chat.runner import ToolSpec


class CountingLlm:
    """Fake LLM matching the `Llm` protocol; declines tool choice, counts every call.

    A schema call (tool choice) returns "no tool"; a free-text call returns `phrase`.
    """

    def __init__(self, phrase: str = "") -> None:
        self._phrase = phrase
        self.calls = 0
        self.phrase_calls = 0

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 300,
    ) -> str:
        _ = (messages, max_tokens)
        self.calls += 1
        if schema is not None:
            return json.dumps({"tool": None, "arguments": {}})
        self.phrase_calls += 1
        return self._phrase

    async def aclose(self) -> None:
        return None


class FakeToolRunner:
    """Fake `ToolRunner`: advertises `tools` and answers each call with `handler`."""

    def __init__(self, tools: list[ToolSpec], handler: Callable[[str, dict[str, Any]], Any]):
        self._tools = tools
        self._handler = handler

    async def list_tools(self) -> list[ToolSpec]:
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        return self._handler(name, arguments)

    async def aclose(self) -> None:
        return None
