"""Shared fakes for the /chat tests: a counting LLM and a dispatching tool runner."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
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


class FakeSdk:
    """The surface of AsyncAnthropic the provider uses; replies are scripted."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False
        self.messages = SimpleNamespace(create=self._create("plain"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create("beta")))
        self.models = SimpleNamespace(list=self._list)

    def _create(self, route: str) -> Any:
        async def create(**kwargs: Any) -> Any:
            self.calls.append((route, kwargs))
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        return create

    async def _list(self) -> Any:
        for model in (SimpleNamespace(id="claude-a", display_name="Claude A"),):
            yield model

    async def close(self) -> None:
        self.closed = True
