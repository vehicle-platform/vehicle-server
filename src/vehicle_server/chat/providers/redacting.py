"""The redaction gate in front of every cloud provider (D-149 item 3).

Wraps a provider so that each outbound string (tool choice question and context, phrasing and
research messages) passes `redact_text` first. Used for every provider `is_cloud` accepts, so
explain mode, web research and the general-question path are covered with no per-call-site code.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import AsyncGenerator
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from vehicle_server.chat import redact
from vehicle_server.chat.providers.base import ModelInfo, Provider, WebResearcher, stream_phrase

if TYPE_CHECKING:
    from vehicle_server.chat.planner import Plan
    from vehicle_server.chat.runner import ToolSpec


class RedactingProvider:
    def __init__(self, inner: Provider) -> None:
        self.inner = inner

    @staticmethod
    def _clean(text: str, where: str) -> str:
        clean, counts = redact.redact_text(text)
        redact.log_removed(counts, where)
        return clean

    def clean_messages(self, messages: list[dict[str, str]], where: str) -> list[dict[str, str]]:
        total: Counter[str] = Counter()
        out = []
        for message in messages:
            text, counts = redact.redact_text(message["content"])
            total += counts
            out.append({**message, "content": text})
        redact.log_removed(total, where)
        return out

    async def choose_tool(
        self, tools: list[ToolSpec], question: str, session_id: str | None, context: str = ""
    ) -> Plan | None:
        # The pinned session id never enters the prompt; it is pinned again on the plan.
        clean_question = self._clean(question, "choose")
        if context:  # like the planner: a provider without context support is never given one
            plan = await self.inner.choose_tool(
                tools, clean_question, None, context=self._clean(context, "choose")
            )
        else:
            plan = await self.inner.choose_tool(tools, clean_question, None)
        if plan is not None and session_id is not None:
            spec = next((t for t in tools if t.name == plan.tool), None)
            if spec is not None and "session_id" in spec.input_schema.get("properties", {}):
                plan = replace(plan, arguments={**plan.arguments, "session_id": session_id})
        return plan

    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        return await self.inner.phrase(self.clean_messages(messages, "phrase"), max_tokens)

    async def phrase_stream(
        self, messages: list[dict[str, str]], max_tokens: int = 1024
    ) -> AsyncGenerator[str, None]:
        """Same cleaning as `phrase`, then the inner provider's deltas (T80)."""
        clean = self.clean_messages(messages, "phrase")
        async with contextlib.aclosing(stream_phrase(self.inner, clean, max_tokens)) as deltas:
            async for delta in deltas:
                yield delta

    async def list_models(self) -> list[ModelInfo]:
        return await self.inner.list_models()

    async def aclose(self) -> None:
        await self.inner.aclose()


class RedactingResearcher(RedactingProvider):
    """Same gate for a provider that also does web research (Anthropic)."""

    async def research(
        self, messages: list[dict[str, str]], max_tokens: int, max_uses: int
    ) -> list[Any]:
        assert isinstance(self.inner, WebResearcher)  # noqa: S101 - built only for one
        return await self.inner.research(
            self.clean_messages(messages, "research"), max_tokens, max_uses
        )


def gate(provider: Provider) -> Provider:
    """`provider` behind the redaction gate (never wrapped twice)."""
    if isinstance(provider, RedactingProvider):
        return provider
    if isinstance(provider, WebResearcher):
        return RedactingResearcher(provider)
    return RedactingProvider(provider)
