"""The provider interface and its one error type (pure: no optional dependency)."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from vehicle_server.chat.planner import Plan
    from vehicle_server.chat.runner import ToolSpec

ERROR_KINDS = ("auth", "rate_limit", "timeout", "network", "refusal", "bad_response", "upstream")


class ProviderError(RuntimeError):
    """Any provider failure. `kind` is one of ERROR_KINDS; the message is safe to log.

    Never carries an upstream body, a key or a request header.
    """

    def __init__(self, message: str, kind: str = "upstream") -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class ModelInfo:
    id: str
    label: str


@runtime_checkable
class Provider(Protocol):
    async def choose_tool(
        self, tools: list[ToolSpec], question: str, session_id: str | None, context: str = ""
    ) -> Plan | None:
        """The validated plan, None when the model chose no tool; ProviderError otherwise."""
        ...

    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        """Free text for `messages` (system + user); ProviderError on any failure."""
        ...

    async def list_models(self) -> list[ModelInfo]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class WebResearcher(Protocol):
    """A provider with its own server-side web search (D-131 item 4; Anthropic only today)."""

    async def research(
        self, messages: list[dict[str, str]], max_tokens: int, max_uses: int
    ) -> list[Any]:
        """The reply's content blocks of one request that may search at most `max_uses` times;
        ProviderError on any failure (refusal, paused turn, upstream error)."""
        ...


async def stream_phrase(
    provider: Provider, messages: list[dict[str, str]], max_tokens: int = 1024
) -> AsyncGenerator[str, None]:
    """Text deltas of `provider.phrase`: its own `phrase_stream` when it has one (optional,
    T80), else the whole reply as one delta. ProviderError on any failure."""
    streamer = getattr(provider, "phrase_stream", None)
    if streamer is None:
        yield await provider.phrase(messages, max_tokens)
        return
    async with contextlib.aclosing(streamer(messages, max_tokens)) as deltas:
        async for delta in deltas:
            yield delta
