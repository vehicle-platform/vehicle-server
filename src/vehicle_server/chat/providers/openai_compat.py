"""Provider over an OpenAI-compatible endpoint (local llama-server, Ollama, distributors)."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator

from vehicle_server.chat.llm import Llm
from vehicle_server.chat.planner import (
    InvalidChoice,
    Plan,
    build_grammar_schema,
    build_messages,
    build_schema,
    parse_choice,
)
from vehicle_server.chat.providers.base import ModelInfo, ProviderError
from vehicle_server.chat.runner import ToolSpec

CHOICE_MAX_TOKENS = 200


class OpenAICompatibleProvider:
    def __init__(
        self,
        llm: Llm,
        model: str | None = None,
        static_models: bool = False,
        tool_grammar: bool | None = None,
        router_llm: Llm | None = None,
    ) -> None:
        """`static_models`: list only `model` (the local llama-server) without any request.

        `tool_grammar` (T59): send the closed per-tool schema, which llama-server compiles to a
        GBNF grammar over the tool name and its arguments. None = only for a llama-server
        client (`is_llama_server`); OpenAI-style strict modes reject optional properties, so
        distributors keep the name-only schema.

        `router_llm` (T52): optional separate client for `choose_tool` (None = reuse `llm`).
        """
        self._llm = llm
        self._router_llm = router_llm or llm
        self._model = model
        self._static = static_models
        self._grammar = (
            bool(getattr(self._router_llm, "is_llama_server", False))
            if tool_grammar is None
            else tool_grammar
        )

    async def choose_tool(
        self, tools: list[ToolSpec], question: str, session_id: str | None, context: str = ""
    ) -> Plan | None:
        by_name = {spec.name: spec for spec in tools}
        raw = await self._router_llm.complete(
            build_messages(tools, question, session_id, context=context),
            schema=build_grammar_schema(tools) if self._grammar else build_schema(sorted(by_name)),
            max_tokens=CHOICE_MAX_TOKENS,
        )
        try:
            return parse_choice(raw, by_name, session_id)
        except InvalidChoice as exc:
            raise ProviderError(f"unusable tool choice: {exc}", "bad_response") from None

    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        return await self._llm.complete(messages, max_tokens=max_tokens)

    async def phrase_stream(
        self, messages: list[dict[str, str]], max_tokens: int = 1024
    ) -> AsyncGenerator[str, None]:
        """Text deltas (T80); a client without streaming yields the whole reply once."""
        streamer = getattr(self._llm, "stream_complete", None)
        if streamer is None:
            yield await self.phrase(messages, max_tokens)
            return
        async with contextlib.aclosing(streamer(messages, max_tokens=max_tokens)) as deltas:
            async for delta in deltas:
                yield delta

    async def list_models(self) -> list[ModelInfo]:
        lister = None if self._static else getattr(self._llm, "list_models", None)
        if lister is None:
            return [ModelInfo(self._model, self._model)] if self._model else []
        models: list[ModelInfo] = await lister()
        return models

    async def aclose(self) -> None:
        await self._llm.aclose()
        if self._router_llm is not self._llm:
            await self._router_llm.aclose()
