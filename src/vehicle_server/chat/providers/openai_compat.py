"""Provider over an OpenAI-compatible endpoint (local llama-server, Ollama, distributors)."""

from __future__ import annotations

from vehicle_server.chat.llm import Llm
from vehicle_server.chat.planner import (
    InvalidChoice,
    Plan,
    build_messages,
    build_schema,
    parse_choice,
)
from vehicle_server.chat.providers.base import ModelInfo, ProviderError
from vehicle_server.chat.runner import ToolSpec

CHOICE_MAX_TOKENS = 200


class OpenAICompatibleProvider:
    def __init__(self, llm: Llm, model: str | None = None, static_models: bool = False) -> None:
        """`static_models`: list only `model` (the local llama-server) without any request."""
        self._llm = llm
        self._model = model
        self._static = static_models

    async def choose_tool(
        self, tools: list[ToolSpec], question: str, session_id: str | None, context: str = ""
    ) -> Plan | None:
        by_name = {spec.name: spec for spec in tools}
        raw = await self._llm.complete(
            build_messages(tools, question, session_id, context=context),
            schema=build_schema(sorted(by_name)),
            max_tokens=CHOICE_MAX_TOKENS,
        )
        try:
            return parse_choice(raw, by_name, session_id)
        except InvalidChoice as exc:
            raise ProviderError(f"unusable tool choice: {exc}", "bad_response") from None

    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        return await self._llm.complete(messages, max_tokens=max_tokens)

    async def list_models(self) -> list[ModelInfo]:
        lister = None if self._static else getattr(self._llm, "list_models", None)
        if lister is None:
            return [ModelInfo(self._model, self._model)] if self._model else []
        models: list[ModelInfo] = await lister()
        return models

    async def aclose(self) -> None:
        await self._llm.aclose()
