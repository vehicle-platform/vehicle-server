"""Provider over the official `anthropic` SDK (D-124).

Tool choice uses structured outputs (`output_config.format`, a JSON schema): forced
`tool_choice` is rejected by the current models. A `refusal` stop reason is a provider failure
(the service falls back to the local model). For the models that support it the server-side
refusal fallback is on (`betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"`),
through `client.beta.messages.create`. The SDK's own retries stay at their default.

`research` (D-131 item 4) is the same request plus Anthropic's server-side web search tool.
Checked on 2026-11-28 against
https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool and the types of
the installed `anthropic` SDK 2.14.0 (re-check before use; the newer `web_search_20260209` and
`web_search_20260318` need code execution and are not used here): tool
`{"type": "web_search_20250305", "name": "web_search", "max_uses": n}` (the basic version,
no dynamic filtering); the reply carries `server_tool_use`, `web_search_tool_result`
(`content` = list of `web_search_result` {url, title, encrypted_content, page_age}, or one
`web_search_tool_result_error` {error_code}) and `text` blocks whose `citations` are
`web_search_result_location` {url, title, cited_text, encrypted_index}; `stop_reason` may be
`pause_turn` for a long search turn. No `user_location` is ever sent.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic

from vehicle_server.chat.llm import REPORTED_MODEL
from vehicle_server.chat.planner import (
    InvalidChoice,
    Plan,
    build_messages,
    parse_choice,
)
from vehicle_server.chat.providers.base import ModelInfo, ProviderError
from vehicle_server.chat.runner import ToolSpec

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models the server-side refusal fallback applies to (Claude API only).
FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
    }
)
# Model families that accept `output_config.effort` (older ones answer 400).
EFFORT_PREFIXES = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-fable",
    "claude-mythos",
)
CHOICE_MAX_TOKENS = 1024
WEB_SEARCH_TOOL = "web_search_20250305"  # checked 2026-11-28, re-check before use
WEB_SEARCH_NAME = "web_search"
# Approximate minimum prefix (tokens) a model caches; shorter prompts are sent without
# `cache_control` (it would be a no-op). Conservative values; ~3.5 characters per token.
CACHE_MIN_TOKENS = (("claude-sonnet", 2048), ("claude-opus", 4096), ("claude-haiku", 4096))
CACHE_DEFAULT_MIN_TOKENS = 4096
CHARS_PER_TOKEN = 3.5
MAX_MODELS = 200
NO_TOOL = "none"
_REPLY = '{"tool": <tool name or "none">, "arguments_json": "<the arguments as a JSON string>"}'


def choice_schema(tool_names: list[str]) -> dict[str, Any]:
    """Structured-output schema: closed objects only, so the arguments travel as a JSON string."""
    return {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": [*tool_names, NO_TOOL]},
            "arguments_json": {"type": "string"},
        },
        "required": ["tool", "arguments_json"],
        "additionalProperties": False,
    }


def translate_error(exc: Exception) -> ProviderError:
    """Typed SDK exception -> ProviderError, most specific first; nothing of the body is kept."""
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return ProviderError("anthropic rejected the key", "auth")
    if isinstance(exc, anthropic.RateLimitError):
        return ProviderError("anthropic rate limited", "rate_limit")
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError("anthropic timed out", "timeout")
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError("anthropic unreachable", "network")
    if isinstance(exc, anthropic.APIStatusError):
        return ProviderError(f"anthropic answered {exc.status_code}", "upstream")
    return ProviderError("anthropic request failed", "upstream")


class AnthropicProvider:
    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        timeout_s: float = 20.0,
        client: Any = None,
    ) -> None:
        self._model = model or DEFAULT_MODEL
        self._client: Any = client or anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s)

    def _system_blocks(self, system: str) -> Any:
        """The stable system prefix with `cache_control` when it meets the model's minimum."""
        minimum = next(
            (n for prefix, n in CACHE_MIN_TOKENS if self._model.startswith(prefix)),
            CACHE_DEFAULT_MIN_TOKENS,
        )
        if len(system) / CHARS_PER_TOKEN < minimum:
            return system
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

    def _kwargs(
        self,
        system: str | None,
        messages: list[dict[str, str]],
        max_tokens: int,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system:
            kwargs["system"] = self._system_blocks(system)
        output_config: dict[str, Any] = {}
        if self._model.startswith(EFFORT_PREFIXES):
            output_config["effort"] = "low"  # a routing / phrasing task is simple
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        if output_config:
            kwargs["output_config"] = output_config
        return kwargs

    async def _create(self, kwargs: dict[str, Any]) -> Any:
        """One Messages request on the model's endpoint; a refusal is a ProviderError."""
        try:
            if self._model in FALLBACK_MODELS:
                response = await self._client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks="default", **kwargs
                )
            else:
                response = await self._client.messages.create(**kwargs)
        except anthropic.APIError as exc:
            raise translate_error(exc) from None
        reported = getattr(response, "model", None)
        REPORTED_MODEL.set(reported if isinstance(reported, str) and reported else None)
        if response.stop_reason == "refusal":  # check before reading the content
            raise ProviderError("anthropic refused the request", "refusal")
        return response

    async def _text(
        self,
        system: str | None,
        messages: list[dict[str, str]],
        max_tokens: int,
        schema: dict[str, Any] | None = None,
    ) -> str:
        response = await self._create(self._kwargs(system, messages, max_tokens, schema))
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        if not text.strip():
            raise ProviderError("anthropic answered without text", "bad_response")
        return str(text.strip())

    async def choose_tool(
        self, tools: list[ToolSpec], question: str, session_id: str | None, context: str = ""
    ) -> Plan | None:
        by_name = {spec.name: spec for spec in tools}
        built = build_messages(tools, question, session_id, _REPLY, f'"{NO_TOOL}"', context=context)
        raw = await self._text(
            built[0]["content"], built[1:], CHOICE_MAX_TOKENS, choice_schema(sorted(by_name))
        )
        try:
            data = json.loads(raw)
            name = None if data["tool"] == NO_TOOL else data["tool"]
            arguments = json.loads(data["arguments_json"] or "{}")
            return parse_choice(
                json.dumps({"tool": name, "arguments": arguments}), by_name, session_id
            )
        except (ValueError, KeyError, TypeError, InvalidChoice):
            raise ProviderError("unusable tool choice", "bad_response") from None

    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
        rest = [m for m in messages if m["role"] != "system"]
        return await self._text(system, rest, max_tokens)

    async def research(
        self, messages: list[dict[str, str]], max_tokens: int, max_uses: int
    ) -> list[Any]:
        """The content blocks of one phrasing request with the web search tool (D-131 item 4).

        The caller builds `messages` from its allow-list only. A paused turn is not continued
        (one bounded request per answer): it is a failure like a refusal.
        """
        system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
        rest = [m for m in messages if m["role"] != "system"]
        kwargs = self._kwargs(system, rest, max_tokens)
        kwargs["tools"] = [{"type": WEB_SEARCH_TOOL, "name": WEB_SEARCH_NAME, "max_uses": max_uses}]
        response = await self._create(kwargs)
        if response.stop_reason == "pause_turn":
            raise ProviderError("anthropic paused the search turn", "bad_response")
        return list(response.content or [])

    async def list_models(self) -> list[ModelInfo]:
        try:
            out: list[ModelInfo] = []
            async for model in self._client.models.list():
                out.append(ModelInfo(model.id, getattr(model, "display_name", None) or model.id))
                if len(out) >= MAX_MODELS:
                    break
        except anthropic.APIError as exc:
            raise translate_error(exc) from None
        return out

    async def aclose(self) -> None:
        await self._client.close()
