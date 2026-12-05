"""Builds the provider a user's settings name (D-124). Imports httpx / anthropic lazily."""

from __future__ import annotations

from vehicle_server.chat.providers.base import Provider, ProviderError
from vehicle_server.chat.providers.presets import (
    InvalidBaseUrl,
    Preset,
    check_custom_url,
)
from vehicle_server.config import Settings, check_llm_url, tool_grammar_flag


def build_local_provider(settings: Settings) -> Provider:
    """The local llama-server provider: the one client of the default path and the "local" preset.

    Choosing "local" explicitly changes nothing (checked URL, llama.cpp prompt caching, the
    `VEHICLE_LLM_TOOL_GRAMMAR` switch, the optional `VEHICLE_LLM_ROUTER_URL` tool-choice
    endpoint). Raises ValueError for an unsafe `VEHICLE_LLM_URL` or `VEHICLE_LLM_ROUTER_URL`.
    """
    from vehicle_server.chat.llm import OpenAiCompatLlm
    from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider

    url = check_llm_url(settings.llm_url, settings.llm_allow_insecure_http)
    llm = OpenAiCompatLlm(url, settings.llm_model, settings.llm_timeout_s, cache_prompt=True)
    router_llm = None
    if settings.llm_router_url is not None:  # T52: tool choice on its own endpoint
        router_url = check_llm_url(settings.llm_router_url, settings.llm_allow_insecure_http)
        router_llm = OpenAiCompatLlm(
            router_url,
            settings.llm_router_model or settings.llm_model,
            settings.llm_timeout_s,
            cache_prompt=True,
        )
    return OpenAICompatibleProvider(
        llm,
        settings.llm_model,
        static_models=True,
        tool_grammar=tool_grammar_flag(settings.llm_tool_grammar),
        router_llm=router_llm,
    )


def build_provider(
    preset: Preset,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    settings: Settings,
) -> Provider:
    """A fresh provider (own HTTP client; the caller closes it), behind the shared circuit
    breaker of its preset (T82). Raises ProviderError."""
    from vehicle_server.chat.breaker import guard

    return guard(
        _build_raw(preset, model, base_url, api_key, settings), preset.id, settings.llm_breaker
    )


def _build_raw(
    preset: Preset,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    settings: Settings,
) -> Provider:
    if preset.kind == "anthropic":
        from vehicle_server.chat.providers.anthropic_provider import AnthropicProvider

        if not api_key:
            raise ProviderError("no API key stored", "auth")
        return AnthropicProvider(api_key, model or preset.default_model, settings.llm_timeout_s)

    from vehicle_server.chat.llm import OpenAiCompatLlm
    from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider

    if preset.kind == "local":
        try:
            return build_local_provider(settings)
        except ValueError:
            raise ProviderError("invalid local LLM URL", "bad_response") from None
    try:
        url = check_custom_url(base_url or "") if preset.id == "custom" else preset.base_url
    except InvalidBaseUrl:
        raise ProviderError("invalid base URL", "bad_response") from None
    if not url:
        raise ProviderError("no base URL", "bad_response")
    chosen = model or preset.default_model or ""
    llm = OpenAiCompatLlm(url, chosen, settings.llm_timeout_s, api_key=api_key or None)
    return OpenAICompatibleProvider(llm, chosen)
