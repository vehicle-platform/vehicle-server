"""Builds the provider a user's settings name (D-124). Imports httpx / anthropic lazily."""

from __future__ import annotations

from vehicle_server.chat.providers.base import Provider, ProviderError
from vehicle_server.chat.providers.presets import (
    InvalidBaseUrl,
    Preset,
    check_custom_url,
)
from vehicle_server.config import Settings, check_llm_url


def build_provider(
    preset: Preset,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    settings: Settings,
) -> Provider:
    """A fresh provider (own HTTP client; the caller closes it). Raises ProviderError."""
    if preset.kind == "anthropic":
        from vehicle_server.chat.providers.anthropic_provider import AnthropicProvider

        if not api_key:
            raise ProviderError("no API key stored", "auth")
        return AnthropicProvider(api_key, model or preset.default_model, settings.llm_timeout_s)

    from vehicle_server.chat.llm import OpenAiCompatLlm
    from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider

    if preset.kind == "local":
        # The same client as the default path (`wiring.build_chat_service`): the checked URL
        # and llama.cpp prompt caching, so choosing "local" explicitly changes nothing.
        try:
            local_url = check_llm_url(settings.llm_url, settings.llm_allow_insecure_http)
            router_url = (
                check_llm_url(settings.llm_router_url, settings.llm_allow_insecure_http)
                if settings.llm_router_url is not None
                else None
            )
        except ValueError:
            raise ProviderError("invalid local LLM URL", "bad_response") from None
        llm = OpenAiCompatLlm(
            local_url, settings.llm_model, settings.llm_timeout_s, cache_prompt=True
        )
        router_llm = (
            OpenAiCompatLlm(
                router_url,
                settings.llm_router_model or settings.llm_model,
                settings.llm_timeout_s,
                cache_prompt=True,
            )
            if router_url is not None
            else None
        )
        return OpenAICompatibleProvider(
            llm, settings.llm_model, static_models=True, router_llm=router_llm
        )
    try:
        url = check_custom_url(base_url or "") if preset.id == "custom" else preset.base_url
    except InvalidBaseUrl:
        raise ProviderError("invalid base URL", "bad_response") from None
    if not url:
        raise ProviderError("no base URL", "bad_response")
    chosen = model or preset.default_model or ""
    llm = OpenAiCompatLlm(url, chosen, settings.llm_timeout_s, api_key=api_key or None)
    return OpenAICompatibleProvider(llm, chosen)
