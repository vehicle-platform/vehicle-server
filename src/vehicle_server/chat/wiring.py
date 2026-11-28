"""Builds the production ChatService from Settings (only imported when chat is enabled)."""

from __future__ import annotations

from vehicle_server.chat import budget
from vehicle_server.chat.llm import OpenAiCompatLlm
from vehicle_server.chat.models import ModelUsed
from vehicle_server.chat.pool import McpSessionPool
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
from vehicle_server.chat.providers.presets import PRESETS
from vehicle_server.chat.runner import McpToolRunner, ToolRunner
from vehicle_server.chat.service import ChatService
from vehicle_server.chat.toolcache import ToolCache
from vehicle_server.config import Settings, check_llm_url

POOL_TTL_S = 300.0  # idle seconds before a pooled vehicle-mcp session is closed
POOL_MAX_SESSIONS = 8  # vehicle-mcp processes kept at most


def build_chat_service(settings: Settings) -> ChatService:
    url = check_llm_url(settings.llm_url, settings.llm_allow_insecure_http)
    llm = OpenAiCompatLlm(url, settings.llm_model, settings.llm_timeout_s, cache_prompt=True)
    router_llm: OpenAiCompatLlm | None = None
    if settings.llm_router_url is not None:
        router_url = check_llm_url(settings.llm_router_url, settings.llm_allow_insecure_http)
        router_llm = OpenAiCompatLlm(
            router_url,
            settings.llm_router_model or settings.llm_model,
            settings.llm_timeout_s,
            cache_prompt=True,
        )
    provider = OpenAICompatibleProvider(
        llm, settings.llm_model, static_models=True, router_llm=router_llm
    )

    pool = McpSessionPool(
        lambda token: McpToolRunner(settings.mcp_command, settings.chat_self_url, token),
        ttl_s=POOL_TTL_S,
        max_sessions=POOL_MAX_SESSIONS,
        cache=ToolCache(),
    )

    def runner_factory(token: str) -> ToolRunner:
        return pool.lease(token)

    local = ModelUsed(provider_id="local", label=PRESETS[0].label, model=settings.llm_model)
    return ChatService(
        provider,
        runner_factory,
        local,
        on_close=pool.aclose,
        local_budgets=budget.parse(settings.chat_budget_local, budget.LOCAL),
        cloud_budgets=budget.parse(settings.chat_budget_cloud, budget.CLOUD),
        history_messages=settings.chat_history_messages,
        explain_prose_min_b=settings.explain_prose_min_b,
    )
