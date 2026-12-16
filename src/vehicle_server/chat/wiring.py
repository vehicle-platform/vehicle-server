"""Builds the production ChatService from Settings (only imported when chat is enabled)."""

from __future__ import annotations

from vehicle_server.chat import budget, offline_general
from vehicle_server.chat.answercache import AnswerCache
from vehicle_server.chat.breaker import guard
from vehicle_server.chat.embedroute import EmbedRouter, HttpEmbeddingClient
from vehicle_server.chat.models import ModelUsed
from vehicle_server.chat.pool import McpSessionPool
from vehicle_server.chat.providers.factory import build_local_provider
from vehicle_server.chat.providers.presets import PRESETS
from vehicle_server.chat.runner import McpToolRunner, ToolRunner
from vehicle_server.chat.service import ChatService
from vehicle_server.chat.store import ChatStore
from vehicle_server.chat.toolcache import ToolCache
from vehicle_server.config import Settings

POOL_TTL_S = 300.0  # idle seconds before a pooled vehicle-mcp session is closed
POOL_MAX_SESSIONS = 8  # vehicle-mcp processes kept at most


def build_chat_service(settings: Settings) -> ChatService:
    provider = guard(build_local_provider(settings), "local", settings.llm_breaker)

    pool = McpSessionPool(
        lambda token: McpToolRunner(settings.mcp_command, settings.chat_self_url, token),
        ttl_s=POOL_TTL_S,
        max_sessions=POOL_MAX_SESSIONS,
        cache=ToolCache(),
    )

    def runner_factory(token: str) -> ToolRunner:
        return pool.lease(token)

    embed_cfg = settings.chat_embed_router
    embed_router = (
        EmbedRouter(
            HttpEmbeddingClient(
                embed_cfg.url, embed_cfg.model, embed_cfg.prefix, embed_cfg.timeout_s
            ),
            embed_cfg.threshold,
            embed_cfg.margin,
        )
        if embed_cfg.enabled
        else None
    )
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
        cloud_general=settings.chat_cloud_general,
        embed_router=embed_router,
        answer_cache=AnswerCache(ChatStore(settings.chat_db_path), settings.chat_answer_cache),
        offline_guard=(
            offline_general.GuardConfig.parse(
                settings.chat_offline_general_max_chars, settings.chat_offline_general_checks
            )
            if settings.chat_offline_general
            else None
        ),
    )
