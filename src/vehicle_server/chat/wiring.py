"""Builds the production ChatService from Settings (only imported when chat is enabled)."""

from __future__ import annotations

from vehicle_server.chat.llm import OpenAiCompatLlm
from vehicle_server.chat.models import ModelUsed
from vehicle_server.chat.providers.presets import PRESETS
from vehicle_server.chat.runner import McpToolRunner, ToolRunner
from vehicle_server.chat.service import ChatService
from vehicle_server.config import Settings, check_llm_url


def build_chat_service(settings: Settings) -> ChatService:
    url = check_llm_url(settings.llm_url, settings.llm_allow_insecure_http)
    llm = OpenAiCompatLlm(url, settings.llm_model, settings.llm_timeout_s)

    def runner_factory(token: str) -> ToolRunner:
        return McpToolRunner(settings.mcp_command, settings.chat_self_url, token)

    local = ModelUsed(provider_id="local", label=PRESETS[0].label, model=settings.llm_model)
    return ChatService(llm, runner_factory, local)
