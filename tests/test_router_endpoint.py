"""T52: optional separate router endpoint (`VEHICLE_LLM_ROUTER_URL`, default off)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from vehicle_server import config
from vehicle_server.chat import wiring
from vehicle_server.chat.providers.base import ProviderError
from vehicle_server.chat.providers.factory import build_provider
from vehicle_server.chat.providers.presets import PRESETS
from vehicle_server.chat.runner import ToolSpec

from . import chat_request_literals

TOOLS = [
    ToolSpec("list_sessions", "List rides.", {"type": "object", "properties": {}}),
]


def test_router_url_setting_default_off_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VEHICLE_CHAT_ENABLED", "1")
    monkeypatch.delenv("VEHICLE_LLM_ROUTER_URL", raising=False)
    monkeypatch.delenv("VEHICLE_LLM_ROUTER_MODEL", raising=False)
    monkeypatch.delenv("VEHICLE_LLM_ALLOW_INSECURE_HTTP", raising=False)

    default = config.load_settings()
    assert default.llm_router_url is None
    assert default.llm_router_model is None

    monkeypatch.setenv("VEHICLE_LLM_ROUTER_URL", "http://127.0.0.1:8082/v1/")
    monkeypatch.setenv("VEHICLE_LLM_ROUTER_MODEL", "router-small")
    loaded = config.load_settings()
    assert loaded.llm_router_url == "http://127.0.0.1:8082/v1"
    assert loaded.llm_router_model == "router-small"

    monkeypatch.setenv("VEHICLE_LLM_ROUTER_URL", "http://example.test:8082/v1")
    with pytest.raises(ValueError, match="plain http://"):
        config.load_settings()

    monkeypatch.setenv("VEHICLE_LLM_ALLOW_INSECURE_HTTP", "1")
    assert config.load_settings().llm_router_url == "http://example.test:8082/v1"

    monkeypatch.delenv("VEHICLE_LLM_ROUTER_URL")
    with pytest.raises(ValueError, match="VEHICLE_LLM_ROUTER_MODEL needs VEHICLE_LLM_ROUTER_URL"):
        config.load_settings()


@pytest.mark.parametrize("via_preset", [False, True])
def test_default_off_sends_the_pinned_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, via_preset: bool
) -> None:
    """Without VEHICLE_LLM_ROUTER_URL both calls go to VEHICLE_LLM_URL with the literal bodies
    captured before the router setting existed (tests/chat_request_literals.py)."""
    reply_choice = json.dumps({"tool": "list_sessions", "arguments": {}})
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((str(request.url), body))
        text = reply_choice if "response_format" in body else "Here are your rides."
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    settings = config.Settings(
        data_dir=tmp_path, api_token="t", max_upload_mb=10, chat_enabled=True
    )

    async def _wired() -> None:
        if via_preset:
            prov = build_provider(PRESETS[0], None, None, None, settings)
            svc = None
        else:
            svc = wiring.build_chat_service(settings)
            prov = svc._default
        try:
            plan = await prov.choose_tool(TOOLS, "list rides", None)
            assert plan is not None and plan.tool == "list_sessions"
            assert await prov.phrase([{"role": "user", "content": "hi"}]) == "Here are your rides."
        finally:
            if svc is not None:
                await svc.aclose()
            else:
                await prov.aclose()

    real_client = httpx.AsyncClient
    with monkeypatch.context() as mp:
        mp.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
        )
        asyncio.run(_wired())

    url = "http://127.0.0.1:8081/v1/chat/completions"
    assert seen == [
        (url, chat_request_literals.CHOOSE_LIST_SESSIONS),
        (url, chat_request_literals.PHRASE_HI),
    ]


@pytest.mark.parametrize("via_preset", [False, True])
def test_split_router_url_routes_and_phrases_on_distinct_endpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, via_preset: bool
) -> None:
    """When set, choose_tool hits VEHICLE_LLM_ROUTER_URL and phrase hits VEHICLE_LLM_URL."""
    seen: list[tuple[str, str]] = []
    closed_clients = {"n": 0}

    class _TrackingClient(httpx.AsyncClient):
        async def aclose(self) -> None:
            closed_clients["n"] += 1
            await super().aclose()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((str(request.url), body["model"]))
        text = (
            json.dumps({"tool": "list_sessions", "arguments": {}})
            if "response_format" in body
            else "Phrased reply."
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    settings = config.Settings(
        data_dir=tmp_path,
        api_token="t",
        max_upload_mb=10,
        chat_enabled=True,
        llm_url="http://127.0.0.1:8081/v1",
        llm_model="phraser-1.5b",
        llm_router_url="http://127.0.0.1:8082/v1",
        llm_router_model="router-1b",
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: _TrackingClient(transport=httpx.MockTransport(handler), **kw),
        )

        async def _run() -> None:
            if via_preset:
                prov = build_provider(PRESETS[0], None, None, None, settings)
                try:
                    plan = await prov.choose_tool(TOOLS, "list rides", None)
                    assert plan is not None and plan.tool == "list_sessions"
                    assert (
                        await prov.phrase([{"role": "user", "content": "hi"}]) == "Phrased reply."
                    )
                finally:
                    await prov.aclose()
            else:
                svc = wiring.build_chat_service(settings)
                try:
                    plan = await svc._default.choose_tool(TOOLS, "list rides", None)
                    assert plan is not None and plan.tool == "list_sessions"
                    assert (
                        await svc._default.phrase([{"role": "user", "content": "hi"}])
                        == "Phrased reply."
                    )
                finally:
                    await svc.aclose()

        asyncio.run(_run())

    assert seen == [
        ("http://127.0.0.1:8082/v1/chat/completions", "router-1b"),
        ("http://127.0.0.1:8081/v1/chat/completions", "phraser-1.5b"),
    ]
    assert closed_clients["n"] == 2


def test_local_preset_rejects_unsafe_router_url(tmp_path: Path) -> None:
    bad = config.Settings(
        data_dir=tmp_path,
        api_token="t",
        max_upload_mb=10,
        chat_enabled=True,
        llm_router_url="http://example.test:8082/v1",
    )
    with pytest.raises(ProviderError, match="invalid local LLM URL"):
        build_provider(PRESETS[0], None, None, None, bad)
