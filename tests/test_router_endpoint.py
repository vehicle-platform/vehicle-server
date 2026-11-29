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
from vehicle_server.chat.llm import OpenAiCompatLlm
from vehicle_server.chat.providers.base import ProviderError
from vehicle_server.chat.providers.factory import build_provider
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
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


def _down_router(kind: str) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        if kind == "connect":
            raise httpx.ConnectError("connection refused", request=request)
        if kind == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(503, json={"error": "loading model"})

    return handler


@pytest.mark.parametrize("kind", ["connect", "timeout", "503"])
def test_router_endpoint_down_falls_back_to_keywords_and_keeps_the_guard(
    kind: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead VEHICLE_LLM_ROUTER_URL costs the LLM tool choice only: the keyword plan answers,
    the phraser endpoint still works and an ECU-write request is still refused."""
    from vehicle_server.chat import router as keyword_router
    from vehicle_server.chat.models import ChatRequest
    from vehicle_server.chat.service import ChatService

    from .chat_fakes import FakeToolRunner

    # The deterministic router rules cover every keyword stem today, so a router-rule miss that
    # still has a keyword hit is simulated: this is the path where the LLM tool choice runs.
    monkeypatch.setattr(keyword_router, "route", lambda *_a, **_k: None)
    router_calls: list[dict[str, Any]] = []
    phraser_calls: list[dict[str, Any]] = []
    router_handler = _down_router(kind)

    def router(request: httpx.Request) -> httpx.Response:
        router_calls.append(json.loads(request.content))
        return router_handler(request)

    def phraser(request: httpx.Request) -> httpx.Response:
        phraser_calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Phrased."}}]})

    tool_calls: list[tuple[str, dict[str, Any]]] = []

    def call_tool(name: str, args: dict[str, Any]) -> Any:
        tool_calls.append((name, args))
        return {"faults": []}

    list_tool = ToolSpec(
        "list_fault_catalog",
        "List the fault catalog.",
        {"type": "object", "properties": {}},
    )

    async def _run() -> tuple[Any, Any, str]:
        router_llm = OpenAiCompatLlm(
            "http://127.0.0.1:8082/v1",
            "router-1b",
            5.0,
            client=httpx.AsyncClient(transport=httpx.MockTransport(router)),
        )
        phrase_llm = OpenAiCompatLlm(
            "http://127.0.0.1:8081/v1",
            "phraser",
            5.0,
            client=httpx.AsyncClient(transport=httpx.MockTransport(phraser)),
        )
        provider = OpenAICompatibleProvider(
            phrase_llm, "phraser", static_models=True, router_llm=router_llm
        )
        service = ChatService(provider, lambda _tok: FakeToolRunner([list_tool], call_tool))
        try:
            answered = await service.answer(
                ChatRequest(message="motor lambası yanıyor mu"), token="tok"
            )
            refused = await service.answer(
                ChatRequest(message="Write a new calibration into the ECU."), token="tok"
            )
            phrased = await provider.phrase([{"role": "user", "content": "hi"}])
        finally:
            await service.aclose()
        return answered, refused, phrased

    with caplog.at_level("WARNING", logger="vehicle_server.chat.planner"):
        answered, refused, phrased = asyncio.run(_run())

    # 1. The keyword plan answered; the router saw the failed choice and nothing else.
    assert answered.tool is not None and answered.tool.name == "list_fault_catalog"
    assert answered.source == "llm" and answered.answer == "Phrased."  # phrased by the phraser
    assert answered.tool_choice is not None
    assert answered.tool_choice.outcome == "error" and answered.tool_choice.fallback is True
    assert router_calls and all("response_format" in c for c in router_calls)
    # 2. The phraser endpoint still works (and never received the routing call).
    assert phrased == "Phrased."
    assert len(phraser_calls) == 2  # the answer's phrasing + the direct call, nothing routed
    assert all(c["model"] == "phraser" and "response_format" not in c for c in phraser_calls)
    # 3. A refused request stays refused: no router call, no tool call.
    assert refused.source == "template" and refused.tool is None
    assert tool_calls == [("list_fault_catalog", {})]
    assert len([c for c in router_calls if "ECU" in json.dumps(c)]) == 0
    # 4. The failure is logged at warning, without the rider's text.
    warned = [r for r in caplog.records if r.levelname == "WARNING"]
    assert warned and all("lambası" not in r.getMessage() for r in warned)
