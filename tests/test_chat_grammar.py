"""T59 (Ride LLM stage 1): the closed per-tool choice schema that llama-server compiles to a
GBNF grammar, and which provider sends it."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from vehicle_server import config
from vehicle_server.chat import planner, wiring
from vehicle_server.chat.eval import report, scoring, spec
from vehicle_server.chat.llm import OpenAiCompatLlm
from vehicle_server.chat.models import ChatRequest
from vehicle_server.chat.providers.base import ProviderError
from vehicle_server.chat.providers.factory import build_provider
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
from vehicle_server.chat.providers.presets import PRESETS
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.chat.service import ChatService

from . import chat_request_literals
from .chat_fakes import FakeToolRunner

# Shapes as vehicle-mcp publishes them (specs.py: trimmed pydantic schemas, enums, bounds).
TOOLS = [
    ToolSpec(
        "get_data_card",
        "The ride's numbers for a topic.",
        {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "enum": ["coolant", "battery"]},
                "session_id": {"type": "string", "description": "Omit for the latest ride."},
            },
            "required": ["topic"],
        },
    ),
    ToolSpec(
        "search_knowledge",
        "Search docs.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 500},
                "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            },
            "required": ["query"],
        },
    ),
    ToolSpec(
        "get_timeseries_slice",
        "Raw samples.",
        {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "signals": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
            },
            "required": ["session_id", "signals"],
        },
    ),
    ToolSpec("list_sessions", "List rides.", {"type": "object", "properties": {}}),
]


def _valid(schema: dict[str, Any], value: Any) -> bool:
    """A minimal JSON-schema check of the keywords build_grammar_schema emits."""
    if "anyOf" in schema:
        return any(_valid(s, value) for s in schema["anyOf"])
    if "const" in schema:
        return bool(value == schema["const"])
    if "enum" in schema:
        return value in schema["enum"]
    kind = schema.get("type")
    if kind == "null":
        return value is None
    if kind == "string":
        return isinstance(value, str) and len(value) <= schema.get("maxLength", len(value))
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if kind == "integer" and not isinstance(value, int):
            return False
        return bool(schema.get("minimum", value) <= value <= schema.get("maximum", value))
    if kind == "array":
        return (
            isinstance(value, list)
            and len(value) <= schema.get("maxItems", len(value))
            and all(_valid(schema["items"], v) for v in value)
        )
    if kind == "object":
        if not isinstance(value, dict):
            return False
        props = schema.get("properties")
        if props is None:
            return True  # open object
        if any(r not in value for r in schema.get("required", [])):
            return False
        if schema.get("additionalProperties") is False and any(k not in props for k in value):
            return False
        return all(_valid(props[k], v) for k, v in value.items() if k in props)
    return True


def test_one_variant_per_tool_sorted_plus_no_tool() -> None:
    schema = planner.build_grammar_schema(TOOLS[::-1])
    names = [v["properties"]["tool"].get("const") for v in schema["anyOf"]]
    assert names == [
        "get_data_card",
        "get_timeseries_slice",
        "list_sessions",
        "search_knowledge",
        None,
    ]
    assert schema["anyOf"][-1]["properties"]["tool"] == {"type": "null"}
    for variant in schema["anyOf"]:
        assert list(variant["properties"]) == ["tool", "arguments"]  # the name comes first
        assert variant["additionalProperties"] is False
    assert schema == planner.build_grammar_schema(TOOLS)  # byte-stable whatever the order


def test_arguments_are_closed_and_bounded() -> None:
    by_name = {
        v["properties"]["tool"].get("const"): v
        for v in planner.build_grammar_schema(TOOLS)["anyOf"]
    }
    card = by_name["get_data_card"]["properties"]["arguments"]
    assert card["properties"]["topic"] == {"enum": ["coolant", "battery"]}
    assert card["properties"]["session_id"] == {
        "type": "string",
        "maxLength": planner.GRAMMAR_MAX_STRING,
    }
    assert card["required"] == ["topic"] and card["additionalProperties"] is False
    search = by_name["search_knowledge"]["properties"]["arguments"]["properties"]
    assert search["query"]["maxLength"] == planner.GRAMMAR_MAX_STRING  # 500 is capped
    assert search["k"] == {"type": "integer", "minimum": 1, "maximum": 10}
    signals = by_name["get_timeseries_slice"]["properties"]["arguments"]["properties"]["signals"]
    assert signals["maxItems"] == planner.GRAMMAR_MAX_ITEMS  # 20 is capped
    assert by_name["list_sessions"]["properties"]["arguments"]["properties"] == {}


def test_choices_the_planner_accepts_fit_the_grammar() -> None:
    schema = planner.build_grammar_schema(TOOLS)
    good = [
        {"tool": "get_data_card", "arguments": {"topic": "coolant"}},
        {"tool": "search_knowledge", "arguments": {"query": "fan", "k": 3}},
        {"tool": "get_timeseries_slice", "arguments": {"session_id": "s", "signals": ["did.f40d"]}},
        {"tool": "list_sessions", "arguments": {}},
        {"tool": None, "arguments": {}},
    ]
    for choice in good:
        assert _valid(schema, choice), choice
    bad = [
        {"tool": "get_data_card", "arguments": {"topic": "oil"}},  # not in the enum
        {"tool": "get_data_card", "arguments": {}},  # required topic missing
        {"tool": "get_data_card", "arguments": {"topic": "coolant", "extra": 1}},
        {"tool": "search_knowledge", "arguments": {"query": "fan", "k": 11}},
        {"tool": "made_up_tool", "arguments": {}},
        {"tool": None, "arguments": {"topic": "coolant"}},
        {"tool": "list_sessions"},
    ]
    for choice in bad:
        assert not _valid(schema, choice), choice


def test_unexpressible_arguments() -> None:
    nested = {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}
    optional = ToolSpec("t", "x", {"properties": {"a": {"type": "string"}, "deep": nested}})
    required = ToolSpec("u", "x", {"properties": {"deep": nested}, "required": ["deep"]})
    by_name = {
        v["properties"]["tool"].get("const"): v["properties"]["arguments"]
        for v in planner.build_grammar_schema([optional, required])["anyOf"]
    }
    assert list(by_name["t"]["properties"]) == ["a"]  # the optional one is left out
    assert by_name["u"] == {"type": "object"}  # a required one leaves the object open


def _capture(cache_prompt: bool) -> tuple[OpenAiCompatLlm, list[dict[str, Any]]]:
    bodies: list[dict[str, Any]] = []
    reply = json.dumps({"tool": "list_sessions", "arguments": {}})

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAiCompatLlm("http://llm", "m", 5.0, client=client, cache_prompt=cache_prompt), bodies


def _sent_schema(
    provider: OpenAICompatibleProvider, bodies: list[dict[str, Any]]
) -> dict[str, Any]:
    plan = asyncio.run(provider.choose_tool(TOOLS, "list my rides", None))
    assert plan is not None and plan.tool == "list_sessions"
    schema: dict[str, Any] = bodies[-1]["response_format"]["json_schema"]["schema"]
    return schema


def test_llama_server_gets_the_grammar_and_distributors_the_name_schema() -> None:
    llm, bodies = _capture(cache_prompt=True)
    assert llm.is_llama_server
    assert _sent_schema(OpenAICompatibleProvider(llm), bodies) == planner.build_grammar_schema(
        TOOLS
    )

    llm, bodies = _capture(cache_prompt=False)
    expected = planner.build_schema(sorted(t.name for t in TOOLS))
    assert _sent_schema(OpenAICompatibleProvider(llm), bodies) == expected

    llm, bodies = _capture(cache_prompt=True)  # an explicit flag wins
    assert _sent_schema(OpenAICompatibleProvider(llm, tool_grammar=False), bodies) == expected
    llm, bodies = _capture(cache_prompt=False)
    assert _sent_schema(
        OpenAICompatibleProvider(llm, tool_grammar=True), bodies
    ) == planner.build_grammar_schema(TOOLS)


def test_tool_grammar_setting_loads_and_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("VEHICLE_LLM_TOOL_GRAMMAR", raising=False)
    assert config.load_settings().llm_tool_grammar == "auto"
    assert config.tool_grammar_flag("auto") is None

    for raw, expected, flag in [
        ("auto", "auto", None),
        ("ON", "on", True),
        (" off ", "off", False),
    ]:
        monkeypatch.setenv("VEHICLE_LLM_TOOL_GRAMMAR", raw)
        loaded = config.load_settings()
        assert loaded.llm_tool_grammar == expected
        assert config.tool_grammar_flag(loaded.llm_tool_grammar) is flag

    monkeypatch.setenv("VEHICLE_LLM_TOOL_GRAMMAR", "sometimes")
    with pytest.raises(ValueError, match="VEHICLE_LLM_TOOL_GRAMMAR"):
        config.load_settings()


def _capture_raw_bytes(
    monkeypatch: pytest.MonkeyPatch,
    settings: config.Settings,
    via_preset: bool,
) -> bytes:
    """Capture the exact HTTP request bytes sent to llama-server by wiring or local preset."""
    captured: list[bytes] = []
    reply = json.dumps({"tool": "list_sessions", "arguments": {}})

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    real_client = httpx.AsyncClient
    with monkeypatch.context() as mp:
        mp.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
        )

        async def _run() -> None:
            if via_preset:
                provider = build_provider(PRESETS[0], None, None, None, settings)
                try:
                    plan = await provider.choose_tool(TOOLS, "show me something", None)
                    assert plan is not None and plan.tool == "list_sessions"
                finally:
                    await provider.aclose()
            else:
                service = wiring.build_chat_service(settings)
                try:
                    plan = await service._default.choose_tool(TOOLS, "show me something", None)
                    assert plan is not None and plan.tool == "list_sessions"
                finally:
                    await service.aclose()

        asyncio.run(_run())
    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize("via_preset", [False, True])
def test_setting_auto_on_off_wired_to_local_path_and_preset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, via_preset: bool
) -> None:
    """`auto` and `on` send the pinned literal body (chat_request_literals, captured from the code
    before the setting existed); `off` uses build_schema."""
    pinned = chat_request_literals.CHOOSE_FOUR_TOOLS
    base = config.Settings(data_dir=tmp_path, api_token="t", max_upload_mb=10, chat_enabled=True)

    auto_bytes = _capture_raw_bytes(monkeypatch, base, via_preset)
    assert json.loads(auto_bytes) == pinned

    on_settings = config.Settings(
        data_dir=tmp_path, api_token="t", max_upload_mb=10, chat_enabled=True, llm_tool_grammar="on"
    )
    on_bytes = _capture_raw_bytes(monkeypatch, on_settings, via_preset)
    assert json.loads(on_bytes) == pinned
    assert json.loads(on_bytes)["response_format"]["json_schema"][
        "schema"
    ] == planner.build_grammar_schema(TOOLS)

    off_settings = config.Settings(
        data_dir=tmp_path,
        api_token="t",
        max_upload_mb=10,
        chat_enabled=True,
        llm_tool_grammar="off",
    )
    off_bytes = _capture_raw_bytes(monkeypatch, off_settings, via_preset)
    assert json.loads(off_bytes) != pinned
    assert json.loads(off_bytes)["response_format"]["json_schema"][
        "schema"
    ] == planner.build_schema(sorted(t.name for t in TOOLS))


def test_tool_choice_telemetry_arg_validity_invalid_fallback_and_eval_report() -> None:
    """ChatService records ToolChoiceStats and chat-eval aggregates arg validity and fallback."""
    replies = [
        # 1. Valid tool choice with unchanged args
        (
            json.dumps({"tool": "get_data_card", "arguments": {"topic": "coolant"}}),
            {
                "prompt_n": 100,
                "cache_n": 50,
                "prompt_ms": 20.0,
                "predicted_ms": 30.0,
                "predicted_n": 12,
            },
        ),
        # 2. Valid tool choice but extra unknown arg stripped by sanitize_arguments
        (
            json.dumps({"tool": "get_data_card", "arguments": {"topic": "coolant", "extra": 99}}),
            {
                "prompt_n": 100,
                "cache_n": 50,
                "prompt_ms": 25.0,
                "predicted_ms": 35.0,
                "predicted_n": 16,
            },
        ),
        # 3. Invalid choice (unknown tool) -> keyword fallback on "summary" -> none here
        (
            json.dumps({"tool": "invented_tool", "arguments": {}}),
            {
                "prompt_n": 100,
                "cache_n": 50,
                "prompt_ms": 15.0,
                "predicted_ms": 20.0,
                "predicted_n": 8,
            },
        ),
    ]
    idx = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "response_format" not in body:
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-1.5b",
                    "choices": [{"message": {"content": "Coolant max was 85 degC."}}],
                    "timings": {
                        "prompt_n": 40,
                        "cache_n": 10,
                        "prompt_ms": 10.0,
                        "predicted_ms": 15.0,
                        "predicted_n": 7,
                    },
                },
            )
        text, timings = replies[idx["n"]]
        idx["n"] += 1
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-1.5b",
                "choices": [{"message": {"content": text}}],
                "timings": timings,
            },
        )

    def call_tool(name: str, _args: dict[str, Any]) -> Any:
        if name == "get_data_card":
            return {
                "topic": "coolant",
                "values": [{"name": "coolant_temp_max", "value": 85.0, "unit": "degC"}],
            }
        return {}

    async def _run() -> list[dict[str, Any]]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        llm = OpenAiCompatLlm("http://llm", "qwen", 5.0, client=client, cache_prompt=True)
        service = ChatService(
            OpenAICompatibleProvider(llm, "qwen", static_models=True),
            lambda _tok: FakeToolRunner(TOOLS, call_tool),
        )
        out = []
        try:
            for msg in (
                "tell me something ambiguous one",
                "tell me something ambiguous two",
                "tell me something ambiguous three",
            ):
                resp = await service.answer(ChatRequest(message=msg, locale="en"), token="tok")
                out.append(resp.model_dump())
        finally:
            await service.aclose()
        return out

    bodies = asyncio.run(_run())
    assert bodies[0]["tool_choice"]["outcome"] == "ok"
    assert bodies[0]["tool_choice"]["args_unchanged"] is True
    assert bodies[0]["tool_choice"]["predicted_n"] == 12
    assert bodies[0]["timings"]["predicted_n"] == 19  # 12 tool-choice + 7 phrasing

    assert bodies[1]["tool_choice"]["outcome"] == "ok"
    assert bodies[1]["tool_choice"]["args_unchanged"] is False
    assert bodies[1]["tool_choice"]["predicted_n"] == 16

    assert bodies[2]["tool_choice"]["outcome"] == "invalid"
    assert bodies[2]["tool_choice"]["args_unchanged"] is False

    item = next(i for i in spec.load("en").items if i.id == "scope-1")
    scores = [scoring.score_response(item, b, 50, "en") for b in bodies]
    agg = scoring.aggregate(scores)
    tc = agg["tool_choice"]
    assert tc["calls"] == 3
    assert tc["valid_args"] == 1 and tc["args_checked"] == 3
    assert tc["arg_validity_rate"] == pytest.approx(1 / 3)
    assert tc["invalid_choices"] == 1 and tc["invalid_rate"] == pytest.approx(1 / 3)
    assert tc["prompt_n"] == 300 and tc["cache_n"] == 150 and tc["predicted_n"] == 36
    assert agg["timings"]["predicted_n"] == 50  # 36 tool-choice + 14 phrasing

    md = report.markdown(
        {
            "meta": {"suite": "dev", "locale": "en", "models_seen": ["qwen2.5-1.5b"]},
            "scores": agg,
            "items": [s.__dict__ for s in scores],
        },
        "Grammar test",
    )
    assert "tool-choice argument validity" in md
    assert "tool-choice latency p50 / p95" in md
    assert "| tool-choice invalid / provider error / keyword fallback | 33% (1/3) / 0/3 /" in md


def test_choice_scratch_is_cleared_between_providers() -> None:
    """Provider 1 returns an invalid choice, provider 2 fails on transport: the outcome is
    'error', not the earlier provider's 'invalid'."""

    class _InvalidThenFail:
        async def choose_tool(
            self, tools: list[ToolSpec], message: str, session_id: str | None, context: str = ""
        ) -> planner.Plan | None:
            try:
                planner.parse_choice('{"tool": "invented", "arguments": {}}', {}, session_id)
            except planner.InvalidChoice as exc:
                raise ProviderError(f"unusable tool choice: {exc}", "bad_response") from None
            return None

    class _TransportError:
        async def choose_tool(
            self, tools: list[ToolSpec], message: str, session_id: str | None, context: str = ""
        ) -> planner.Plan | None:
            raise ProviderError("connection refused", "network")

    bucket: dict[str, Any] = {}
    token = planner.REPORTED_CHOICE.set(bucket)
    try:
        plan = asyncio.run(
            planner.choose_tool(
                [_InvalidThenFail(), _TransportError()],  # type: ignore[list-item]
                TOOLS,
                "tell me something ambiguous",
                None,
            )
        )
    finally:
        planner.REPORTED_CHOICE.reset(token)
    assert plan is None
    assert bucket["outcome"] == "error"
    assert "invalid" not in bucket and "args_unchanged" not in bucket


def test_sum_predicted_ignores_missing_counters() -> None:
    from vehicle_server.chat.models import sum_predicted

    assert sum_predicted([]) is None
    assert sum_predicted([None, None]) is None
    assert sum_predicted([None, 7, 0, 5]) == 12
    assert sum_predicted([True, "9", 3]) == 3  # only real ints count
