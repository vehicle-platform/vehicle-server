"""T59 (Ride LLM stage 1): the closed per-tool choice schema that llama-server compiles to a
GBNF grammar, and which provider sends it."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from vehicle_server.chat import planner
from vehicle_server.chat.llm import OpenAiCompatLlm
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
from vehicle_server.chat.runner import ToolSpec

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
