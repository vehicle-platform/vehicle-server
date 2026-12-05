"""T79: every structured model reply is constrained at the source and validated server-side.

The only structured call is the tool choice; every other model call is free prose (filtered by
`output_ok`). The grammar (local) and the validator (all providers) read the same tool schema.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from vehicle_server.chat import planner
from vehicle_server.chat.breaker import COUNTED_KINDS
from vehicle_server.chat.llm import OpenAiCompatLlm
from vehicle_server.chat.planner import InvalidChoice, Plan, parse_choice
from vehicle_server.chat.providers.anthropic_provider import AnthropicProvider
from vehicle_server.chat.providers.base import ProviderError
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider

from .test_chat_grammar import TOOLS, _valid

BY_NAME = {t.name: t for t in TOOLS}

# (choice, expected). The grammar and the validator must agree on every row.
CHOICES: list[tuple[dict[str, Any], bool]] = [
    ({"tool": "get_data_card", "arguments": {"topic": "coolant"}}, True),
    ({"tool": "get_data_card", "arguments": {"topic": "oil"}}, False),  # not in the enum
    ({"tool": "get_data_card", "arguments": {}}, False),  # required missing
    ({"tool": "search_knowledge", "arguments": {"query": "fan", "k": 3}}, True),
    ({"tool": "search_knowledge", "arguments": {"query": "fan", "k": 11}}, False),  # maximum
    ({"tool": "search_knowledge", "arguments": {"query": "fan", "k": 0}}, False),  # minimum
    ({"tool": "search_knowledge", "arguments": {"query": "x" * 501}}, False),  # maxLength
    ({"tool": "get_timeseries_slice", "arguments": {"session_id": "s", "signals": ["a"]}}, True),
    (
        {"tool": "get_timeseries_slice", "arguments": {"session_id": "s", "signals": ["a"] * 21}},
        False,
    ),  # maxItems
    ({"tool": "get_timeseries_slice", "arguments": {"session_id": "s", "signals": [1]}}, False),
    ({"tool": "made_up_tool", "arguments": {}}, False),
    ({"tool": "list_sessions", "arguments": {}}, True),
    ({"tool": None, "arguments": {}}, True),
]


def _accepted(choice: dict[str, Any]) -> bool:
    try:
        parse_choice(json.dumps(choice), BY_NAME, None)
    except InvalidChoice:
        return False
    return True


@pytest.mark.parametrize(("choice", "expected"), CHOICES)
def test_grammar_and_validator_agree(choice: dict[str, Any], expected: bool) -> None:
    schema = planner.build_grammar_schema(TOOLS)
    assert _valid(schema, choice) is expected
    assert _accepted(choice) is expected


def _openai(reply: dict[str, Any], bodies: list[dict[str, Any]], llama: bool) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatibleProvider(
        OpenAiCompatLlm("http://llm", "m", 5.0, client=client, cache_prompt=llama)
    )


@pytest.mark.parametrize("llama", [True, False])
def test_openai_compatible_rejects_schema_invalid_choice(llama: bool) -> None:
    """A cloud reply that breaks the tool schema is a bad_response, never a partial plan."""
    bodies: list[dict[str, Any]] = []
    provider = _openai({"tool": "get_data_card", "arguments": {"topic": "oil"}}, bodies, llama)
    with pytest.raises(ProviderError) as err:
        asyncio.run(provider.choose_tool(TOOLS, "how is the oil", None))
    assert err.value.kind == "bad_response"
    assert bodies[0]["response_format"]["type"] == "json_schema"  # constrained at the source


def test_anthropic_rejects_schema_invalid_choice_and_sends_schema() -> None:
    calls: list[dict[str, Any]] = []

    class Messages:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            reply = {"tool": "search_knowledge", "arguments_json": '{"query": "a", "k": 99}'}
            block = SimpleNamespace(type="text", text=json.dumps(reply))
            return SimpleNamespace(stop_reason="end_turn", content=[block], model="m")

    sdk = SimpleNamespace(messages=Messages(), beta=SimpleNamespace(messages=Messages()))
    provider = AnthropicProvider("k", "claude-haiku-4-5", client=sdk)
    with pytest.raises(ProviderError) as err:
        asyncio.run(provider.choose_tool(TOOLS, "find fan docs", None))
    assert err.value.kind == "bad_response"
    fmt = calls[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["schema"]["properties"]["tool"]["enum"][-1] == "none"


def test_invalid_choice_falls_back_to_the_keyword_plan() -> None:
    class Bad:
        async def choose_tool(self, *a: Any, **k: Any) -> Plan | None:
            raise ProviderError("unusable tool choice", "bad_response")

    plan = asyncio.run(
        planner.choose_tool([Bad()], TOOLS, "list my rides", None)  # type: ignore[list-item]
    )
    assert plan is not None and plan.tool == "list_sessions"  # the keyword path answers


def test_bad_output_is_not_a_breaker_failure() -> None:
    assert "bad_response" not in COUNTED_KINDS


def test_prose_calls_carry_no_constraint() -> None:
    bodies: list[dict[str, Any]] = []
    provider = _openai({"x": 1}, bodies, True)
    asyncio.run(provider.phrase([{"role": "user", "content": "hi"}]))
    assert "response_format" not in bodies[0]
