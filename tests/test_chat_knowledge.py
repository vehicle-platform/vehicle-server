"""Cited knowledge answers in `/chat` (D-132 item 2c): routing, sources, refusal, filters."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from vehicle_server import i18n
from vehicle_server.chat import answers, knowledge
from vehicle_server.chat.carry import Carry
from vehicle_server.chat.models import ChatRequest, ChatResponse, ModelUsed
from vehicle_server.chat.router import route
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.chat.service import ChatService

GOOD = 0.031
WEAK = 0.0164  # one retrieval list alone


def _hit(
    rank: int,
    score: float,
    *,
    section: str = "Cold start",
    text: str = "Let the engine idle for 30 seconds before riding off.",
    kind: str = "doc",
    fault_id: str | None = None,
) -> dict[str, Any]:
    hit: dict[str, Any] = {
        "rank": rank,
        "score": score,
        "kind": kind,
        "locale": "en",
        "license": "MIT",
        "citation": {
            "source": "ideas/manual.md",
            "title": "Manual",
            "section": section,
            "url_or_path": "ideas/manual.md",
        },
        "snippet": {"untrusted_text": text},
    }
    if fault_id:
        hit["fault_id"] = fault_id
    return hit


def _result(hits: list[dict[str, Any]], available: bool = True) -> dict[str, Any]:
    if not available:
        return {"kind": "knowledge_search", "available": False, "reason": "no index"}
    return {"kind": "knowledge_search", "available": True, "hits": hits, "note": "References."}


class _Llm:
    def __init__(self, phrase: str) -> None:
        self.phrase = phrase
        self.phrased: list[str] = []

    async def complete(self, messages: Any, *, schema: Any = None, max_tokens: int = 300) -> str:
        if schema is not None:
            return '{"tool": null, "arguments": {}}'
        self.phrased.append(messages[-1]["content"])
        return self.phrase

    async def aclose(self) -> None:
        pass


class _Runner:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolSpec]:
        schema = {
            "properties": {
                "query": {"type": "string"},
                "locale": {"type": "string"},
                "k": {"type": "integer"},
            },
            "required": ["query"],
        }
        return [ToolSpec("search_knowledge", "search", schema)]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        return self.result

    async def aclose(self) -> None:
        pass


def _ask(
    message: str, result: dict[str, Any], phrase: str = "unused", locale: Any = "en"
) -> tuple[ChatResponse, _Llm, _Runner]:
    llm = _Llm(phrase)
    runner = _Runner(result)
    ref = ModelUsed(provider_id="local", label="local", model="qwen2.5-7b-instruct")
    service = ChatService(llm, lambda _t: runner, ref)  # type: ignore[arg-type]
    response = asyncio.run(
        service.answer(ChatRequest(message=message, locale=locale), "tok", carry=Carry())
    )
    return response, llm, runner


@pytest.mark.parametrize(
    ("message", "locale"),
    [
        ("How does a slipper clutch work?", "en"),
        ("Explain engine braking", "en"),
        ("What is the difference between ABS and CBS?", "en"),
        ("ABS fren sistemi nasıl çalışır?", "tr"),
        ("ABS ile CBS arasındaki fark nedir", "tr"),
    ],
)
def test_router_sends_explanatory_questions_to_the_library(message: str, locale: Any) -> None:
    plan = route(message, {"search_knowledge"}, locale=locale)
    assert plan is not None and plan.tool == "search_knowledge" and plan.focus == "knowledge"
    assert plan.arguments == {"query": message, "locale": locale, "k": 3}


@pytest.mark.parametrize(
    ("message", "tool"),
    [
        ("How was my last ride?", "get_ride_summary"),
        ("How fast did I go?", "compute_signal_stats"),
        ("What is the battery voltage?", "compute_signal_stats"),
        ("Aküm nasıl", "compute_signal_stats"),
    ],
)
def test_live_data_questions_keep_their_tool(message: str, tool: str) -> None:
    names = {"search_knowledge", "get_ride_summary", "compute_signal_stats"}
    plan = route(message, names, locale="tr" if "Aküm" in message else "en")
    assert plan is not None and plan.tool == tool


def test_router_skips_the_rule_without_the_tool() -> None:
    assert route("How does a slipper clutch work?", {"get_ride_summary"}) is None


def test_select_keeps_top_three_above_the_floor_and_shortens() -> None:
    long_text = "word " * 100
    result = _result(
        [
            _hit(1, GOOD, section="A", text=long_text),
            _hit(2, WEAK, section="B"),
            _hit(3, GOOD, section="C"),
            _hit(4, GOOD, section="D"),
            _hit(5, GOOD, section="E"),
        ]
    )
    trimmed, sources = knowledge.select(result)
    assert [s.title for s in sources] == ["A", "C", "D"]
    assert all(len(s.snippet) <= knowledge.MAX_SNIPPET_CHARS for s in sources)
    assert len(trimmed["hits"]) == 3
    assert sources[0].id == "ideas/manual.md#A" and sources[0].score == GOOD


def test_select_drops_data_only_and_empty_snippets_and_uses_fault_ids() -> None:
    result = _result(
        [
            _hit(1, GOOD, kind="data_only"),
            _hit(2, GOOD, text="  "),
            _hit(3, GOOD, kind="fault", fault_id="ENG-001", text="Valve tick at idle."),
        ]
    )
    _, sources = knowledge.select(result)
    assert [s.id for s in sources] == ["ENG-001"]


def test_select_passes_an_unavailable_library_through() -> None:
    result = _result([], available=False)
    assert knowledge.select(result) == (result, [])


def test_answer_cites_sources_and_phrases_from_the_passages() -> None:
    result = _result([_hit(1, GOOD), _hit(2, GOOD, section="Warm up")])
    phrase = "Let the engine idle for 30 seconds before you ride off."
    response, llm, runner = _ask("How do I start a cold engine?", result, phrase)
    assert response.source == "llm" and response.answer == phrase
    assert runner.calls[0][0] == "search_knowledge"
    assert [s.title for s in response.sources] == ["Cold start", "Warm up"]
    assert response.tool is not None and response.tool.name == "search_knowledge"
    assert (
        "Cold start" in llm.phrased[0] and answers.fixed("knowledge_task", "en") in llm.phrased[0]
    )


def test_invented_number_falls_back_to_the_template_with_sources() -> None:
    result = _result([_hit(1, GOOD)])
    response, _, _ = _ask("How do I start a cold engine?", result, "Idle it for 45 seconds.")
    assert response.source == "template"
    assert "30" in response.answer and "45" not in response.answer
    assert len(response.sources) == 1


def test_no_passage_above_the_floor_refuses_without_asking_the_model() -> None:
    response, llm, _ = _ask("How does a flux capacitor work?", _result([_hit(1, WEAK)]), "guess")
    assert response.source == "template" and response.model is None
    assert response.sources == [] and llm.phrased == []
    assert response.answer == answers.fixed("knowledge_none", "en")
    assert "nothing" in response.answer.lower()


def test_unavailable_library_is_a_fixed_sentence_without_sources() -> None:
    response, llm, _ = _ask("How does ABS work?", _result([], available=False), "guess")
    assert response.sources == [] and llm.phrased == []
    assert response.answer == answers.fixed("knowledge_unavailable", "en")


def test_turkish_question_gets_a_turkish_refusal_and_cited_answer() -> None:
    none_resp, _, runner = _ask("ABS fren sistemi nasıl çalışır?", _result([]), "x", "tr")
    assert runner.calls[0][1]["locale"] == "tr"
    assert none_resp.answer == i18n.load_chat("tr")["answers"]["knowledge_none"]
    result = _result([_hit(1, GOOD, section="ABS basics", text="ABS prevents wheel lock-up.")])
    response, _, _ = _ask(
        "ABS fren sistemi nasıl çalışır?", result, "ABS tekerleğin kilitlenmesini önler.", "tr"
    )
    assert response.source == "llm" and [s.title for s in response.sources] == ["ABS basics"]


def test_other_answers_have_no_sources() -> None:
    assert ChatResponse(answer="a", source="template", elapsed_ms=0).sources == []
