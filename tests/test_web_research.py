"""D-131 item 4: cited web research in explain mode (consent, allow-list query, citations,
number guard, limits). Fakes are the shared ones of test_assistant / test_chat_explain."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vehicle_server import assistant_api
from vehicle_server.chat import research
from vehicle_server.chat.carry import Carry
from vehicle_server.chat.models import ChatRequest, ModelUsed
from vehicle_server.chat.providers.anthropic_provider import AnthropicProvider
from vehicle_server.chat.providers.base import ProviderError, WebResearcher
from vehicle_server.chat.service import ChatService
from vehicle_server.llm_settings import LlmSettingsStore

from .test_assistant import KEY, FakeProvider, FakeSdk, World, bearer, body, configure, msg
from .test_chat_explain import _Llm, _Runner, make_result

URL_A = "https://example.org/coolant-overheating"
URL_B = "https://example.net/fan-switch"
URL_X = "https://typed-by-the-model.example/page"
QUESTION = "Why did the coolant reach 118 °C?"
PROSE = "The coolant peaked at 118 °C, above your usual rides, with 7 stops."
WEB = "A fan that does not switch on is a common cause of high coolant temperature."


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def ref() -> ModelUsed:
    return ModelUsed(provider_id="anthropic", label="Anthropic Claude", model="claude-opus-5-5")


def hit(url: str, title: str = "Source") -> Any:
    return SimpleNamespace(type="web_search_result", url=url, title=title, encrypted_content="x")


def results(*items: Any) -> Any:
    return SimpleNamespace(type="web_search_tool_result", content=list(items))


def cited(text: str, *urls: str, quote: str = "a fan that does not switch on") -> Any:
    citations = [
        SimpleNamespace(type="web_search_result_location", url=u, title="t", cited_text=quote)
        for u in urls
    ]
    return SimpleNamespace(type="text", text=text, citations=citations)


def good_blocks() -> list[Any]:
    return [
        results(hit(URL_A, "Coolant overheating"), hit(URL_B, "Fan switch")),
        cited(WEB, URL_A, URL_B),
    ]


class Researcher(FakeProvider):
    """The shared scripted provider plus the `research` call; records what was sent."""

    def __init__(self, blocks: Any = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.blocks = blocks if blocks is not None else good_blocks()
        self.sent: list[tuple[list[dict[str, str]], int, int]] = []

    async def research(self, messages: Any, max_tokens: int, max_uses: int) -> list[Any]:
        self.sent.append((messages, max_tokens, max_uses))
        if isinstance(self.blocks, Exception):
            raise self.blocks
        if self.blocks == "hang":
            await asyncio.sleep(3600)
        return list(self.blocks)


def ask(
    researcher: Researcher | None,
    result: dict[str, Any] | None = None,
    message: str = QUESTION,
    phrase: str = PROSE,
) -> Any:
    provider = researcher or Researcher()
    provider.text = phrase
    service = ChatService(_Llm(phrase), lambda _t: _Runner(result or make_result()), ref())  # type: ignore[arg-type]
    return asyncio.run(
        service.answer(
            ChatRequest(message=message, locale="en"),
            "tok",
            primary=provider,
            primary_ref=ref(),
            carry=Carry(),
            researcher=researcher,
        )
    )


# --- 1. consent ----------------------------------------------------------------------------


def test_consent_is_off_by_default_and_round_trips(world: World) -> None:
    token, client = world.user(), world.client()
    assert (
        client.get("/assistant/provider", headers=bearer(token)).json()["consent_web_research"]
        is False
    )
    put = client.put("/assistant/provider", headers=bearer(token), json=body())  # field omitted
    assert put.json()["consent_web_research"] is False
    on = client.put(
        "/assistant/provider", headers=bearer(token), json=body(consent_web_research=True)
    )
    assert on.status_code == 200 and on.json()["consent_web_research"] is True
    assert (
        client.get("/assistant/provider", headers=bearer(token)).json()["consent_web_research"]
        is True
    )
    off = client.put("/assistant/provider", headers=bearer(token), json=body())
    assert off.json()["consent_web_research"] is False  # a client that omits it turns it off


def test_consent_needs_anthropic_and_user_tokens(world: World) -> None:
    token, client = world.user(), world.client()
    other = client.put(
        "/assistant/provider",
        headers=bearer(token),
        json=body(provider="openai", consent_web_research=True),
    )
    assert other.status_code == 422
    local = client.put(
        "/assistant/provider",
        headers=bearer(token),
        json={
            "provider": "local",
            "consent_cloud": False,
            "allow_position": False,
            "consent_web_research": True,
        },
    )
    assert local.status_code == 422
    junk = client.put(
        "/assistant/provider", headers=bearer(token), json=body(consent_web_research="maybe")
    )
    assert junk.status_code == 422
    assert client.get("/assistant/provider").status_code == 401


def test_existing_rows_migrate_to_off(tmp_path: Path) -> None:
    w = World(tmp_path)
    token = w.user()
    configure(w, token, consent_web_research=True)
    db = sqlite3.connect(w.settings.auth_db_path)
    # a database from before this setting: the column does not exist
    db.execute("ALTER TABLE user_llm_settings DROP COLUMN consent_web_research")
    db.commit()
    db.close()
    store = LlmSettingsStore(w.store)
    assert store.get("rider").consent_web_research is False  # read before any migrating write
    configure(w, token)
    assert store.get("rider").consent_web_research is False
    columns = {
        r[1]
        for r in sqlite3.connect(w.settings.auth_db_path).execute(
            "PRAGMA table_info(user_llm_settings)"
        )
    }
    assert "consent_web_research" in columns


def test_researcher_only_for_a_consenting_anthropic_user(world: World) -> None:
    token = world.user()
    app = world.app
    provider = Researcher()
    assert assistant_api.chat_researcher(app, "user:rider", None) is None
    configure(world, token)  # anthropic, consent off
    assert assistant_api.chat_researcher(app, "user:rider", provider) is None
    configure(world, token, consent_web_research=True)
    assert assistant_api.chat_researcher(app, "user:rider", provider) is provider
    assert assistant_api.chat_researcher(app, "user:rider", FakeProvider()) is None  # no search
    assert assistant_api.chat_researcher(app, "operator", provider) is None
    assert isinstance(provider, WebResearcher) and not isinstance(FakeProvider(), WebResearcher)


def test_without_research_the_requests_are_unchanged() -> None:
    sdk = FakeSdk(msg("Sürüş."), msg("Sürüş."))
    provider = AnthropicProvider("k", "claude-haiku-4-5", client=sdk)
    asyncio.run(provider.phrase([{"role": "user", "content": "q"}], 100))
    _, kwargs = sdk.calls[0]
    assert "tools" not in kwargs and set(kwargs) == {"model", "max_tokens", "messages"}
    plain = ask(None)  # no researcher: today's answer, no web part, no research call
    assert plain.answer == PROSE and "Sources" not in plain.answer


def test_provider_research_request_has_the_search_tool_and_only_that() -> None:
    sdk = FakeSdk(SimpleNamespace(stop_reason="end_turn", content=good_blocks()))
    provider = AnthropicProvider("k", "claude-haiku-4-5", client=sdk)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Question: q\nReading: r"},
    ]
    blocks = asyncio.run(provider.research(messages, 600, 2))
    assert len(blocks) == 2
    _, kwargs = sdk.calls[0]
    assert kwargs["tools"] == [{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}]
    assert kwargs["system"] == "sys" and kwargs["messages"] == messages[1:]
    assert "user_location" not in json.dumps(kwargs)


def test_provider_research_failures_are_provider_errors() -> None:
    for reply in (
        SimpleNamespace(stop_reason="refusal", content=[]),
        SimpleNamespace(stop_reason="pause_turn", content=good_blocks()),
    ):
        provider = AnthropicProvider("k", "claude-haiku-4-5", client=FakeSdk(reply))
        with pytest.raises(ProviderError):
            asyncio.run(provider.research([{"role": "user", "content": "q"}], 100, 2))


# --- 2. the query --------------------------------------------------------------------------


def test_query_holds_only_the_question_and_the_reading() -> None:
    result = make_result(references=True)
    result["position"] = {"lat": 41.0123456, "lon": 28.9765432}
    result["user"] = "alice.rider"
    result["device_id"] = "dev-secret-1"
    result["memory_facts"] = ["rides a red bike"]
    result["rider_note"] = {"untrusted_text": "my secret note"}
    result["conditions"].append({"name": "owner", "label": "Alice", "value": 1, "unit": None})
    researcher = Researcher()
    message = "Why did the coolant reach 118 °C on 20261120-101500-abcd at 41.012345, 28.976543?"
    ask(researcher, result, message)
    ((messages, tokens, uses),) = researcher.sent
    sent = json.dumps(messages)
    for secret in ("20261120", "abcd", "41.012", "28.976", "alice", "dev-secret", "red bike"):
        assert secret not in sent.lower()
    for secret in ("secret note", "Alice", "service manual", "Cooling fan"):
        assert secret not in sent
    user = messages[1]["content"]
    assert user.startswith("Question: Why did the coolant reach 118 °C on")
    assert "Reading: Coolant temperature" in user and "118 °C" in user
    assert uses == research.MAX_USES == 2 and tokens == research.MAX_TOKENS


def test_no_reading_or_empty_question_means_no_search() -> None:
    assert research.build_messages(QUESTION, {"kind": "explain_context"}, "en") is None
    assert research.build_messages("20261120-101500-abcd", make_result(), "en") is None


# --- 3. citations --------------------------------------------------------------------------


def test_answer_ends_with_cited_sources_from_result_blocks() -> None:
    response = ask(Researcher())
    assert response.source == "llm" and response.answer.startswith(PROSE)
    assert response.answer.endswith(f"- Coolant overheating: {URL_A}\n- Fan switch: {URL_B}")
    assert WEB in response.answer and "Sources:" in response.answer


def test_at_most_three_sources_and_titles_are_one_line() -> None:
    urls = [f"https://example.org/p{i}" for i in range(5)]
    blocks = [
        results(*(hit(u, f"Title {i}\nwith newline") for i, u in enumerate(urls))),
        cited(WEB, *urls),
    ]
    response = ask(Researcher(blocks))
    assert response.answer.count("\n- ") == 3 and "newline" in response.answer
    assert "\nwith" not in response.answer


def test_urls_the_model_typed_are_never_shown() -> None:
    typed = [results(hit(URL_A)), cited(WEB, URL_X)]  # cites a URL no result block has
    assert ask(Researcher(typed)).answer == PROSE
    inline = [results(hit(URL_A)), cited(f"{WEB} See {URL_X}", URL_A)]  # URL in the prose
    assert ask(Researcher(inline)).answer == PROSE
    mixed = [results(hit(URL_A)), cited(WEB, URL_A, URL_X)]
    answer = ask(Researcher(mixed)).answer
    assert URL_A in answer and URL_X not in answer


def test_no_citation_no_web_claim() -> None:
    uncited = [results(hit(URL_A)), SimpleNamespace(type="text", text=WEB, citations=None)]
    assert ask(Researcher(uncited)).answer == PROSE
    assert ask(Researcher([results(hit(URL_A))])).answer == PROSE
    assert ask(Researcher([])).answer == PROSE


# --- 4. guards -----------------------------------------------------------------------------


def test_numbers_may_come_from_the_result_or_a_cited_source_only() -> None:
    other = "Fans usually switch on near 101 degrees."
    ok = [results(hit(URL_A)), cited(other, URL_A, quote="fan on at 101 degrees")]
    assert "101" in ask(Researcher(ok)).answer  # in the cited source's returned text
    bad = [results(hit(URL_A)), cited(other, URL_A, quote="a fan that does not switch on")]
    assert ask(Researcher(bad)).answer == PROSE  # 101 is in neither
    from_result = [results(hit(URL_A)), cited("It reached 118 °C.", URL_A, quote="x")]
    assert "118" in ask(Researcher(from_result)).answer.split("\n\n", 1)[1]


def test_numbers_guard_cited_argument_is_an_extra_source_only() -> None:
    from vehicle_server.chat.numbers import numbers_grounded

    assert not numbers_grounded("It was 4242.", {"v": 1})
    assert numbers_grounded("It was 4242.", {"v": 1}, "en", ["about 4242 km"])
    assert not numbers_grounded("It was 4243.", {"v": 1}, "en", ["about 4242 km"])


def test_reassurance_in_web_text_is_dropped_and_stop_is_kept() -> None:
    reassure = [results(hit(URL_A)), cited("It is safe to ride on.", URL_A)]
    assert ask(Researcher(reassure)).answer == PROSE
    stop = make_result(stop=True)
    answer = ask(Researcher(), stop).answer
    base, web = answer.split("\n\n", 1)
    assert "stop" in base.lower() and "Sources:" in web  # the catalog sentence is untouched


@pytest.mark.parametrize(
    "message",
    ["How do I clear the coolant fault codes in the ECU?", "How can I reprogram the ECU map?"],
)
def test_ecu_change_questions_never_reach_search(message: str) -> None:
    researcher = Researcher()
    response = ask(researcher, message=message)
    assert researcher.sent == [] and "Sources:" not in response.answer


def test_refusal_guard_is_checked_again_at_the_search_step() -> None:
    researcher = Researcher()
    out = asyncio.run(
        research.web_background(researcher, "reset the ECU", make_result(), "en")  # type: ignore[arg-type]
    )
    assert out is None and researcher.sent == []


# --- 5. limits and fallbacks ---------------------------------------------------------------


@pytest.mark.parametrize("kind", ["refusal", "timeout", "auth", "upstream", "bad_response"])
def test_search_errors_fall_back_to_the_plain_answer(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    response = ask(Researcher(ProviderError(f"secret-token-{KEY}", kind)))
    assert response.answer == PROSE and response.source == "llm"
    assert KEY not in caplog.text and kind in caplog.text  # reason logged, no secret


def test_search_tool_error_block_and_unexpected_errors_fall_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    error = SimpleNamespace(type="web_search_tool_result_error", error_code="max_uses_exceeded")
    blocks = [SimpleNamespace(type="web_search_tool_result", content=error), cited(WEB, URL_A)]
    assert ask(Researcher(blocks)).answer == PROSE
    assert "max_uses_exceeded" in caplog.text
    assert ask(Researcher(RuntimeError("boom"))).answer == PROSE


def test_search_timeout_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(research, "TIMEOUT_S", 0.05)
    assert ask(Researcher("hang")).answer == PROSE


def test_template_answer_may_also_carry_the_web_part_but_never_without_prose_rights() -> None:
    # unavailable reading: nothing to explain, nothing to search
    gone = {"kind": "explain_context", "available": False, "reason": "none"}
    researcher = Researcher()
    assert "Sources:" not in ask(researcher, gone).answer and researcher.sent == []
