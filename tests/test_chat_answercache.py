"""T81: the per-user answer cache of LLM-phrased chat answers (fake clock, fake LLM)."""

from __future__ import annotations

import asyncio
import copy
import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.chat.answercache import AnswerCache, live_status, normalize_question
from vehicle_server.chat.carry import Carry
from vehicle_server.chat.models import ChatRequest, ModelUsed
from vehicle_server.chat.providers.base import ProviderError
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.chat.service import ChatService
from vehicle_server.chat.state import ConvState
from vehicle_server.chat.store import ChatStore
from vehicle_server.config import AnswerCacheConfig, Settings, load_settings

from .test_chat import SID, SUMMARY, TOOLS, FakeLlm, FakeRunner, choice
from .test_chat_stream import GOOD, StreamLlm, _chunks

QUESTION = "How was the ride, please?"


def _sync(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class World:
    def __init__(self, tmp_path: Path, **cfg: Any) -> None:
        self.clock = Clock()
        self.store = ChatStore(tmp_path / "chat.sqlite")
        self.config = AnswerCacheConfig(**cfg)
        self.cache = AnswerCache(self.store, self.config, self.clock)
        self.llm = FakeLlm(choice("get_ride_summary", session_id=SID), GOOD)
        self.runner = FakeRunner()

    def service(self, llm: Any = None, ref: ModelUsed | None = None) -> ChatService:
        kw: dict[str, Any] = {"answer_cache": self.cache}
        if ref is not None:
            kw["default_ref"] = ref
        return ChatService(llm or self.llm, lambda _t: self.runner, **kw)

    def phrases(self, llm: Any = None) -> int:
        return len([c for c in (llm or self.llm).calls if c["schema"] is None])

    async def ask(
        self,
        message: str = QUESTION,
        *,
        user: str | None = "alice",
        locale: str = "en",
        carry: Carry | None = None,
        service: ChatService | None = None,
    ) -> Any:
        carry = carry or Carry()
        carry.user = user
        request = ChatRequest(message=message, locale=locale)  # type: ignore[arg-type]
        return await (service or self.service()).answer(request, "tok", carry=carry)


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def test_normalize_question() -> None:
    n = normalize_question
    assert n("  How  was the RIDE?! ", "en") == n("how was the ride", "en")
    assert n("İstanbul ISIN", "tr") == "istanbul ısın"  # dotted I, dotless ı
    assert n("İstanbul", "en") == "istanbul"
    assert n("hız", "tr") != n("hiz", "tr")  # diacritics are kept
    assert n("ride 12.5 km", "en") != n("ride 125 km", "en")
    assert n("a, b.", "en") == "a b"


def test_live_status() -> None:
    assert live_status("get_ride_summary", SUMMARY, 5.0) == "none"
    assert live_status("x", {"a": [{"age_ms": 100}]}, 5.0) == "fresh"
    assert live_status("x", {"a": {"age_s": 6}}, 5.0) == "stale"
    assert live_status("x", {"stale": True}, 5.0) == "stale"
    assert live_status("get_live_value", {}, 5.0) == "fresh"


@_sync
async def test_hit_skips_llm_but_not_the_tool(w: World) -> None:
    first = await w.ask()
    assert first.source == "llm" and first.cached is False and first.answer == GOOD
    second = await w.ask("how was the RIDE please")  # normalisation: case and punctuation
    assert second.cached is True and second.source == "llm" and second.answer == GOOD
    assert second.model == first.model and second.tool == first.tool
    assert w.phrases() == 1
    assert [c[0] for c in w.runner.calls].count("get_ride_summary") == 2
    assert w.store.answer_count("alice") == 1


@_sync
async def test_stop_advice_reaches_the_rider_when_the_llm_leaves_it_out(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    symptom = ToolSpec("check_symptom", "", {"properties": {"complaint": {"type": "string"}}})

    async def list_tools() -> list[ToolSpec]:
        return [*TOOLS, symptom]

    monkeypatch.setattr(w.runner, "list_tools", list_tools)
    entry = {"id": "BRK-001", "root_cause": "worn brake pads", "advise_stop": True}
    w.runner.results["check_symptom"] = {"matched": [entry]}
    llm = FakeLlm(choice(None), "Worn brake pads are a possible cause.")
    service = w.service(llm)
    for cached in (False, True):
        out = await w.ask("My brakes make a squealing noise", service=service)
        assert out.tool.name == "check_symptom" and out.source == "llm" and out.cached is cached
        assert out.answer == (
            "Worn brake pads are a possible cause. Stop somewhere safe and have the bike inspected."
        )
    entry["advise_stop"] = False
    out = await w.ask("My brakes make a squealing noise", service=service)
    assert out.answer == "Worn brake pads are a possible cause."


@_sync
async def test_locale_model_and_snapshot_change_miss(w: World, tmp_path: Path) -> None:
    await w.ask()
    assert (await w.ask(locale="tr")).cached is False
    other = w.service(ref=ModelUsed(provider_id="local", label="L", model="other-model"))
    assert (await w.ask(service=other)).cached is False
    assert (await w.ask()).cached is True
    changed = copy.deepcopy(SUMMARY)
    changed["signals"][0]["value"] = 13.0  # a recomputed ride
    w.runner.results["get_ride_summary"] = changed
    assert (await w.ask()).cached is False


@_sync
async def test_ride_answers_expire_after_ride_ttl(tmp_path: Path) -> None:
    w = World(tmp_path, ride_ttl_s=100.0)
    await w.ask()
    w.clock.now += 99
    assert (await w.ask()).cached is True
    w.clock.now += 2
    assert (await w.ask()).cached is False


@_sync
async def test_live_data_short_ttl_and_stale_never_cached(tmp_path: Path) -> None:
    w = World(tmp_path, live_ttl_s=30.0, live_stale_s=5.0)
    live = {**SUMMARY, "age_ms": 1000}
    w.runner.results["get_ride_summary"] = live
    await w.ask()
    w.clock.now += 29
    assert (await w.ask()).cached is True
    w.clock.now += 2
    assert (await w.ask()).cached is False
    w.runner.results["get_ride_summary"] = {**SUMMARY, "age_ms": 9000}  # older than the limit
    before = w.store.answer_count("alice")
    await w.ask()
    assert (await w.ask()).cached is False
    assert w.store.answer_count("alice") == before  # nothing stored, nothing served


@_sync
async def test_follow_up_context_does_not_hit(w: World) -> None:
    await w.ask()
    with_state = Carry(state=ConvState(session_id=SID, ride_date="2026-01-01", topic="summary"))
    assert (await w.ask(carry=with_state)).cached is False
    again = Carry(state=ConvState(session_id=SID, ride_date="2026-01-01", topic="summary"))
    assert (await w.ask(carry=again)).cached is True  # the very same context
    with_turns = Carry(turns=[("earlier question", "earlier answer")])
    assert (await w.ask(carry=with_turns)).cached is False
    assert (await w.ask(carry=Carry(facts=["aftermarket exhaust"]))).cached is False
    assert (await w.ask()).cached is True  # the context-free entry is intact


@_sync
async def test_replaced_and_fallback_answers_are_not_cached(w: World) -> None:
    w.llm.phrase = "The ride covered 99 km."  # the number guard rejects it: template answers
    bad = await w.ask()
    assert bad.source == "template" and bad.cached is False
    assert w.store.answer_count("alice") == 0

    class Down:
        async def phrase(self, messages: Any, max_tokens: int = 300) -> str:
            raise ProviderError("down", "network")

        async def choose_tool(self, *args: Any, **kwargs: Any) -> Any:
            raise ProviderError("down", "network")

        async def aclose(self) -> None:
            pass

    w.llm.phrase = GOOD
    request = ChatRequest(message=QUESTION, locale="en")
    carry = Carry(user="alice")
    # the user's provider fails, the default model answers: a fallback, not cached
    service = w.service()
    response = await service.answer(request, "tok", primary=Down(), carry=carry)  # type: ignore[arg-type]
    assert response.cached is False
    assert w.store.answer_count("alice") == 0


@_sync
async def test_no_user_or_temporary_chat_means_no_cache(w: World) -> None:
    await w.ask(user=None)
    assert (await w.ask(user=None)).cached is False
    await w.ask(carry=Carry(temporary=True))
    assert w.store.answer_count("alice") == 0


@_sync
async def test_per_user_isolation(w: World) -> None:
    await w.ask(user="alice")
    assert (await w.ask(user="bob")).cached is False
    assert (await w.ask(user="alice")).cached is True
    assert (await w.ask(user="bob")).cached is True
    w.store.clear_memory("alice")
    assert w.store.answer_count("alice") == 0 and w.store.answer_count("bob") == 1


@_sync
async def test_eviction_keeps_the_most_recently_used(tmp_path: Path) -> None:
    w = World(tmp_path, max_entries=2)
    await w.ask("question one")
    await w.ask("question two")
    w.clock.now += 1
    await w.ask("question one")  # refreshes one
    w.clock.now += 1
    await w.ask("question three")  # evicts two
    assert w.store.answer_count("alice") == 2
    assert (await w.ask("question one")).cached is True
    assert (await w.ask("question two")).cached is False


@_sync
async def test_hit_is_rechecked_by_the_output_filter(w: World) -> None:
    await w.ask()
    with w.store._write() as conn:  # a poisoned entry: a number the result does not contain
        conn.execute("UPDATE answer_cache SET answer = 'The ride covered 77 km.'")
    again = await w.ask()
    assert again.cached is False and again.answer == GOOD


@_sync
async def test_stream_path_hit_returns_whole_answer(tmp_path: Path) -> None:
    w = World(tmp_path)
    llm = StreamLlm(choice("get_ride_summary", session_id=SID), _chunks(GOOD))
    service = w.service(llm)
    sentences: list[str] = []

    async def on_sentence(text: str) -> None:
        sentences.append(text)

    request = ChatRequest(message=QUESTION, locale="en")
    first = await service.answer(request, "t", carry=Carry(user="u"), on_sentence=on_sentence)
    assert first.cached is False and sentences and first.stream_outcome.rest == ""
    sentences.clear()
    second = await service.answer(request, "t", carry=Carry(user="u"), on_sentence=on_sentence)
    assert second.cached is True and second.answer == GOOD and sentences == []
    assert second.stream_outcome.replaced is False and second.stream_outcome.rest == GOOD
    assert llm.opened == 1


def test_deleting_data_clears_cached_answers(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "chat.sqlite")
    conv = store.create("alice", "hello")
    other = store.create("alice", "other")
    kw: dict[str, Any] = {"now": 1.0, "ttl_s": 100.0, "max_entries": 10}
    store.answer_put("alice", "k1", "a", None, conversation_id=conv.id, **kw)
    store.answer_put("alice", "k2", "b", None, conversation_id=other.id, **kw)
    store.answer_put("alice", "k3", "c", None, **kw)
    store.answer_put("bob", "k1", "d", None, **kw)
    assert store.delete("alice", conv.id)
    assert store.answer_get("alice", "k1", 2.0) is None
    assert store.answer_get("alice", "k2", 2.0) is not None
    store.put_memory("alice", "note_1", "fact")
    assert store.delete_memory("alice", "note_1")
    assert store.answer_count("alice") == 0 and store.answer_count("bob") == 1
    store.answer_put("alice", "k4", "e", None, **kw)
    store.delete_all("alice")
    assert store.answer_count("alice") == 0 and store.answer_count("bob") == 1


def test_endpoint_marks_cached_answers(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data", api_token="op", max_upload_mb=1, chat_enabled=True
    )
    llm = FakeLlm(choice("get_ride_summary", session_id=SID), GOOD)
    cache = AnswerCache(ChatStore(settings.chat_db_path))
    runner = FakeRunner()
    service = ChatService(llm, lambda _t: runner, answer_cache=cache)
    app = create_app(settings, chat_service=service)
    client = TestClient(app)
    vehicle, code = app.state.accounts.create_vehicle("B", ("d",))
    token = client.post(
        "/auth/register",
        json={
            "username": "rider",
            "password": "a long enough pass",
            "vehicle_id": vehicle,
            "claim_code": code,
        },
    ).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    body = {"message": QUESTION, "locale": "en", "temporary": True}
    first = client.post("/chat", json=body, headers=headers).json()
    assert first["cached"] is False
    # a stored (non-temporary) chat uses the cache; the temporary one wrote nothing
    stored = {"message": QUESTION, "locale": "en"}
    assert client.post("/chat", json=stored, headers=headers).json()["cached"] is False
    again = client.post("/chat", json=stored, headers=headers).json()
    assert again["cached"] is True and again["source"] == "llm"
    assert (
        "cached"
        in client.get("/openapi.json").json()["components"]["schemas"]["ChatResponse"]["properties"]
    )
    client.delete("/conversations", headers=headers)
    assert client.post("/chat", json=stored, headers=headers).json()["cached"] is False


def test_config_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VEHICLE_API_TOKEN", "t")
    assert load_settings().chat_answer_cache == AnswerCacheConfig()
    monkeypatch.setenv("VEHICLE_CHAT_ANSWER_CACHE_ENABLED", "0")
    monkeypatch.setenv("VEHICLE_CHAT_ANSWER_CACHE_MAX_ENTRIES", "7")
    monkeypatch.setenv("VEHICLE_CHAT_ANSWER_CACHE_LIVE_TTL_S", "12")
    cfg = load_settings().chat_answer_cache
    assert (cfg.enabled, cfg.max_entries, cfg.live_ttl_s) == (False, 7, 12.0)
    monkeypatch.setenv("VEHICLE_CHAT_ANSWER_CACHE_MAX_ENTRIES", "0")
    with pytest.raises(ValueError):
        load_settings()
