"""T53: the opt-in embedding intent stage between the keyword router and the LLM.

The embedding server is faked with `httpx.MockTransport`: every example text of an intent
gets that intent's one-hot vector, and the test questions get hand-made vectors, so the
similarity arithmetic is exact. No model runs here; the measured numbers are in
`vehicle-defs/docs/test-results/chat-eval/`.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from vehicle_server import i18n
from vehicle_server.chat import intent as im
from vehicle_server.chat.eval import spec
from vehicle_server.chat.keywords import LOCALES
from vehicle_server.chat.planner import Plan, choose_tool
from vehicle_server.chat.router import INTENT_NONE, INTENTS, SIGNALS, intent_plan, route
from vehicle_server.config import IntentConfig, Settings, load_settings

from .chat_eval_offline import TOKEN, make_client
from .chat_fakes import CountingLlm
from .test_chat_guard_gate import TOOLS

HELDOUT = Path(__file__).resolve().parent / "eval_heldout"
NAMES = {t.name for t in TOOLS} | {"get_ride_marks", "search_knowledge"}
PREFIX = "q: "

# questions no keyword rule matches (checked below), with hand-made embeddings
HOT = "did the old girl cook herself"
CHAT = "lovely morning, isn't it"
VAGUE = "hmm and then what"


def _onehot(index: int, size: int, weight: float = 1.0) -> list[float]:
    return [weight if i == index else 0.0 for i in range(size)]


def _vectors() -> dict[str, list[float]]:
    size = len(INTENTS)
    table: dict[str, list[float]] = {}
    for intent, texts in im.examples().items():
        for text in texts:
            table[PREFIX + text] = _onehot(INTENTS.index(intent), size)
    near = _onehot(INTENTS.index("coolant"), size)
    near[INTENTS.index("battery")] = 0.3  # cosine with coolant ~0.96, with battery ~0.29
    table[PREFIX + HOT] = near
    table[PREFIX + CHAT] = _onehot(INTENTS.index(INTENT_NONE), size, 2.0)
    table[PREFIX + VAGUE] = [1.0] * size  # equally close to every intent: no lead
    return table


class FakeEmbedder:
    """A llama-server `/embedding` stand-in; `fail` makes it answer 500."""

    def __init__(self, fail: bool = False) -> None:
        self.table = _vectors()
        self.fail = fail
        self.calls: list[int] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/embedding"
        if self.fail:
            return httpx.Response(500)
        content = json.loads(request.content)["content"]
        texts = content if isinstance(content, list) else [content]
        self.calls.append(len(texts))
        rows = [{"index": i, "embedding": [self.table[t]]} for i, t in enumerate(texts)]
        return httpx.Response(200, json=rows)

    def router(self, **overrides: Any) -> im.IntentRouter:
        config = IntentConfig(
            enabled=True, url="http://embed.test", threshold=0.8, margin=0.05, prefix=PREFIX
        )
        config = IntentConfig(**{**config.__dict__, **overrides})
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handle))
        return im.IntentRouter(config, client)


def test_test_questions_are_not_routed_by_keywords() -> None:
    for question in (HOT, CHAT, VAGUE):
        assert route(question, NAMES) is None


def test_every_intent_has_examples_in_every_locale() -> None:
    for locale in LOCALES:
        section = i18n.load_chat(locale)["intents"]
        assert set(section) == set(INTENTS)
        assert all(len(texts) >= 3 for texts in section.values())


def test_examples_share_no_text_with_the_eval_sets() -> None:
    """The examples are neither dev (the tune split) nor held-out questions."""

    def fold(text: str) -> str:
        return text.casefold().strip(" ?.!")

    examples = {fold(t) for texts in im.examples().values() for t in texts}
    for locale in spec.LOCALES:
        dev = spec.load(locale)
        held = spec.load_external(locale, HELDOUT / "spec.json", HELDOUT / "locales")
        questions = {fold(i.question) for i in (*dev.items, *held.items)}
        assert not examples & questions


def test_intent_plans_use_the_router_rules() -> None:
    sid = "20261122-090000-5fa8"
    hot = intent_plan("coolant", "how hot at the max", NAMES, sid)
    assert hot == Plan(
        "compute_signal_stats",
        {"signal": SIGNALS["coolant"], "session_id": sid},
        "coolant",
        ("max",),
    )
    assert intent_plan("distance", "x", NAMES) == Plan("get_ride_summary", {}, "distance")
    assert intent_plan("fuel", "x", NAMES) == Plan("get_data_card", {"topic": "fuel"}, "fuel")
    assert intent_plan("sessions", "x", NAMES) == Plan("list_sessions", {"limit": 5}, "sessions")
    assert intent_plan("symptom", "it coughs", NAMES, locale="tr") == Plan(
        "check_symptom", {"complaint": "it coughs", "locale": "tr"}, "symptom"
    )
    assert intent_plan(INTENT_NONE, "x", NAMES) is None
    assert intent_plan("not-an-intent", "x", NAMES) is None
    assert intent_plan("marks", "x", NAMES - {"get_ride_marks"}) is None  # tool not offered


def test_parse_embeddings_formats() -> None:
    pooled = [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [[3.0, 4.0]]}]
    assert im.parse_embeddings(pooled, 2) == [(0.6, 0.8), (0.0, 1.0)]
    assert im.parse_embeddings({"embedding": [1.0, 0.0]}, 1) == [(1.0, 0.0)]
    with pytest.raises(ValueError, match="expected 2"):
        im.parse_embeddings(pooled[:1], 2)
    with pytest.raises(ValueError, match="pooling"):
        im.parse_embeddings([{"embedding": [[1.0], [2.0]]}], 1)
    with pytest.raises(ValueError, match="zero"):
        im.parse_embeddings([{"embedding": [0.0, 0.0]}], 1)


def test_centroid_and_cosine() -> None:
    c = im.centroid([(1.0, 0.0), (0.0, 1.0)])
    assert c == pytest.approx((math.sqrt(0.5), math.sqrt(0.5)))
    assert im.cosine(c, (1.0, 0.0)) == pytest.approx(math.sqrt(0.5))


def test_router_routes_confident_questions_only() -> None:
    fake = FakeEmbedder()

    async def go() -> None:
        router = fake.router()
        hot = await router.match(HOT)
        assert (hot.intent, hot.best) == ("coolant", "coolant")
        assert hot.score == pytest.approx(1 / math.sqrt(1.09))
        plan = await router.plan(HOT, NAMES)
        assert plan is not None and plan.tool == "compute_signal_stats"
        assert plan.arguments["signal"] == SIGNALS["coolant"]
        assert await router.plan(CHAT, NAMES) is None  # `none` routes nowhere
        vague = await router.match(VAGUE)
        assert vague.intent is None and vague.lead == pytest.approx(0.0)
        strict = await fake.router(threshold=0.99).match(HOT)
        assert strict.intent is None and strict.best == "coolant"
        await router.aclose()

    asyncio.run(go())
    # each router embeds the examples once in one batch; each question is one call of one text
    batch = sum(len(t) for t in im.examples().values())
    assert fake.calls.count(batch) == 2  # `router` and `strict`
    assert set(fake.calls) == {batch, 1}


def test_router_failure_falls_through() -> None:
    fake = FakeEmbedder(fail=True)

    async def go() -> None:
        router = fake.router()
        found = await router.match(HOT)
        assert found.intent is None and found.best is None
        assert await router.plan(HOT, NAMES) is None
        fake.fail = False  # the centroids are built on the next call once the server is back
        assert (await router.match(HOT)).intent == "coolant"

    asyncio.run(go())


class SpyProvider(CountingLlm):
    pass


def test_choose_tool_order_and_off_path() -> None:
    """Router rules first, the intent stage before the LLM, nothing new when it is off."""
    fake = FakeEmbedder()
    seen: list[str] = []

    async def step(message: str, names: set[str], sid: str | None, locale: Any) -> Plan | None:
        seen.append(message)
        return await fake.router().plan(message, names, sid, locale)

    async def go() -> None:
        from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider

        llm = CountingLlm()
        provider = OpenAICompatibleProvider(llm)
        # a keyword question never reaches the stage
        keyword = await choose_tool([provider], TOOLS, "max coolant temp", None, intent=step)
        assert keyword is not None and keyword.focus == "coolant" and seen == []
        # the stage answers before the LLM is asked
        hot = await choose_tool([provider], TOOLS, HOT, None, intent=step)
        assert hot is not None and hot.tool == "compute_signal_stats"
        assert seen == [HOT] and llm.calls == 0
        # `none` and the off path both reach the LLM as before
        assert await choose_tool([provider], TOOLS, CHAT, None, intent=step) is None
        assert llm.calls == 1
        assert await choose_tool([provider], TOOLS, HOT, None) is None
        assert llm.calls == 2

    asyncio.run(go())


def test_service_end_to_end(tmp_path: Path) -> None:
    fake = FakeEmbedder()
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with make_client(tmp_path / "on", intent=fake.router()) as client:
        body = client.post("/chat", json={"message": HOT}, headers=headers).json()
    assert body["tool"]["name"] == "compute_signal_stats"
    assert body["tool"]["arguments"]["signal"] == SIGNALS["coolant"]
    with make_client(tmp_path / "off") as client:
        body = client.post("/chat", json={"message": HOT}, headers=headers).json()
    assert body["tool"] is None


def test_config_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VEHICLE_API_TOKEN", "t")
    assert load_settings().chat_intent == IntentConfig()
    assert Settings(tmp_path, None, 1).chat_intent.enabled is False  # default off
    monkeypatch.setenv("VEHICLE_CHAT_INTENT_ENABLED", "1")
    monkeypatch.setenv("VEHICLE_CHAT_INTENT_URL", "http://127.0.0.1:9000")
    monkeypatch.setenv("VEHICLE_CHAT_INTENT_THRESHOLD", "0.7")
    monkeypatch.setenv("VEHICLE_CHAT_INTENT_PREFIX", "")
    cfg = load_settings().chat_intent
    assert (cfg.enabled, cfg.url, cfg.threshold, cfg.prefix) == (
        True,
        "http://127.0.0.1:9000",
        0.7,
        "",
    )
    monkeypatch.setenv("VEHICLE_CHAT_INTENT_THRESHOLD", "1.5")
    with pytest.raises(ValueError, match="at most 1"):
        load_settings()
    monkeypatch.setenv("VEHICLE_CHAT_INTENT_THRESHOLD", "0.7")
    monkeypatch.setenv("VEHICLE_CHAT_INTENT_URL", "http://embed.example.com:9000")
    with pytest.raises(ValueError):
        load_settings()  # plain HTTP off loopback, as for the LLM URLs
