"""T53: the embedding intent router (`chat/embedroute.py`): a fake embedding client (no
network), the fall-through rules, the failure behaviour and the opt-in config."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from vehicle_server import i18n
from vehicle_server.chat.embedroute import (
    DEFER,
    EmbeddingError,
    EmbedRouter,
    HttpEmbeddingClient,
    load_examples,
)
from vehicle_server.chat.eval import spec
from vehicle_server.chat.planner import Plan, choose_tool
from vehicle_server.chat.router import EMBED_INTENTS, plan_for_intent
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.config import load_settings

WORDS = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
EXAMPLES = {
    "coolant": ["alpha beta", "beta alpha"],
    "battery": ["gamma delta", "delta gamma"],
    DEFER: ["omega omega", "omega sigma"],
}
TOOLS = [
    ToolSpec(
        "compute_signal_stats",
        "Stats of a signal.",
        {"properties": {"signal": {"type": "string"}}, "required": ["signal"]},
    ),
    ToolSpec("get_ride_summary", "Ride summary.", {"properties": {}, "required": []}),
]
NAMES = {t.name for t in TOOLS}


class FakeEmbedder:
    """Bag-of-words vectors over `WORDS` (+1 constant dim); can be told to fail."""

    def __init__(self) -> None:
        self.fail = False
        self.calls = 0

    async def embed(self, texts: Any) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise EmbeddingError("down")
        return [[float(w in t.split()) for w in WORDS] + [0.1] for t in texts]

    async def aclose(self) -> None:
        return None


def _router(fake: FakeEmbedder, **kw: Any) -> EmbedRouter:
    kw.setdefault("threshold", 0.3)
    kw.setdefault("margin", 0.1)
    return EmbedRouter(fake, examples=EXAMPLES, **kw)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_confident_match_routes_like_the_keyword_rules() -> None:
    router = _router(FakeEmbedder())
    plan = _run(router.route("alpha alpha", NAMES))
    assert plan is not None
    assert plan.tool == "compute_signal_stats"
    assert plan.arguments["signal"] == plan_for_intent("coolant", "x", NAMES).arguments["signal"]
    assert plan.focus == "coolant"


def test_defer_class_falls_through() -> None:
    assert _run(_router(FakeEmbedder()).route("omega omega", NAMES)) is None


def test_low_similarity_falls_through() -> None:
    router = _router(FakeEmbedder(), threshold=1.01)
    assert _run(router.route("alpha beta", NAMES)) is None


def test_small_margin_falls_through() -> None:
    # equally close to coolant and battery: no clear winner
    router = _router(FakeEmbedder(), threshold=-1.0, margin=0.5)
    assert _run(router.route("alpha gamma", NAMES)) is None


def test_unavailable_tool_falls_through() -> None:
    assert _run(_router(FakeEmbedder()).route("alpha beta", set())) is None


def test_server_down_never_raises_and_retries_later() -> None:
    fake = FakeEmbedder()
    fake.fail = True
    now = [0.0]
    router = _router(fake, retry_after_s=30.0, clock=lambda: now[0])
    assert _run(router.route("alpha beta", NAMES)) is None
    calls = fake.calls
    assert _run(router.route("alpha beta", NAMES)) is None
    assert fake.calls == calls  # inside the back-off window: no new call
    fake.fail = False
    now[0] = 31.0
    assert _run(router.route("alpha beta", NAMES)) is not None


def test_question_embedding_failure_falls_through() -> None:
    fake = FakeEmbedder()
    router = _router(fake)
    assert _run(router.route("alpha beta", NAMES)) is not None  # centroids built
    fake.fail = True
    assert _run(router.route("alpha beta", NAMES)) is None


def test_two_rides_are_not_a_topic() -> None:
    ids = "20261122-090000-5fa8 20261118-090000-8394"
    assert plan_for_intent("coolant", f"coolant {ids}", NAMES) is None
    one = plan_for_intent("coolant", "coolant 20261122-090000-5fa8", NAMES)
    assert one is not None and one.arguments["session_id"] == "20261122-090000-5fa8"


def test_unknown_intent_has_no_plan() -> None:
    assert plan_for_intent(DEFER, "x", NAMES) is None
    assert plan_for_intent("nonsense", "x", NAMES) is None


def test_locale_examples_cover_every_intent_in_both_locales() -> None:
    for locale in i18n.LOCALES:
        data = i18n.load_chat(locale)["embed_examples"]
        for intent in (*EMBED_INTENTS, DEFER):
            assert len(data[intent]) >= 3, (locale, intent)
    assert set(load_examples()) == {*EMBED_INTENTS, DEFER}


def test_examples_share_no_text_with_the_heldout_set() -> None:
    """No example is a frozen held-out question: the held-out score must stay held out.
    (Four `defer` chit-chat examples equal dev questions; dev is the tune split.)"""

    def fold(text: str) -> str:
        return text.casefold().strip(" ?.!")

    examples = {fold(t) for texts in load_examples().values() for t in texts}
    heldout = Path(__file__).resolve().parent / "eval_heldout"
    for locale in spec.LOCALES:
        held = spec.load_external(locale, heldout / "spec.json", heldout / "locales")
        assert not examples & {fold(i.question) for i in held.items}


def test_symptom_intent_plans_check_symptom() -> None:
    names = NAMES | {"check_symptom"}
    plan = plan_for_intent("symptom", "it coughs on the way up", names, locale="tr")
    assert plan is not None and plan.tool == "check_symptom"
    assert plan.arguments == {"complaint": "it coughs on the way up", "locale": "tr"}


def test_http_client_sends_prefix_and_orders_by_index() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content), path=request.url.path)
        data = [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [1.0, 0.0]}]
        return httpx.Response(200, json={"data": data})

    client = HttpEmbeddingClient(
        "http://127.0.0.1:8082/v1", "m", "query: ", transport=httpx.MockTransport(handler)
    )
    vectors = _run(client.embed(["a", "b"]))
    assert vectors == [[1.0, 0.0], [0.0, 2.0]]
    assert seen["input"] == ["query: a", "query: b"] and seen["path"] == "/v1/embeddings"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="no"),
        httpx.Response(200, json={"data": []}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"oops": 1}),
    ],
)
def test_http_client_errors_are_embedding_errors(response: httpx.Response) -> None:
    client = HttpEmbeddingClient(
        "http://127.0.0.1:8082/v1", transport=httpx.MockTransport(lambda _r: response)
    )
    with pytest.raises(EmbeddingError):
        _run(client.embed(["a"]))


class CountingProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def choose_tool(
        self, tools: Any, question: str, session_id: Any, context: str = ""
    ) -> Any:
        self.calls += 1
        return Plan("get_ride_summary", {}, "summary")


def test_choose_tool_uses_the_embedding_stage_before_the_llm() -> None:
    llm = CountingProvider()
    router = _router(FakeEmbedder())
    plan = _run(choose_tool([llm], TOOLS, "alpha alpha", None, embed_router=router))  # type: ignore[list-item]
    assert plan is not None and plan.tool == "compute_signal_stats" and llm.calls == 0


def test_choose_tool_without_the_stage_is_unchanged() -> None:
    llm = CountingProvider()
    plan = _run(choose_tool([llm], TOOLS, "alpha alpha", None))  # type: ignore[list-item]
    assert plan is not None and plan.tool == "get_ride_summary" and llm.calls == 1


def test_choose_tool_falls_through_to_the_llm_when_unsure() -> None:
    llm = CountingProvider()
    router = _router(FakeEmbedder(), threshold=1.01)
    plan = _run(choose_tool([llm], TOOLS, "alpha alpha", None, embed_router=router))  # type: ignore[list-item]
    assert plan is not None and plan.tool == "get_ride_summary" and llm.calls == 1


def test_config_is_off_by_default_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("VEHICLE_CHAT_EMBED_ROUTER", "VEHICLE_EMBED_URL", "VEHICLE_EMBED_THRESHOLD"):
        monkeypatch.delenv(name, raising=False)
    assert load_settings().chat_embed_router.enabled is False
    monkeypatch.setenv("VEHICLE_CHAT_EMBED_ROUTER", "1")
    monkeypatch.setenv("VEHICLE_EMBED_THRESHOLD", "0.4")
    cfg = load_settings().chat_embed_router
    assert cfg.enabled and cfg.threshold == 0.4 and cfg.url.startswith("http://127.0.0.1")
    monkeypatch.setenv("VEHICLE_EMBED_URL", "http://example.test:8082/v1")
    with pytest.raises(ValueError):
        load_settings()
