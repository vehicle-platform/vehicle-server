"""T82: the LLM circuit breaker (`chat/breaker.py`): fault injection with a fake provider and a
fake clock (no sleeps), the template fallback of `/chat` and `/chat/stream`, and the config."""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.chat.breaker import (
    BreakerProvider,
    CircuitBreaker,
    breaker_for,
    breaker_states,
    guard,
)
from vehicle_server.chat.providers.base import ModelInfo, Provider, ProviderError
from vehicle_server.chat.providers.factory import build_provider
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
from vehicle_server.chat.providers.presets import get_preset
from vehicle_server.chat.service import ChatService
from vehicle_server.config import BreakerConfig, Settings, load_settings

from .test_chat import AUTH, TOKEN, FakeRunner


def _sync(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


CFG = BreakerConfig(failures=3, window_s=60, error_rate=0.5, min_calls=4, cooldown_s=30)


def _breaker(config: BreakerConfig = CFG) -> tuple[CircuitBreaker, Clock]:
    clock = Clock()
    return CircuitBreaker("t", config, clock), clock


class FakeProvider:
    """Scripted provider: each call pops the next outcome (an exception is raised)."""

    def __init__(self, *outcomes: Any, deltas: list[str] | None = None) -> None:
        self.outcomes = list(outcomes)
        self.deltas = deltas
        self.calls = 0
        self.hang = False

    def _next(self) -> Any:
        self.calls += 1
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(out, Exception):
            raise out
        return out

    async def choose_tool(self, tools, question, session_id, context=""):  # type: ignore[no-untyped-def]
        if self.hang:
            self.calls += 1
            await asyncio.Event().wait()
        return self._next()

    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        if self.hang:
            self.calls += 1
            await asyncio.Event().wait()
        return str(self._next())

    async def phrase_stream(
        self, messages: list[dict[str, str]], max_tokens: int = 1024
    ) -> AsyncIterator[str]:
        self.calls += 1
        out = self.outcomes[0]
        if isinstance(out, Exception):
            raise out
        for delta in self.deltas or [str(out)]:
            yield delta

    async def list_models(self) -> list[ModelInfo]:
        return []

    async def aclose(self) -> None:
        pass


DOWN = ProviderError("down", "network")
SLOW = ProviderError("slow", "timeout")


async def _phrase(p: BreakerProvider) -> str:
    return await p.phrase([{"role": "user", "content": "x"}])


async def _fail(p: BreakerProvider, kind: ProviderError = DOWN) -> None:
    with pytest.raises(ProviderError) as info:
        await _phrase(p)
    assert info.value is kind


# --- state machine ---------------------------------------------------------------------------


@_sync
async def test_opens_after_consecutive_failures_and_short_circuits() -> None:
    breaker, _ = _breaker()
    inner = FakeProvider(DOWN)
    p = BreakerProvider(inner, breaker)
    for _ in range(3):
        await _fail(p)
    assert breaker.state == "open" and inner.calls == 3
    with pytest.raises(ProviderError) as info:
        await _phrase(p)
    assert info.value.kind == "circuit_open" and inner.calls == 3  # no call went out
    with pytest.raises(ProviderError):
        await p.choose_tool([], "q", None)
    assert inner.calls == 3


@_sync
async def test_a_success_resets_the_consecutive_count() -> None:
    breaker, _ = _breaker(BreakerConfig(failures=3, error_rate=0))
    inner = FakeProvider(DOWN, DOWN, "ok", DOWN, DOWN)
    p = BreakerProvider(inner, breaker)
    await _fail(p)
    await _fail(p)
    assert await _phrase(p) == "ok"
    await _fail(p)
    await _fail(p)
    assert breaker.state == "closed"


@_sync
async def test_half_open_probe_closes_on_success_and_reopens_on_failure() -> None:
    breaker, clock = _breaker()
    inner = FakeProvider(DOWN)
    p = BreakerProvider(inner, breaker)
    for _ in range(3):
        await _fail(p)
    clock.advance(29)
    assert breaker.state == "open"
    clock.advance(1)
    assert breaker.state == "half_open"
    await _fail(p)  # the probe goes out and fails: open again, cooldown restarts
    assert inner.calls == 4 and breaker.state == "open"
    clock.advance(10)
    with pytest.raises(ProviderError):
        await _phrase(p)
    assert inner.calls == 4
    clock.advance(20)
    inner.outcomes = ["back"]
    assert await _phrase(p) == "back"  # probe succeeds: closed
    assert breaker.state == "closed" and await _phrase(p) == "back"


@_sync
async def test_only_one_probe_while_half_open() -> None:
    breaker, clock = _breaker()
    for _ in range(3):
        breaker.acquire()
        breaker.record(True)
    clock.advance(31)
    assert breaker.acquire() is True  # the probe
    assert breaker.acquire() is False  # others wait for its verdict
    breaker.record(False)
    assert breaker.state == "closed" and breaker.acquire() is True


@_sync
async def test_error_rate_over_the_window_opens() -> None:
    breaker, clock = _breaker(BreakerConfig(failures=99, window_s=60, error_rate=0.5, min_calls=4))
    inner = FakeProvider("ok", DOWN, "ok", DOWN)
    p = BreakerProvider(inner, breaker)
    await _phrase(p)
    await _fail(p)
    await _phrase(p)
    assert breaker.state == "closed"
    await _fail(p)  # 2 of 4 failed
    assert breaker.state == "open"
    clock.advance(31)
    assert breaker.snapshot()["window_calls"] == 0


@_sync
async def test_old_calls_leave_the_window() -> None:
    breaker, clock = _breaker(BreakerConfig(failures=99, window_s=60, error_rate=0.5, min_calls=3))
    p = BreakerProvider(FakeProvider(DOWN), breaker)
    await _fail(p)
    await _fail(p)
    clock.advance(61)
    await _fail(p)  # the first two are out of the window: 1 call < min_calls
    assert breaker.state == "closed"


@_sync
async def test_only_availability_errors_count() -> None:
    breaker, _ = _breaker()
    for kind in ("auth", "rate_limit", "refusal", "bad_response"):
        p = BreakerProvider(FakeProvider(ProviderError("x", kind)), breaker)
        for _ in range(5):
            with pytest.raises(ProviderError):
                await _phrase(p)
    assert breaker.state == "closed"


@_sync
async def test_call_deadline_counts_as_a_timeout() -> None:
    breaker, _ = _breaker(BreakerConfig(failures=2, call_timeout_s=0.01))
    inner = FakeProvider("x")
    inner.hang = True
    p = BreakerProvider(inner, breaker)
    for _ in range(2):
        with pytest.raises(ProviderError) as info:
            await _phrase(p)
        assert info.value.kind == "timeout"
    assert breaker.state == "open"
    with pytest.raises(ProviderError) as info:
        await p.choose_tool([], "q", None)
    assert info.value.kind == "circuit_open" and inner.calls == 2


@_sync
async def test_a_cancelled_probe_frees_the_slot() -> None:
    breaker, clock = _breaker(BreakerConfig(failures=1, call_timeout_s=30))
    inner = FakeProvider(DOWN)
    p = BreakerProvider(inner, breaker)
    await _fail(p)
    clock.advance(31)
    inner.hang = True
    task = asyncio.create_task(_phrase(p))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert breaker.acquire() is True  # not stuck probing


# --- streaming ---------------------------------------------------------------------------------


async def _collect(p: BreakerProvider) -> list[str]:
    return [d async for d in p.phrase_stream([{"role": "user", "content": "x"}])]


@_sync
async def test_stream_failures_open_and_short_circuit() -> None:
    breaker, clock = _breaker()
    inner = FakeProvider(DOWN)
    p = BreakerProvider(inner, breaker)
    for _ in range(3):
        with pytest.raises(ProviderError):
            await _collect(p)
    assert breaker.state == "open"
    with pytest.raises(ProviderError) as info:
        await _collect(p)
    assert info.value.kind == "circuit_open" and inner.calls == 3
    clock.advance(31)
    inner.outcomes = ["fine"]
    inner.deltas = ["a", "b"]
    assert await _collect(p) == ["a", "b"] and breaker.state == "closed"


@_sync
async def test_an_early_closed_stream_gives_no_verdict() -> None:
    breaker, clock = _breaker(BreakerConfig(failures=1))
    inner = FakeProvider(DOWN)
    p = BreakerProvider(inner, breaker)
    with pytest.raises(ProviderError):
        await _collect(p)
    clock.advance(31)
    inner.outcomes = ["x"]
    inner.deltas = ["a", "b", "c"]
    gen = p.phrase_stream([])
    assert await gen.__anext__() == "a"
    await gen.aclose()  # the consumer stops (a rejected sentence)
    assert breaker.state == "half_open" and breaker.acquire() is True


# --- wiring ------------------------------------------------------------------------------------


def test_guard_shares_one_breaker_per_name_and_can_be_disabled() -> None:
    a = guard(FakeProvider("x"), "cloud", CFG)
    b = guard(FakeProvider("y"), "cloud", CFG)
    assert isinstance(a, Provider) and isinstance(a, BreakerProvider)
    assert a.breaker is b.breaker is breaker_for("cloud", CFG)
    assert breaker_states() == {"cloud": "closed"}
    inner = FakeProvider("x")
    assert guard(inner, "off", BreakerConfig(enabled=False)) is inner


def test_a_dead_custom_server_does_not_cut_off_another_users_custom_server(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, api_token="t", max_upload_mb=1)
    custom = get_preset("custom")
    assert custom is not None

    def build(url: str) -> CircuitBreaker:
        provider = build_provider(custom, "m", url, None, settings)
        assert isinstance(provider, BreakerProvider)
        return provider.breaker

    dead = build("http://192.168.1.10:8080/v1")
    for _ in range(settings.llm_breaker.failures):
        dead.record(True)
    assert dead.state == "open"
    assert build("http://192.168.1.10:8080/v1/ ") is dead  # the same server, written differently
    assert build("http://192.168.1.20:8080/v1").state == "closed"
    assert "192.168" not in "".join(breaker_states())  # the names are logged


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VEHICLE_API_TOKEN", "t")
    assert load_settings().llm_breaker == BreakerConfig()
    monkeypatch.setenv("VEHICLE_LLM_BREAKER_FAILURES", "2")
    monkeypatch.setenv("VEHICLE_LLM_BREAKER_COOLDOWN_S", "5.5")
    monkeypatch.setenv("VEHICLE_LLM_BREAKER_ENABLED", "0")
    cfg = load_settings().llm_breaker
    assert (cfg.failures, cfg.cooldown_s, cfg.enabled) == (2, 5.5, False)
    monkeypatch.setenv("VEHICLE_LLM_BREAKER_ERROR_RATE", "1.5")
    with pytest.raises(ValueError, match="ERROR_RATE"):
        load_settings()
    monkeypatch.setenv("VEHICLE_LLM_BREAKER_ERROR_RATE", "0.5")
    monkeypatch.setenv("VEHICLE_LLM_BREAKER_FAILURES", "0")
    with pytest.raises(ValueError, match="FAILURES"):
        load_settings()
    monkeypatch.setenv("VEHICLE_LLM_BREAKER_FAILURES", "x")
    with pytest.raises(ValueError, match="FAILURES"):
        load_settings()


# --- the chat path falls back to templates ---------------------------------------------------


class DownLlm:
    """OpenAI-style client that always fails; counts the calls that reach it."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages, *, schema=None, max_tokens=300) -> str:  # type: ignore[no-untyped-def]
        self.calls += 1
        raise ProviderError("down", "network")

    async def stream_complete(self, messages, *, max_tokens=300) -> AsyncIterator[str]:  # type: ignore[no-untyped-def]
        self.calls += 1
        raise ProviderError("down", "network")
        yield ""  # pragma: no cover

    async def aclose(self) -> None:
        pass


def _client(tmp_path: Path, llm: DownLlm, breaker: CircuitBreaker) -> TestClient:
    provider = BreakerProvider(OpenAICompatibleProvider(llm), breaker)
    settings = Settings(
        data_dir=tmp_path / "data", api_token=TOKEN, max_upload_mb=1, chat_enabled=True
    )
    service = ChatService(provider, lambda _t: FakeRunner())
    return TestClient(create_app(settings, chat_service=service))


def _ask(client: TestClient, path: str = "/chat") -> Any:
    # a message no router rule matches, so the LLM is asked for the tool choice
    return client.post(
        path, json={"message": "bana yardımcı ol lütfen", "locale": "en"}, headers=AUTH
    )


def test_chat_and_stream_answer_without_the_llm_while_open(tmp_path: Path) -> None:
    breaker, _ = _breaker(BreakerConfig(failures=1))
    llm = DownLlm()
    client = _client(tmp_path, llm, breaker)
    first = _ask(client).json()
    assert first["model"] is None and first["source"] != "llm"
    assert breaker.state == "open"  # the failed tool choice opened it
    before = llm.calls
    body = _ask(client).json()
    assert body["model"] is None and body["source"] != "llm"
    assert llm.calls == before  # short-circuited: the LLM was not called
    resp = _ask(client, "/chat/stream")
    assert resp.status_code == 200 and llm.calls == before
    blocks = [b for b in resp.text.strip().split("\n\n") if b]
    name, data = blocks[-1].split("\n", 1)
    assert name == "event: done"
    done = json.loads(data[6:])
    assert done["response"]["model"] is None and done["response"]["source"] != "llm"


def test_keyword_route_answers_from_a_template_while_open(tmp_path: Path) -> None:
    breaker, _ = _breaker(BreakerConfig(failures=1))
    llm = DownLlm()
    client = _client(tmp_path, llm, breaker)
    breaker.acquire()
    breaker.record(True)
    assert breaker.state == "open"
    resp = client.post("/chat", json={"message": "oturumlar", "locale": "tr"}, headers=AUTH)
    body = resp.json()
    assert body["source"] == "template" and body["model"] is None and llm.calls == 0
