"""T80: sentence-by-sentence streaming of the phrased chat answer (`POST /chat/stream`)."""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.chat.llm import REPORTED_TIMINGS, OpenAiCompatLlm
from vehicle_server.chat.models import ChatRequest, LlmTimings
from vehicle_server.chat.providers.base import ProviderError, stream_phrase
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
from vehicle_server.chat.providers.redacting import RedactingProvider
from vehicle_server.chat.sentences import SentenceSplitter
from vehicle_server.chat.service import ChatService
from vehicle_server.config import Settings

from .test_chat import AUTH, SID, TOKEN, FakeLlm, FakeRunner, choice


def _sync(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Run an async test body (the suite has no pytest-asyncio)."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


GOOD = "The ride covered 12.3 km. It lasted 900 seconds. That was a calm ride."


# --- sentence splitter ---------------------------------------------------------------------


def _split(chunks: list[str]) -> tuple[list[str], str]:
    splitter = SentenceSplitter()
    out: list[str] = []
    for chunk in chunks:
        out += splitter.feed(chunk)
    return out, splitter.flush()


def test_splitter_english_and_exact_slices() -> None:
    text = "First one. Second?  Third! Fourth"
    sentences, rest = _split([text])
    assert sentences == ["First one.", " Second?", "  Third!"]
    assert rest == " Fourth"
    assert "".join(sentences) + rest == text


def test_splitter_never_splits_numbers_or_trailing_boundary() -> None:
    assert _split(["It is 12.5 km"]) == ([], "It is 12.5 km")
    assert _split(["It is 12", ".", "5 km far. Next"]) == (["It is 12.5 km far."], " Next")
    # a boundary char at the very end waits for more text
    assert _split(["Done."]) == ([], "Done.")
    assert _split(["Done.", " Next one."]) == (["Done."], " Next one.")


def test_splitter_turkish_decimals_and_newlines() -> None:
    sentences, rest = _split(["Sürüş 12,5 km sürdü. Sıcaklık 9", "5,5 °C idi.\nSon satır"])
    assert sentences == ["Sürüş 12,5 km sürdü.", " Sıcaklık 95,5 °C idi."]
    assert rest == "\nSon satır"
    assert _split(["a \nb\n"]) == (["a", " \nb"], "\n")
    assert _split(['Wait... what? "Yes." ok']) == (["Wait...", " what?", ' "Yes."'], " ok")


# --- providers ---------------------------------------------------------------------------


def _sse(deltas: list[str], extra: dict[str, Any] | None = None) -> bytes:
    lines = [
        "data: " + json.dumps({"model": "m1", "choices": [{"delta": {"content": d}}]})
        for d in deltas
    ]
    if extra is not None:
        lines.append("data: " + json.dumps(extra))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def _llm(handler: Any) -> OpenAiCompatLlm:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAiCompatLlm("http://llm/v1", "m", 5, client=client)


async def _collect(gen: AsyncIterator[str]) -> list[str]:
    return [d async for d in gen]


@_sync
async def test_llm_stream_parses_sse_and_reports_timings() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        timings = {"prompt_n": 5, "cache_n": 1, "prompt_ms": 2.0, "predicted_ms": 3.0}
        return httpx.Response(200, content=_sse(["Hel", "lo. ", "Bye."], {"timings": timings}))

    bucket: list[LlmTimings] = []
    REPORTED_TIMINGS.set(bucket)
    deltas = await _collect(_llm(handler).stream_complete([{"role": "user", "content": "x"}]))
    assert deltas == ["Hel", "lo. ", "Bye."]
    assert seen["body"]["stream"] is True
    assert len(bucket) == 1 and bucket[0].prompt_n == 5


@_sync
async def test_llm_stream_error_event_is_not_the_end_of_an_answer() -> None:
    event = {"error": {"message": "overloaded"}, "choices": [{"delta": {"content": ""}}]}
    stream = _llm(lambda r: httpx.Response(200, content=_sse(["Stop riding only if"], event)))
    got: list[str] = []
    with pytest.raises(ProviderError) as info:
        async for delta in stream.stream_complete([]):
            got.append(delta)
    assert got == ["Stop riding only if"] and info.value.kind == "upstream"


@_sync
async def test_llm_stream_error_mapping() -> None:
    async def run(handler: Any) -> ProviderError:
        with pytest.raises(ProviderError) as info:
            await _collect(_llm(handler).stream_complete([]))
        return info.value

    assert (await run(lambda r: httpx.Response(401))).kind == "auth"
    assert (await run(lambda r: httpx.Response(429))).kind == "rate_limit"
    assert (await run(lambda r: httpx.Response(500))).kind == "upstream"
    assert (await run(lambda r: httpx.Response(200, content=_sse([])))).kind == "bad_response"
    assert (await run(lambda r: httpx.Response(200, content=b"data: {oops\n\n"))).kind == (
        "bad_response"
    )

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    assert (await run(boom)).kind == "network"


class _Plain:
    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        return "whole text"


@_sync
async def test_stream_phrase_falls_back_to_one_delta_and_redacting_delegates() -> None:
    assert await _collect(stream_phrase(_Plain(), [], 10)) == ["whole text"]  # type: ignore[arg-type]
    gated = RedactingProvider(_Plain())  # type: ignore[arg-type]
    msgs = [{"role": "user", "content": "hello"}]
    assert await _collect(gated.phrase_stream(msgs, 10)) == ["whole text"]


# --- service -----------------------------------------------------------------------------


class StreamLlm(FakeLlm):
    """FakeLlm plus `stream_complete` yielding scripted deltas (or raising)."""

    def __init__(self, choice_json: str, deltas: list[str | Exception]) -> None:
        super().__init__(choice_json, "".join(d for d in deltas if isinstance(d, str)))
        self.deltas = deltas
        self.closed_early = False
        self.opened = 0

    async def stream_complete(self, messages, *, max_tokens=300) -> AsyncIterator[str]:  # type: ignore[no-untyped-def]
        self.opened += 1
        try:
            for delta in self.deltas:
                if isinstance(delta, Exception):
                    raise delta
                yield delta
        except GeneratorExit:
            self.closed_early = True
            raise


def _service(llm: Any, runner: FakeRunner | None = None) -> ChatService:
    runner = runner or FakeRunner()
    return ChatService(llm, lambda _t: runner)


def _request(message: str = "bana yardımcı ol lütfen", **kw: Any) -> ChatRequest:
    return ChatRequest(message=message, locale="en", **kw)


async def _stream(
    service: ChatService, request: ChatRequest | None = None, **kw: Any
) -> tuple[list[str], Any]:
    sentences: list[str] = []

    async def on_sentence(text: str) -> None:
        sentences.append(text)

    response = await service.answer(request or _request(), TOKEN, on_sentence=on_sentence, **kw)
    return sentences, response


def _chunks(text: str, size: int = 7) -> list[str | Exception]:
    return [text[i : i + size] for i in range(0, len(text), size)]


@_sync
async def test_streaming_emits_sentences_and_prefix_plus_rest_is_the_answer() -> None:
    choose = choice("get_ride_summary", session_id=SID)
    plain = await _service(FakeLlm(choose, GOOD)).answer(_request(), TOKEN)
    llm = StreamLlm(choose, _chunks(GOOD))
    sentences, response = await _stream(_service(llm))
    assert sentences == [
        "The ride covered 12.3 km.",
        " It lasted 900 seconds.",
        " That was a calm ride.",
    ]
    assert response.source == "llm"
    assert response.answer == plain.answer == GOOD  # same text as the non-streamed path
    outcome = response.stream_outcome
    assert outcome.replaced is False
    assert "".join(sentences) + outcome.rest == response.answer
    assert outcome.rest == ""
    assert outcome.first_sentence_ms is not None and outcome.first_sentence_ms >= 0
    assert "stream_outcome" not in response.model_dump()


@_sync
async def test_a_leading_blank_and_a_slow_tail_keep_the_prefix_exact() -> None:
    choose = choice("get_ride_summary", session_id=SID)
    llm = StreamLlm(choose, ["\n  The ride covered 12.3 km.", " It lasted 900 seconds  \n"])
    sentences, response = await _stream(_service(llm))
    assert response.answer == "The ride covered 12.3 km. It lasted 900 seconds"
    assert "".join(sentences) + response.stream_outcome.rest == response.answer


@_sync
@pytest.mark.parametrize("bad", ["It lasted 99 seconds.", "It is safe to keep riding like this."])
async def test_a_failing_sentence_stops_the_stream_and_the_template_answers(bad: str) -> None:
    choose = choice("get_ride_summary", session_id=SID)
    text = f"The ride covered 12.3 km. {bad} Another sentence."
    llm = StreamLlm(choose, _chunks(text, 5))
    sentences, response = await _stream(_service(llm))
    assert sentences == ["The ride covered 12.3 km."]
    assert llm.closed_early  # the provider stream was closed, not drained
    assert response.source == "template"
    assert "99" not in response.answer
    outcome = response.stream_outcome
    assert outcome.replaced is True
    assert outcome.rest == response.answer


@_sync
async def test_a_rejected_first_sentence_emits_nothing_and_uses_the_next_provider() -> None:
    choose = choice("get_ride_summary", session_id=SID)
    bad = StreamLlm(choose, ["It lasted 99 seconds. Okay."])
    primary = OpenAICompatibleProvider(bad)  # type: ignore[arg-type]
    good = StreamLlm(choose, _chunks(GOOD))
    sentences, response = await _stream(_service(good), primary=primary, primary_ref=None)
    assert sentences[0] == "The ride covered 12.3 km."
    assert response.source == "llm"
    assert response.stream_outcome.replaced is False


@_sync
async def test_provider_error_before_emission_falls_through_after_it_uses_the_template() -> None:
    choose = choice("get_ride_summary", session_id=SID)
    failing = OpenAICompatibleProvider(StreamLlm(choose, [ProviderError("down", "upstream")]))  # type: ignore[arg-type]
    good = StreamLlm(choose, _chunks(GOOD))
    sentences, response = await _stream(_service(good), primary=failing)
    assert response.source == "llm" and len(sentences) == 3
    assert good.opened == 1

    midway = StreamLlm(choose, ["The ride covered 12.3 km. It la", ProviderError("cut", "network")])
    fallback_llm = StreamLlm(choose, _chunks(GOOD))
    sentences, response = await _stream(
        _service(fallback_llm),
        primary=OpenAICompatibleProvider(midway),  # type: ignore[arg-type]
    )
    assert sentences == ["The ride covered 12.3 km."]
    assert response.source == "template"
    assert fallback_llm.opened == 0  # no second provider after the client got a sentence
    assert response.stream_outcome.replaced is True


@_sync
async def test_template_first_answer_emits_no_sentence() -> None:
    llm = StreamLlm(choice(None), ["never used."])
    request = _request("last ride summary", session_id=SID)
    sentences, response = await _stream(_service(llm), request)
    assert sentences == []
    assert response.answer == "You rode 12.3 km in about 15 min."
    outcome = response.stream_outcome
    assert (outcome.replaced, outcome.rest, outcome.first_sentence_ms) == (
        False,
        response.answer,
        None,
    )
    assert llm.opened == 0


@_sync
async def test_without_a_callback_nothing_changes() -> None:
    choose = choice("get_ride_summary", session_id=SID)
    llm = StreamLlm(choose, _chunks(GOOD))
    response = await _service(llm).answer(_request(), TOKEN)
    assert response.answer == GOOD and response.stream_outcome is None
    assert llm.opened == 0  # `complete` was used, not the stream


# --- endpoint ----------------------------------------------------------------------------

PASSWORD = "a long enough pass"


def _client(tmp_path: Path, llm: Any, enabled: bool = True) -> tuple[TestClient, FakeRunner]:
    runner = FakeRunner()
    settings = Settings(
        data_dir=tmp_path / "data", api_token=TOKEN, max_upload_mb=1, chat_enabled=enabled
    )
    service = ChatService(llm, lambda _t: runner)
    return TestClient(create_app(settings, chat_service=service if enabled else None)), runner


def _events(text: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        assert name.startswith("event: ") and data.startswith("data: ")
        out.append((name[7:], json.loads(data[6:])))
    return out


def _post(client: TestClient, **extra: Any) -> httpx.Response:
    body = {"message": "bana yardımcı ol lütfen", "locale": "en", **extra}
    return client.post("/chat/stream", json=body, headers=AUTH)


def test_endpoint_streams_sentences_then_done(tmp_path: Path) -> None:
    choose = choice("get_ride_summary", session_id=SID)
    client, _ = _client(tmp_path, StreamLlm(choose, _chunks(GOOD)))
    resp = _post(client)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _events(resp.text)
    names = [n for n, _ in events]
    assert names == ["sentence", "sentence", "sentence", "done"]
    spoken = "".join(d["text"] for n, d in events if n == "sentence")
    done = events[-1][1]
    assert set(done) == {"response", "replaced", "rest", "first_sentence_ms"}
    assert done["replaced"] is False and done["rest"] == ""
    assert spoken + done["rest"] == done["response"]["answer"] == GOOD
    assert done["first_sentence_ms"] >= 0
    plain = client.post("/chat", json={"message": "x", "locale": "en"}, headers=AUTH).json()
    assert set(done["response"]) == set(plain)  # the same ChatResponse shape


def test_endpoint_replaced_and_error_events(tmp_path: Path) -> None:
    choose = choice("get_ride_summary", session_id=SID)
    client, _ = _client(tmp_path, StreamLlm(choose, ["The ride covered 12.3 km. It took 99 s."]))
    done = _events(_post(client).text)[-1][1]
    assert done["replaced"] is True and done["rest"] == done["response"]["answer"]

    class Broken(StreamLlm):
        async def complete(self, *a: Any, **k: Any) -> str:
            raise RuntimeError("secret internals")

    client, _ = _client(tmp_path / "b", Broken(choose, []))
    events = _events(_post(client).text)
    assert events[-1] == ("error", {"detail": "chat failed"})  # no internals
    # a failure outside the provider chain (the saved state) reports only a generic detail
    client, runner = _client(tmp_path / "c", StreamLlm(choose, _chunks(GOOD)))

    def explode(*a: Any, **k: Any) -> Any:
        raise RuntimeError("internal path /etc/secret")

    client.app.state.chat_store.add_message = explode  # type: ignore[attr-defined]
    user = _register(client)
    events = _events(client.post("/chat/stream", json={"message": "x"}, headers=user).text)
    assert events[-1] == ("error", {"detail": "chat failed"})


def test_endpoint_pre_stream_errors_stay_json(tmp_path: Path) -> None:
    choose = choice("get_ride_summary", session_id=SID)
    client, _ = _client(tmp_path, StreamLlm(choose, _chunks(GOOD)))
    body = {"message": "hi"}
    assert client.post("/chat/stream", json=body).status_code == 401
    bad = client.post("/chat/stream", json=body, headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 401
    assert client.post("/chat/stream", json={}, headers=AUTH).status_code == 422
    assert _post(client, conversation_id="0" * 32).status_code == 403  # operator token
    disabled, _ = _client(tmp_path / "off", FakeLlm(""), enabled=False)
    off = _post(disabled)
    assert off.status_code == 503 and off.json() == {"detail": "chat disabled"}


def _register(client: TestClient) -> dict[str, str]:
    accounts = client.app.state.accounts  # type: ignore[attr-defined]
    vehicle, code = accounts.create_vehicle("Bike", ("dev-a",))
    resp = client.post(
        "/auth/register",
        json={"username": "rider", "password": PASSWORD, "vehicle_id": vehicle, "claim_code": code},
    )
    assert resp.status_code == 201, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def test_endpoint_stores_the_conversation_exactly_once(tmp_path: Path) -> None:
    choose = choice("get_ride_summary", session_id=SID)
    client, _ = _client(tmp_path, StreamLlm(choose, _chunks(GOOD)))
    user = _register(client)
    resp = client.post("/chat/stream", json={"message": "tell me", "locale": "en"}, headers=user)
    done = _events(resp.text)[-1][1]
    cid = done["response"]["conversation_id"]
    assert cid
    detail = client.get(f"/conversations/{cid}", headers=user).json()
    texts = [(m["role"], m["text"]) for m in detail["messages"]]
    assert texts == [("user", "tell me"), ("assistant", GOOD)]
    assert len(client.get("/conversations", headers=user).json()["conversations"]) == 1
