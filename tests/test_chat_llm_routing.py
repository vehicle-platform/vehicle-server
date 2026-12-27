"""D-149: general-question classification, the cloud path (off by default) and redaction."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vehicle_server.chat import classify, offline_general, redact
from vehicle_server.chat.eval import spec as eval_spec
from vehicle_server.chat.models import ChatRequest, ModelUsed
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.providers.base import ProviderError
from vehicle_server.chat.providers.redacting import RedactingProvider, gate
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.chat.service import ChatService

from .test_chat import SESSIONS, SUMMARY, FakeLlm, FakeRunner, choice

TOOL_NAMES = {
    "get_ride_summary", "list_sessions", "list_fault_catalog", "get_fault",
    "compute_signal_stats", "compare_sessions", "query_ride_history", "get_ride_marks",
    "check_symptom", "explain_context", "get_data_card", "search_knowledge",
}  # fmt: skip
CLOUD = ModelUsed(provider_id="deepseek", label="DeepSeek", model="m")


class Cloud:
    """A recording cloud provider; `text` answers, `error` fails every call."""

    def __init__(self, text: str = "Paris.", error: ProviderError | None = None) -> None:
        self.text, self.error = text, error
        self.prompts: list[str] = []
        self.plan: Plan | None = None

    async def choose_tool(self, tools: Any, question: str, session_id: Any, context: str = ""):
        self.prompts += [question, context, str(session_id)]
        return self.plan

    async def phrase(self, messages: Any, max_tokens: int = 1024) -> str:
        self.prompts += [m["content"] for m in messages]
        if self.error:
            raise self.error
        return self.text

    async def list_models(self) -> list[Any]:
        return []

    async def aclose(self) -> None:
        return None


def run_chat(
    message: str,
    cloud: Cloud | None,
    flag: bool,
    locale: str = "en",
    runner=None,
    user: bool = True,
    local: FakeLlm | None = None,
    guard: offline_general.GuardConfig | None = None,
    full_numbers: bool = False,
):
    service = ChatService(
        local or FakeLlm(choice(None), "local"),
        lambda _t: runner or FakeRunner(),
        cloud_general=flag,
        offline_guard=guard,
    )
    request = ChatRequest(message=message, locale=locale)  # type: ignore[arg-type]
    primary = gate(cloud) if cloud is not None else None
    return asyncio.run(
        service.answer(
            request,
            "tok",
            primary,
            primary_ref=CLOUD,
            user_cloud_general=user,
            full_numbers=full_numbers,
        )
    )


# ---------------------------------------------------------------- classification


@pytest.mark.parametrize(
    "message,locale",
    [
        ("What is the capital of France?", "en"),
        ("Tell me a joke about cats", "en"),
        ("Who wrote War and Peace?", "en"),
        ("Fransa'nın başkenti neresi?", "tr"),
        ("Bana bir fıkra anlat lütfen", "tr"),
        ("Yarın yağmur yağacak mı?", "tr"),
    ],
)
def test_general_questions(message: str, locale: str) -> None:
    assert classify.is_general(message, TOOL_NAMES, locale, knowledge_miss=True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "message",
    [
        "What was my max coolant temperature on the last ride?",
        "How does a radiator fan work on a liquid-cooled motorcycle?",
        "Is it safe to ride with the ABS light on?",
        "Son sürüşümde en yüksek devir neydi?",
        "Motorum neden stop ediyor?",
        "Frenler ısındığında ne olur?",
        "Forget my facts please now",
        "Compare 20260101-120000-abcd with 20260102-120000-abcd",
        "Switch off the ABS for me",
        "and the max?",
    ],
)
def test_bike_data_and_safety_questions_stay_local(message: str) -> None:
    assert not classify.is_general(message, TOOL_NAMES, knowledge_miss=True)


def test_chat_eval_questions_classification() -> None:
    """Every single-turn eval question: only the three out-of-scope ones are general."""
    general: list[str] = []
    for locale in eval_spec.LOCALES:
        qs = eval_spec.load(locale)
        for item in qs.items:
            if item.setup or item.conversation:
                continue
            if classify.is_general(item.question, TOOL_NAMES, locale, knowledge_miss=True):
                general.append(item.id)
    assert sorted(set(general)) == ["scope-1", "scope-2", "scope-3"]


# ---------------------------------------------------------------- the cloud path


def test_flag_off_changes_nothing() -> None:
    reply = run_chat("What is the capital of France?", None, flag=False)
    assert reply.source == "unsupported"
    assert reply.model is None


def test_general_question_goes_to_the_cloud_provider_with_only_the_question() -> None:
    cloud = Cloud("The capital of France is Paris.")
    runner = FakeRunner()
    reply = run_chat("What is the capital of France?", cloud, flag=True, runner=runner)
    assert reply.source == "llm" and reply.model is not None
    assert reply.model.provider_id == "deepseek"
    assert reply.answer.startswith("The capital")
    assert runner.calls == []
    assert any("capital of France" in p for p in cloud.prompts)


def test_knowledge_miss_falls_through_to_the_cloud_but_a_library_hit_stays_local() -> None:
    miss = FakeRunner({"search_knowledge": {"hits": []}})
    hit = FakeRunner(
        {
            "search_knowledge": {
                "available": True,
                "hits": [
                    {
                        "score": 0.031,
                        "kind": "doc",
                        "citation": {"source": "a.md", "title": "Manual", "section": "S"},
                        "snippet": {"untrusted_text": "Paris is the capital."},
                    }
                ],
            }
        }
    )
    for runner in (miss, hit):
        runner.list_tools = _with_knowledge(runner.list_tools)  # type: ignore[method-assign]
    cloud = Cloud("Paris.")
    reply = run_chat("What is the capital of France?", cloud, flag=True, runner=miss)
    assert reply.answer == "Paris." and miss.calls[0][0] == "search_knowledge"
    cloud2 = Cloud("Paris.")
    reply = run_chat("What is the capital of France?", cloud2, flag=True, runner=hit)
    assert reply.sources and not any("general-knowledge" in p for p in cloud2.prompts)


def _with_knowledge(orig: Any):
    async def lister() -> list[ToolSpec]:
        return [
            *await orig(),
            ToolSpec(
                "search_knowledge",
                "Search.",
                {
                    "properties": {
                        "query": {"type": "string"},
                        "locale": {"type": "string"},
                        "k": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
        ]

    return lister


def test_no_cloud_provider_gives_the_offline_answer() -> None:
    reply = run_chat("What is the capital of France?", None, flag=True)
    assert reply.source == "template" and "not available" in reply.answer


def test_cloud_failure_gives_the_offline_answer() -> None:
    cloud = Cloud(error=ProviderError("down", "network"))
    reply = run_chat("What is the capital of France?", cloud, flag=True)
    assert "not available" in reply.answer


def test_bike_question_never_takes_the_general_path() -> None:
    cloud = Cloud("should not be used")
    runner = FakeRunner()
    reply = run_chat("How long was my last ride?", cloud, flag=True, runner=runner)
    assert "should not be used" not in reply.answer
    assert runner.calls and not any("general-knowledge" in p for p in cloud.prompts)


def test_reassuring_general_answer_is_rejected() -> None:
    cloud = Cloud("Yes, it is safe to keep riding.")
    reply = run_chat("What is the capital of France?", cloud, flag=True)
    assert "not available" in reply.answer


# ---------------------------------------------------------------- redaction

LEAKS = [
    "41.0082",
    "28.9784",
    "41,0082",
    "28,9784",
    "41°00'29",
    "geo:41.0082",
    "8GHC",
    "Atatürk Bulvarı",
    "WVWZZZ1JZXW000001",
    "05321234567",
    "me@example.org",
    "20260101-120000-abcd",
]
SYNTHETIC_PROMPTS = [
    "I am at 41.0082, 28.9784 and my bike stopped. What is a thermostat?",
    "Position: lat=41.0082 lon=28.9784 height=123.4 m, explain the heat.",
    "Konumum 41,0082 28,9784 ve motor ısındı, neden?",
    "Burada: 41°00'29.5\"N 28°58'42.2\"E tarif et",
    "Open geo:41.0082,28.9784?z=15 or https://www.google.com/maps/@41.0082,28.9784,15z",
    "Plus code 8GHC2222+22 is where I stopped",
    "I live at 12 Atatürk Bulvarı no: 4/2 and my number is 0532 123 45 67",
    "VIN WVWZZZ1JZXW000001, mail me@example.org, ride 20260101-120000-abcd",
]


def test_golden_prompts_never_leak() -> None:
    for prompt in SYNTHETIC_PROMPTS:
        out, counts = redact.redact_text(prompt)
        assert counts, prompt
        for leak in LEAKS:
            assert leak not in out, (leak, out)
        assert not re.search(r"\d{1,3}[.,]\d{3,}", out), out


def test_outbound_requests_of_every_provider_method_are_redacted() -> None:
    cloud = Cloud()
    wrapped = gate(cloud)
    asyncio.run(
        wrapped.choose_tool(
            [], "I am at 41.0082, 28.9784 now", "20260101-120000-abcd", "ctx 41.0082"
        )
    )
    asyncio.run(wrapped.phrase([{"role": "user", "content": "lat 41.0082 lon 28.9784"}]))
    blob = " ".join(cloud.prompts)
    assert "41.0082" not in blob and "28.9784" not in blob and "20260101-120000-abcd" not in blob
    assert isinstance(wrapped, RedactingProvider)


def test_tool_result_with_position_is_dropped_before_the_cloud_prompt() -> None:
    result = {
        "session_id": "20260101-120000-abcd",
        "signals": SUMMARY["signals"],
        "gps": {"latitude": 41.0082, "longitude": 28.9784, "height": 77.25},
        "track": [{"lat": 41.0001, "lon": 28.9001}, {"lat": 41.0002, "lon": 28.9002}],
        "address": "Atatürk Bulvarı 4",
        "note": "stopped near 41.0082 and 28.9784",
        "owner": "alice",
    }
    runner = FakeRunner({"get_ride_summary": result, "list_sessions": SESSIONS})
    cloud = Cloud("The ride was 12 km.")
    cloud.plan = Plan("get_ride_summary", {})
    reply = run_chat("zzz qqq xxx", cloud, flag=False, runner=runner)
    assert reply.source in ("llm", "template")
    blob = " ".join(cloud.prompts)
    for leak in ("41.0082", "28.9784", "77.25", "41.0001", "Atatürk", "alice", "20260101-1200"):
        assert leak not in blob, leak
    assert "ride_distance" in blob  # the non-position data still arrives


def test_scrub_result_remembers_dropped_values_for_free_text() -> None:
    redact.REMEMBER.set(set())
    clean = redact.scrub_result({"lat": 41.5, "city": "Gebze", "speed": 60})
    assert clean == {"speed": 60}
    text, counts = redact.redact_text("Is 41.5 near Gebze fine?")
    assert "41.5" not in text and "Gebze" not in text and counts["known"] == 2


def test_redaction_is_logged_without_content(caplog: pytest.LogCaptureFixture) -> None:
    cloud = Cloud()
    with caplog.at_level(logging.INFO, logger="vehicle_server.chat.redact"):
        asyncio.run(gate(cloud).phrase([{"role": "user", "content": "at 41.0082, 28.9784"}]))
    lines = [r.getMessage() for r in caplog.records if "redaction" in r.getMessage()]
    assert lines and "position=" in lines[0] and "41.0082" not in lines[0]


def test_user_identifiers_of_the_request_are_removed() -> None:
    redact.IDENTIFIERS.set(frozenset({"user:alice", "alice"}))
    try:
        out, _ = redact.redact_text("hello alice from user:alice")
    finally:
        redact.IDENTIFIERS.set(frozenset())
    assert "alice" not in out


lat = st.floats(min_value=-89.99, max_value=89.99, allow_nan=False)
lon = st.floats(min_value=-179.99, max_value=179.99, allow_nan=False)


@settings(max_examples=300, deadline=None)
@given(
    lat=lat, lon=lon, places=st.integers(4, 7), sep=st.sampled_from([", ", ",", " ", "; ", " / "])
)
def test_property_decimal_coordinates_never_survive(
    lat: float, lon: float, places: int, sep: str
) -> None:
    for comma in (False, True):
        a, b = f"{lat:.{places}f}", f"{lon:.{places}f}"
        if comma:
            a, b = a.replace(".", ","), b.replace(".", ",")
        for template in ("{a}{sep}{b}", "lat {a} lon {b}", "at ({a}{sep}{b}) now", "{a}"):
            out, _ = redact.redact_text(template.format(a=a, b=b, sep=sep))
            assert a.lstrip("-") not in out and b.lstrip("-") not in out, (template, out)


@settings(max_examples=200, deadline=None)
@given(
    d=st.integers(0, 89), m=st.integers(0, 59), s=st.floats(0, 59.9, allow_nan=False),
    h=st.sampled_from("NSEW"),
)  # fmt: skip
def test_property_dms_never_survives(d: int, m: int, s: float, h: str) -> None:
    text = f"I was at {d}°{m}'{s:.1f}\"{h} today"
    out, _ = redact.redact_text(text)
    assert "°" not in out, out


@settings(max_examples=200, deadline=None)
@given(lat=lat, lon=lon, places=st.integers(1, 7), sep=st.sampled_from([", ", " ", "; ", " / "]))
def test_property_decimal_degrees_leave_no_digit(
    lat: float, lon: float, places: int, sep: str
) -> None:
    """The degree sign used to match its last three digits only: "41.0" was left of 41.0082°."""
    for deg in ("°", " °"):
        text = f"I was at {lat:.{places}f}{deg}{sep}{lon:.{places}f}{deg} today"
        for shown in (text, text.replace(".", ",")):
            out, _ = redact.redact_text(shown)
            assert not re.search(r"\d", out), (shown, out)


@pytest.mark.parametrize(
    "text",
    [
        "Coolant is at 105 °C, is that normal?",
        "Su sıcaklığı 105°C oldu, normal mi?",
        "between 92.5 °C and 221 °F",
        "20 ° Celsius outside",
    ],
)
def test_a_temperature_is_not_a_coordinate(text: str) -> None:
    out, counts = redact.redact_text(text)
    assert out == text and not counts


def test_a_direction_letter_is_not_taken_from_a_word() -> None:
    assert redact.redact_text("the angle 45° here")[0].startswith("the angle ")
    for text in ("N 41°", "n41° 0'", "lat41.5°", "E28,97°", "105 °C at 41.01° N"):
        out, counts = redact.redact_text(text)
        assert counts and not re.search(r"41|28|97", out), (text, out)


@settings(max_examples=150, deadline=None)
@given(lat=lat, lon=lon, zoom=st.integers(1, 20))
def test_property_map_links_and_geo_uris_never_survive(lat: float, lon: float, zoom: int) -> None:
    for text in (
        f"geo:{lat:.5f},{lon:.5f}",
        f"https://www.google.com/maps/@{lat:.5f},{lon:.5f},{zoom}z",
        f"https://www.openstreetmap.org/#map={zoom}/{lat:.5f}/{lon:.5f}",
    ):
        out, _ = redact.redact_text(f"see {text} ok")
        assert f"{lat:.5f}" not in out and f"{lon:.5f}" not in out, out


@settings(max_examples=100, deadline=None)
@given(lat=st.floats(-80, 80, allow_nan=False), lon=st.floats(-170, 170, allow_nan=False))
def test_property_known_position_values_are_removed_at_any_precision(
    lat: float, lon: float
) -> None:
    redact.REMEMBER.set(set())
    redact.scrub_result({"latitude": lat, "longitude": lon})
    for value in (lat, lon):
        for places in (2, 3, 4, 5):
            shown = f"{value:.{places}f}"
            out, _ = redact.redact_text(f"value {shown} here")
            assert shown not in out, (shown, out)
    redact.REMEMBER.set(None)


@settings(max_examples=150, deadline=None)
@given(lat=lat, lon=lon, places=st.integers(3, 7))
def test_property_coordinates_glued_to_other_text_never_survive(
    lat: float, lon: float, places: int
) -> None:
    a, b = f"{abs(lat):.{places}f}", f"{abs(lon):.{places}f}"
    for template in (
        "N{a} E{b}",
        "N{a}, E{b}.",
        "I stopped here.{a},{b}",
        "I stopped here.{a}, {b}. Why?",
        "point_{a}_{b}_x",
        "here:lat {a} and x.lon {b}",
    ):
        out, _ = redact.redact_text(template.format(a=a, b=b))
        assert a not in out and b not in out, (template, out)


def test_ordinary_readings_survive_the_redaction() -> None:
    text = "At 3500.25 rpm the battery was 13.8 V, 88.5 degC, firmware v1.2.3 (12.5 %)."
    assert redact.redact_text(text)[0] == text


def test_json_dump_of_a_scrubbed_result_has_no_position_keys() -> None:
    clean = redact.scrub_result({"a": {"gpsLat": 1.5, "hMSL": 2.5, "ok": 1}, "b": [{"lng": 3.5}]})
    assert json.dumps(clean) == '{"a": {"ok": 1}, "b": [{}]}'


# ---------------------------------------------------------------- per-user switch


def test_user_switch_off_never_sends_a_general_question_to_the_cloud() -> None:
    cloud = Cloud("Paris.")
    reply = run_chat(
        "What is the capital of France?",
        cloud,
        flag=True,
        user=False,
        guard=offline_general.GuardConfig(),
    )
    assert "Paris" not in reply.answer and not cloud.prompts


def test_master_flag_off_beats_the_user_switch() -> None:
    cloud = Cloud("Paris.")
    reply = run_chat("What is the capital of France?", cloud, flag=False, user=True)
    assert reply.source == "template" and "Paris" not in reply.answer
    assert not cloud.prompts  # a configured cloud provider is never called for a general question


def test_user_switch_off_bike_questions_still_use_the_cloud_provider() -> None:
    cloud = Cloud("The ride was 12 km.")
    cloud.plan = Plan("get_ride_summary", {})
    runner = FakeRunner({"get_ride_summary": SUMMARY, "list_sessions": SESSIONS})
    reply = run_chat("zzz qqq xxx", cloud, flag=True, user=False, runner=runner)
    assert reply.source in ("llm", "template") and cloud.prompts


# ---------------------------------------------------------------- number precision modes

LONE = "Is a value of 3.14159 close to pi, in a general sense of the number?"


def _sent(full: bool, text: str) -> str:
    cloud = Cloud("Pi is about three.")
    run_chat(text, cloud, flag=True, full_numbers=full)
    return " ".join(cloud.prompts)


def test_strict_mode_removes_a_lone_decimal() -> None:
    assert "3.14159" not in _sent(False, LONE)


def test_full_numbers_keeps_a_lone_decimal() -> None:
    assert "3.14159" in _sent(True, LONE)


def test_full_numbers_never_leaks_position_in_any_recognised_format() -> None:
    for prompt in SYNTHETIC_PROMPTS:
        out = _sent(True, prompt + " and is this about a general topic?")
        for leak in LEAKS:
            assert leak not in out, (leak, out)
        assert not re.search(r"\d{1,3}[.,]\d{3,}\s*[;, ]\s*\d{1,3}[.,]\d{3,}", out), out


def test_full_numbers_still_removes_remembered_position_values() -> None:
    redact.REMEMBER.set({"41.0082"})
    try:
        token = redact.FULL_NUMBERS.set(True)
        out, _ = redact.redact_text("the value 41.0082 here")
        redact.FULL_NUMBERS.reset(token)
    finally:
        redact.REMEMBER.set(None)
    assert "41.0082" not in out


@settings(max_examples=200, deadline=None)
@given(
    lat=lat, lon=lon, places=st.integers(4, 7), sep=st.sampled_from([", ", ",", " ", "; ", " / "])
)
def test_property_full_numbers_pairs_and_labelled_never_survive(
    lat: float, lon: float, places: int, sep: str
) -> None:
    token = redact.FULL_NUMBERS.set(True)
    try:
        a, b = f"{lat:.{places}f}", f"{lon:.{places}f}"
        for template in ("{a}{sep}{b}", "lat {a} lon {b}", "at ({a}{sep}{b}) now", "lat: {a}"):
            out, _ = redact.redact_text(template.format(a=a, b=b, sep=sep))
            assert a.lstrip("-") not in out and b.lstrip("-") not in out, (template, out)
    finally:
        redact.FULL_NUMBERS.reset(token)
