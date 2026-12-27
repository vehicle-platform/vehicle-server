"""A question that names one day answers for that day, never for the newest ride instead."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import pytest

from vehicle_server.chat import answers, dayref
from vehicle_server.chat.models import ChatRequest
from vehicle_server.chat.service import ChatService

from .test_conversations import MIDDLE, NEWEST, Llm, Runner

TODAY = date(2026, 11, 25)  # the rides are of 24, 23 and 22 November
TOOLS = {"get_ride_summary", "compute_signal_stats", "list_sessions", "check_symptom"}


@pytest.mark.parametrize(
    ("message", "day"),
    [
        ("How far did I ride yesterday?", "2026-11-24"),
        ("Dün kaç km yaptım?", "2026-11-24"),
        ("Bugün motor çok ısındı mı?", "2026-11-25"),
        ("How was the ride on 22 November?", "2026-11-22"),
        ("the ride of November 22nd, 2025", "2025-11-22"),
        ("22 Aralık'taki sürüşüm nasıldı?", "2025-12-22"),  # no year: never in the future
        ("the ride on the 3rd of Dec", "2025-12-03"),
        ("29 February ride", "2024-02-29"),
        ("How was the ride of 2026-11-23?", "2026-11-23"),
        ("How was my last ride?", None),
        ("noise since yesterday", None),
        ("the day before yesterday", None),
        ("dünden beri ses var", None),
        ("dünyanın en hızlı motoru", None),  # "world" starts like the Turkish "yesterday"
        ("may I ride 20 km?", None),
        ("31 November ride", None),
        ("rides on 22 November and 23 November", None),
        ("compare it with yesterday", None),
        ("how was 20261124-100000-aaaa yesterday", None),
    ],
)
def test_named_day(message: str, day: str | None) -> None:
    found = dayref.named_day(message, TODAY)
    assert (found.isoformat() if found else None) == day


def _ask(message: str, today: date = TODAY, **request: Any) -> tuple[Any, Runner]:
    runner = Runner()
    service = ChatService(Llm(), lambda _t: runner, today=lambda: today)  # type: ignore[arg-type]
    out = asyncio.run(service.answer(ChatRequest(message=message, **request), "token"))
    return out, runner


def test_the_named_day_picks_the_ride() -> None:
    out, _ = _ask("What was the highest coolant temperature on 23 November?")
    assert out.tool.arguments["session_id"] == MIDDLE
    assert out.answer.startswith("On your 23 Nov ride:")


@pytest.mark.parametrize(
    "message", ["How was the ride on 23 November?", "23 Kasım sürüşü nasıldı?"]
)
def test_a_ride_question_without_a_topic_is_the_summary(message: str) -> None:
    out, _ = _ask(message)
    assert (out.tool.name, out.tool.arguments["session_id"]) == ("get_ride_summary", MIDDLE)


def test_a_day_without_a_ride_is_said_not_replaced() -> None:
    out, runner = _ask("How far did I ride yesterday?", date(2026, 11, 26))
    assert out.answer == "No ride is recorded on 25 Nov. The newest one is from 24 Nov."
    assert [name for name, _ in runner.calls] == ["list_sessions"]


def test_a_count_question_counts_the_day() -> None:
    out, _ = _ask("How many rides did I do yesterday?")
    assert out.answer == "1 ride is recorded on 24 Nov."


def test_a_pinned_ride_and_a_symptom_are_not_touched() -> None:
    pinned, _ = _ask("What was the highest coolant temperature yesterday?", session_id=MIDDLE)
    assert pinned.tool.arguments["session_id"] == MIDDLE
    symptom, _ = _ask("The bike does not start today", date(2026, 12, 1))
    assert "No ride is recorded" not in symptom.answer


def _resolve(rides: list[tuple[str, str]], max_listed: int | None = None) -> Any:
    async def listed() -> list[tuple[str, str]]:
        return rides

    question = "What was the highest coolant temperature yesterday?"
    return asyncio.run(dayref.resolve(question, TOOLS, listed, TODAY, "en", max_listed))


def test_several_rides_on_the_day_are_named() -> None:
    found = _resolve([(NEWEST, "2026-11-24T10:00:00Z"), (MIDDLE, "2026-11-24T08:00:00Z")])
    assert (found.session_id, found.rides_on_day) == (NEWEST, 2)
    text = answers.with_assumed("x", found.ride_date, "en", found.rides_on_day)
    assert text == "You have 2 rides on 24 Nov. On the newest one: x"


def test_a_cut_ride_list_never_proves_a_missing_day() -> None:
    rides = [(MIDDLE, "2026-11-20T10:00:00Z")]
    assert _resolve(rides).notice == "day_no_ride"
    assert _resolve(rides, max_listed=1) is None
    assert _resolve([]) is None
