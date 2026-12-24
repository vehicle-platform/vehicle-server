"""A question about a period answers for the period, never for the newest ride alone."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import pytest

from vehicle_server.chat import answers, period
from vehicle_server.chat.models import ChatRequest
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import route
from vehicle_server.chat.service import ChatService

from .test_conversations import NEWEST, OLDEST, Llm, Runner

TODAY = date(2026, 12, 24)  # a Thursday
TOOLS = {"get_ride_summary", "compute_signal_stats", "list_sessions", "query_ride_history"}


@pytest.mark.parametrize(
    ("message", "start", "end"),
    [
        ("How far did I ride this month?", "2026-12-01", "2026-12-24"),
        ("Bu ay kaç km yaptım?", "2026-12-01", "2026-12-24"),
        ("How many rides last week?", "2026-12-14", "2026-12-20"),
        ("Bu hafta kaç km?", "2026-12-21", "2026-12-24"),
        ("geçen ay kaç km sürdüm", "2026-11-01", "2026-11-30"),
        ("km last year", "2025-01-01", "2025-12-31"),
        ("km in the last 7 days", "2026-12-18", "2026-12-24"),
        ("son 7 günde kaç km", "2026-12-18", "2026-12-24"),
    ],
)
def test_named_period(message: str, start: str, end: str) -> None:
    found = period.named_period(message, TODAY)
    assert found == period.Period(date.fromisoformat(start), date.fromisoformat(end))


def test_total_and_what_is_no_period() -> None:
    assert period.named_period("Toplam kaç km sürdüm?", TODAY) == period.Period(None, TODAY)
    for message in (
        "How many km in total on my last ride?",
        "son sürüşte toplam kaç km yaptım",
        "How far did I ride?",
        "bu ayar doğru mu",  # "this setting" starts like the Turkish "this month"
        "this week and last week",
    ):
        assert period.named_period(message, TODAY) is None


class _Rides(Runner):
    """The runner of the conversation tests plus the history tool."""

    async def list_tools(self) -> Any:
        tools = list(await super().list_tools())
        if any(t.name == "query_ride_history" for t in tools):
            return tools
        return [*tools, type(tools[0])("query_ride_history", "", {"properties": {}})]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name != "query_ride_history":
            return await super().call_tool(name, arguments)
        self.calls.append((name, arguments))
        return _history([10.25, 20.5], arguments["start_date"], arguments["end_date"])


def _history(values: list[float | None], start: str = "2026-12-01", end: str = "2026-12-24") -> Any:
    return {
        "start_utc": f"{start}T00:00:00+00:00",
        "end_utc": f"{end}T23:59:59+00:00",
        "count": len(values),
        "sessions": [{"ride": {"values": {"ride_distance": v}}} for v in values],
    }


def _ask(message: str, today: date = TODAY) -> tuple[Any, Runner]:
    runner = _Rides()
    service = ChatService(Llm(), lambda _t: runner, today=lambda: today)  # type: ignore[arg-type]
    return asyncio.run(service.answer(ChatRequest(message=message), "token")), runner


def test_a_total_adds_every_ride() -> None:
    out, _ = _ask("How many km in total?")
    assert out.tool.arguments == {"start_date": "2026-11-22", "end_date": "2026-12-24"}
    assert out.answer == "From 22 Nov to 24 Dec you have 2 rides. Total distance: 30.8 km."


def test_a_count_of_a_period() -> None:
    out, _ = _ask("How many rides last week?")
    assert out.answer == "From 14 Dec to 20 Dec you have 2 rides."


def test_another_question_uses_the_newest_ride_of_the_period_and_names_it() -> None:
    out, _ = _ask("What was the highest coolant temperature last month?")
    assert out.tool.arguments["session_id"] == NEWEST
    assert out.answer.startswith("On your 24 Nov ride:")
    none, runner = _ask("What was the highest coolant temperature this month?")
    assert none.answer == "No ride is recorded from 1 Dec to 24 Dec."
    assert [name for name, _ in runner.calls] == ["list_sessions"]
    older, _ = _ask("What was the highest coolant temperature last week?", date(2026, 11, 23))
    assert older.tool.arguments["session_id"] == OLDEST  # Sunday 22 November


@pytest.mark.parametrize(
    ("values", "text"),
    [
        ([], "No ride is recorded from 1 Dec to 24 Dec."),
        ([12.0], "From 1 Dec to 24 Dec you have 1 ride. Total distance: 12.0 km."),
        (
            [12.0, None],
            "From 1 Dec to 24 Dec you have 2 rides. "
            "Total distance of the 1 with a stored value: 12.0 km.",
        ),
        (
            [None],
            "From 1 Dec to 24 Dec you have 1 ride. None of them has a stored value for this.",
        ),
    ],
)
def test_a_sum_over_some_rides_says_so(values: list[float | None], text: str) -> None:
    plan = Plan("query_ride_history", {}, "period_distance")
    assert answers.render(plan, _history(values), "en") == text


def test_two_years_are_named_with_their_year() -> None:
    result = _history([1.0], "2025-12-01")
    text = answers.render(Plan("query_ride_history", {}, "period_distance"), result, "en")
    assert text is not None and text.startswith("From 1 Dec 2025 to 24 Dec 2026 ")


@pytest.mark.parametrize(
    ("question", "focus", "basis"),
    [
        ("Which was my longest ride?", "period_longest", "distance"),
        ("En uzun sürüşüm hangisi?", "period_longest", "distance"),
        ("What was my shortest ride this month?", "period_shortest", "distance"),
        ("Süre olarak en uzun sürüşüm hangisi?", "period_longest", "time"),
    ],
)
def test_longest_and_shortest_ride_route(question: str, focus: str, basis: str) -> None:
    async def listed() -> list[tuple[str, str]]:
        return [(NEWEST, "2026-11-24T10:00:00Z"), (OLDEST, "2026-11-22T10:00:00Z")]

    found = asyncio.run(period.resolve(question, TOOLS, listed, TODAY))
    assert found is not None and found.plan is not None
    assert (found.plan.focus, found.plan.parts) == (focus, (basis,))


def test_the_longest_ride_is_named_with_its_date() -> None:
    result = _history([12.0, 40.0, None])
    for day, session in zip((3, 9, 12), result["sessions"], strict=True):
        session["created_utc"] = f"2026-12-{day:02d}T09:00:00Z"
    text = answers.render(
        Plan("query_ride_history", {}, "period_longest", ("distance",)), result, "en"
    )
    assert text == (
        "Your longest ride from 1 Dec to 24 Dec was on 9 Dec: 40.0 km. Rides compared: 2."
    )


@pytest.mark.parametrize(
    ("question", "focus"),
    [
        ("How many times did I ride this week?", "sessions"),
        ("Bu hafta kaç kez sürdüm?", "sessions"),
        ("Geçen ay ne kadar yol yaptım?", "distance"),
    ],
)
def test_other_wordings_of_a_count_and_a_distance(question: str, focus: str) -> None:
    plan = route(question, {"list_sessions", "get_ride_summary", "query_ride_history"})
    assert plan is not None and plan.focus == focus
