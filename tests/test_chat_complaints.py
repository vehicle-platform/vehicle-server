"""A fault the rider describes reaches the fault catalog, not the statistics of a topic word."""

from __future__ import annotations

import pytest

from vehicle_server.chat.complaints import asks_advice, is_complaint
from vehicle_server.chat.router import route
from vehicle_server.defs import faults

TOOLS = {
    "check_symptom",
    "compute_signal_stats",
    "get_data_card",
    "get_ride_summary",
    "get_ride_marks",
    "list_fault_catalog",
}


def _listed() -> list[tuple[str, str]]:
    english = [("en", p) for f in faults.FAULTS.values() for p in f.get("complaints", ())]
    other = [
        (locale, p)
        for locale, table in faults.COMPLAINTS_I18N.items()
        for phrases in table.values()
        for p in phrases
    ]
    return english + other


def test_no_catalog_phrase_is_answered_with_a_statistic() -> None:
    wrong = []
    for _, phrase in _listed():
        plan = route(phrase, TOOLS)
        if plan is not None and plan.tool != "check_symptom":
            wrong.append((phrase, plan.tool))
    assert wrong == []


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("My bike keeps overheating in traffic", True),
        ("The battery is just not charging anymore", True),
        ("Motor aşırı ısınıyor, ne yapmalıyım?", True),
        ("Vites kaçırıyor", True),
        ("Did the engine overheat?", False),  # the ride's numbers answer it
        ("How high was my idle?", False),
        ("Rölantim kaçtı?", False),
        ("Motor çalışıyor mu?", False),  # not the negated form
        ("Battery voltage", False),
        ("", False),
    ],
)
def test_is_complaint(message: str, expected: bool) -> None:
    assert is_complaint(message) is expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("What tyre pressure should I use?", True),
        ("Lastik basıncı kaç olmalı?", True),
        ("Brakes are spongy, which pads should I use?", False),  # a fault is described too
        ("My tyre is flat", False),
    ],
)
def test_asks_advice(message: str, expected: bool) -> None:
    assert asks_advice(message) is expected
