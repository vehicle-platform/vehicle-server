"""A fuel consumption question is about litres, never answered with the fuel trim."""

from __future__ import annotations

from typing import Any

import pytest

from vehicle_server.chat import answers
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import route

TOOLS = {"get_ride_summary", "get_data_card", "check_symptom"}
PLAN = Plan("get_ride_summary", {}, "fuel_use")
USED = {"name": "ride_fuel_used", "value": 0.62, "unit": "L"}
PER_100 = {"name": "ride_fuel_consumption", "value": 3.05, "unit": "L/100km"}
MISSING = {"name": "ride_fuel_used", "status": "missing_inputs"}


@pytest.mark.parametrize(
    ("question", "tool", "focus"),
    [
        ("What is my fuel consumption?", "get_ride_summary", "fuel_use"),
        ("How much petrol did I burn?", "get_ride_summary", "fuel_use"),
        ("Yakıt tüketimim ne kadar?", "get_ride_summary", "fuel_use"),
        ("Kaç litre benzin gitti?", "get_ride_summary", "fuel_use"),
        ("Yakıt tüketimi arttı", "check_symptom", "symptom"),
        ("What is the fuel trim?", "get_data_card", "fuel"),
        ("My fuel consumption went up suddenly", "check_symptom", "symptom"),
    ],
)
def test_route(question: str, tool: str, focus: str) -> None:
    plan = route(question, TOOLS)
    assert plan is not None and (plan.tool, plan.focus) == (tool, focus)


@pytest.mark.parametrize(
    ("signals", "text"),
    [
        ([USED, PER_100], "You used 0.62 L of fuel, 3.05 L/100 km on average."),
        ([USED], "Fuel: 0.62 L."),
        (
            [MISSING],
            "The fuel consumption of this ride is not stored: the bike did not report its "
            "fuel rate.",
        ),
    ],
)
def test_answer(signals: list[dict[str, Any]], text: str) -> None:
    assert answers.render(PLAN, {"signals": signals}, "en") == text


@pytest.mark.parametrize(
    "question", ["How much fuel is in the tank?", "Depoda ne kadar benzin var?"]
)
def test_the_tank_level_is_not_the_consumption(question: str) -> None:
    assert route(question, TOOLS) is None
