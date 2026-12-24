"""Questions a stored ride value answers are not answered with a wider topic."""

from __future__ import annotations

import pytest

from vehicle_server import i18n
from vehicle_server.chat import answers
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import route

TOOLS = {"get_ride_summary", "get_data_card", "compute_signal_stats", "check_symptom"}


@pytest.mark.parametrize(
    ("question", "focus"),
    [
        ("How many times did I shift gears?", "shifts"),
        ("Kaç kere vites değiştirdim?", "shifts"),
        ("What was the coolant temperature at the start?", "start_temp"),
        ("Motor soğukken mi başladım?", "start_temp"),
        ("What was the temperature at the end of the ride?", "end_temp"),
        ("Did I ride aggressively?", "intensity"),
        ("Çok mu sert sürdüm?", "intensity"),
        ("Is my speedometer accurate?", "speedometer"),
        ("Hız göstergem doğru mu?", "speedometer"),
        ("Which gear was I in?", "gears"),
        ("How hot was the coolant?", "coolant"),
    ],
)
def test_route(question: str, focus: str) -> None:
    plan = route(question, TOOLS)
    assert plan is not None and plan.focus == focus


@pytest.mark.parametrize(
    ("focus", "name", "value", "unit", "locale", "text"),
    [
        ("shifts", "ride_shift_count", 18.0, "", "en", "Gear shifts: 18."),
        (
            "start_temp",
            "ride_start_coolant_temp",
            18.0,
            "degC",
            "en",
            "Start coolant temp: 18.0 °C.",
        ),
        (
            "intensity",
            "ride_aggressiveness_score",
            62.42,
            "",
            "en",
            "Riding intensity score: 62 out of 100.",
        ),
        (
            "intensity",
            "ride_aggressiveness_score",
            62.42,
            "",
            "tr",
            "Sürüş sertliği puanı: 100 üzerinden 62.",
        ),
    ],
)
def test_answer(  # noqa: PLR0913 - one column per field
    focus: str, name: str, value: float, unit: str, locale: i18n.Locale, text: str
) -> None:
    result = {"signals": [{"name": name, "value": value, "unit": unit}]}
    assert answers.render(Plan("get_ride_summary", {}, focus), result, locale) == text


def test_a_missing_value_is_said() -> None:
    result = {"signals": [{"name": "ride_shift_count", "status": "missing_inputs"}]}
    text = answers.render(Plan("get_ride_summary", {}, "shifts"), result, "en")
    assert text == "Gear shifts: this ride has no stored value."


def test_the_speedometer_error() -> None:
    plan = Plan("get_ride_summary", {}, "speedometer")
    found = {"signals": [{"name": "speedometer_error", "value": 4.2, "unit": "%"}]}
    text = answers.render(plan, found, "en")
    assert text == "Speedometer error against GPS: 4.2 %."
    missing = {"signals": [{"name": "speedometer_error", "status": "missing_inputs"}]}
    text = answers.render(plan, missing, "en")
    assert text is not None and text.endswith("It needs GPS data.")
