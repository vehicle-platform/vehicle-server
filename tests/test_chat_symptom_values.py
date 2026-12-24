"""A symptom answer without a catalog cause names which statistic each value is."""

from __future__ import annotations

import pytest

from vehicle_server import i18n
from vehicle_server.chat import answers
from vehicle_server.chat.planner import Plan


def _value(name: str, value: float, unit: str) -> dict[str, object]:
    return {"name": name, "value": value, "unit": unit}


RESULT = {
    "matched": [
        {
            "kind": "data_only",
            "signals": [
                {
                    "signal": "did.ENGINE_SPEED",
                    "values": [
                        _value("engine_speed_min", 0.0, "rpm"),
                        _value("engine_speed_mean", 6055.37, "rpm"),
                        _value("engine_speed_max", 7222.25, "rpm"),
                        _value("engine_speed_last", 0.0, "rpm"),
                    ],
                },
                {"signal": "x", "values": [_value("coolant_temp", 90.0, "degC")]},
            ],
        }
    ]
}


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_values_are_grouped_and_labelled(locale: i18n.Locale) -> None:
    text = answers.render(Plan("check_symptom", {}), RESULT, locale)
    assert text is not None
    words = ("lowest", "highest") if locale == "en" else ("en düşük", "en yüksek")
    assert all(text.count(word) == 1 for word in words)
    assert text.count("rpm") == 3  # lowest, average, highest; not a fourth bare number
    assert text.count("; ") == 1 and "90 °C" in text  # one group per signal
