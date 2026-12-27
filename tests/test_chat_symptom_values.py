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
                {
                    "signal": "derived.coolant_rate",
                    "values": [
                        {**_value("coolant_rate_min", -13.28, "degC/min"), "label": "rate minimum"},
                        {**_value("coolant_rate_max", 19.62, "degC/min"), "label": "rate maximum"},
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
    assert all(text.count(word) == 2 for word in words)  # engine speed, coolant rate
    assert text.count("rpm") == 3  # lowest, average, highest; not a fourth bare number
    assert text.count("; ") == 2 and "90 °C" in text  # one group per signal
    assert "minimum" not in text and "degC" not in text
    assert text.count(" °C/min") == 2


def test_gears_have_no_unit_and_no_average() -> None:
    values = [_value("gear_min", 1.0, "enum"), _value("gear_mean", 4.86, "enum")]
    ratio = [_value("gearbox_ratio_measured_max", 6.32, "ratio")]
    signals = [
        {"signal": "derived.gear", "values": [*values, _value("gear_max", 6.0, "enum")]},
        {"signal": "derived.gearbox_ratio_measured", "label": "gearbox ratio", "values": ratio},
    ]
    text = answers.render(Plan("get_data_card", {}, "gears"), {"signals": signals}, "en")
    assert text == "Gears: lowest 1, highest 6. Gearbox ratio: highest 6.32."


def test_the_stop_advice_is_its_own_sentence() -> None:
    entry = {"id": "IGN-001", "root_cause": "The sensor gives no signal", "advise_stop": True}
    text = answers.render(Plan("get_fault", {}), {"entry": entry}, "en")
    assert text == (
        "IGN-001: The sensor gives no signal. Stop somewhere safe and have the bike inspected."
    )
