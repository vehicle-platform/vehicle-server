"""The data card under an answer is in the language of the answer."""

from __future__ import annotations

import copy

import pytest

from vehicle_server import faults as _faults  # noqa: F401  (imports `vehicle_defs.faults`)
from vehicle_server import i18n
from vehicle_server.chat import answers, cardlabels
from vehicle_server.defs import vehicle_defs


def _row(name: str, label: str) -> dict[str, object]:
    return {"name": name, "label": label, "value": 84.1, "unit": "degC"}


@pytest.mark.parametrize(
    ("name", "locale", "label"),
    [
        ("coolant_temp_mean", "tr", "Soğutma suyu sıcaklığı, ortalama"),
        ("coolant_temp_p05", "tr", "Soğutma suyu sıcaklığı, 5. yüzdelik"),
        ("engine_speed_max", "en", "Engine speed, highest"),
        ("battery_voltage_min_a", "tr", "Akü voltajı, en düşük (a)"),
        ("ride_distance", "tr", "Mesafe"),
        ("unknown_thing_max", "tr", "from the tool"),  # not known: as the tool wrote it
        ("samples", "tr", "from the tool"),
    ],
)
def test_label(name: str, locale: i18n.Locale, label: str) -> None:
    result = {"values": [_row(name, "from the tool")]}
    before = copy.deepcopy(result)
    out = cardlabels.localized(result, locale)
    assert out["values"] == [{**result["values"][0], "label": label}]
    assert result == before  # a cached result stays as computed


def test_a_comparison_names_the_day_of_each_ride() -> None:
    result = {
        "signal": "did.COOLANT_TEMP",
        "session_a": {
            "session_id": "20261222-090000-5fa8",
            "values": [_row("coolant_temp_mean_a", "coolant temp average (a)")],
        },
        "session_b": {"session_id": None, "values": [_row("coolant_temp_mean_b", "x")]},
    }
    out = cardlabels.localized(result, "tr")
    assert out["session_a"]["values"][0]["label"] == "Soğutma suyu sıcaklığı, ortalama (22 Ara)"
    assert out["session_b"]["values"][0]["label"] == "Soğutma suyu sıcaklığı, ortalama (b)"


def test_other_shapes_pass_through() -> None:
    for result in (None, "text", [1], {"values": "x"}, {"values": [1, {"name": 3}]}):
        assert cardlabels.localized(result, "tr") == result


def test_every_signal_of_the_fault_catalog_has_a_name() -> None:
    signals = {s["signal"] for f in vehicle_defs.faults.FAULTS.values() for s in f["symptoms"]}
    missing = {
        (locale, name)
        for locale in ("en", "tr")
        for name in signals
        if answers.existing_label(name, locale) is None
    }
    assert missing == set()
