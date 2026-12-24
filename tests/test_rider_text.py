"""Rider-readable labels and unit formatting (D-121 templates, D-123 notifications)."""

from __future__ import annotations

import pytest

from vehicle_server import notifications, rider_text
from vehicle_server.chat import answers, templates
from vehicle_server.chat.numbers import numbers_grounded
from vehicle_server.chat.planner import Plan


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (1115.83, "18 dk 36 sn"),
        (45, "45 sn"),
        (60, "1 dk"),
        (3903, "1 sa 5 dk 3 sn"),
        (0, "0 sn"),
        (-5, "0 sn"),
        (7200, "2 sa"),
        (3603, "1 sa 3 sn"),
    ],
)
def test_duration(seconds, text):
    assert rider_text.format_duration(seconds, "tr") == text


def test_duration_english_units():
    assert rider_text.format_duration(1115.83) == "18 min 36 s"
    assert rider_text.format_duration(1115.83, "en") == "18 min 36 s"


def test_km_and_counts():
    assert rider_text.format_km(11.0333, "tr") == "11,0 km"
    assert rider_text.format_km(11.0333) == "11.0 km"
    assert rider_text.format_km(11.0333, "en") == "11.0 km"
    assert rider_text.format_count(2.6) == "3"
    assert rider_text.format_value("ride_stop_count", 3.0, "count") == "3"
    assert rider_text.format_value("ride_start_coolant_temp", 20.0, "degC", "tr") == "20,0 °C"
    assert rider_text.format_value("ride_start_coolant_temp", 20.0, "degC", "en") == "20.0 °C"
    assert rider_text.format_value("unknown_signal", 2.5, "kPa", "tr") == "2,5 kPa"
    assert rider_text.label("ride_time") == "Ride time"
    assert rider_text.label("ride_time", "tr") == "Sürüş süresi"
    assert rider_text.label("nope") is None


def test_ride_sentence_example_from_the_brief():
    values = {
        "ride_distance": 11.0333,
        "ride_time": 1115.83,
        "ride_stop_count": 3.0,
        "ride_idle_time": 137.83,
    }
    assert rider_text.ride_sentence(values, "tr") == (
        "11,0 km sürdün, yaklaşık 18 dk 36 sn. 3 kez durdun, rölantide 2 dk 18 sn geçti."
    )
    assert rider_text.ride_sentence(values) == (
        "You rode 11.0 km in about 18 min 36 s. You stopped 3 times and idled 2 min 18 s."
    )
    assert rider_text.ride_sentence(values, "en") == (
        "You rode 11.0 km in about 18 min 36 s. You stopped 3 times and idled 2 min 18 s."
    )


def test_ride_sentence_with_partial_values():
    assert rider_text.ride_sentence({"ride_distance": 5.0}, "tr") == "5,0 km sürdün."
    assert rider_text.ride_sentence({"ride_distance": 5.0}, "en") == "You rode 5.0 km."
    assert rider_text.ride_sentence({"ride_time": 90}, "tr") == "Yaklaşık 1 dk 30 sn sürdün."
    assert rider_text.ride_sentence({"ride_time": 90}, "en") == "You rode for about 1 min 30 s."
    assert rider_text.ride_sentence({"ride_stop_count": 2}, "tr") == "2 kez durdun."
    assert rider_text.ride_sentence({}) is None
    assert rider_text.ride_sentence({"ride_distance": float("nan")}) is None
    assert rider_text.ride_sentence({"ride_distance": True}) is None  # type: ignore[dict-item]


def test_input_labels():
    assert rider_text.input_label("did.ENGINE_LOAD") == "Engine load"
    assert rider_text.input_label("did.ENGINE_LOAD", "tr") == "Motor yükü"
    assert rider_text.input_label("sensor.some_new_thing") == "Some new thing"


SUMMARY = {
    "signals": [
        {"name": "ride_distance", "kind": "scalar", "unit": "km", "value": 11.0333},
        {"name": "ride_time", "kind": "scalar", "unit": "s", "value": 1115.83},
        {"name": "ride_stop_count", "kind": "scalar", "unit": "count", "value": 3.0},
        {"name": "ride_idle_time", "kind": "scalar", "unit": "s", "value": 137.83},
        {"name": "ride_warmup_time", "kind": "scalar", "unit": "s", "value": 57.0},
        {"name": "ride_mystery", "kind": "scalar", "unit": "kPa", "value": 2.5},
        {"name": "ride_binned", "kind": "binned", "cells": []},
        {"name": "ride_bad", "kind": "scalar", "unit": "s", "value": None},
    ]
}


def test_chat_template_is_readable_and_has_no_raw_names_for_known_values():
    text = templates.render("get_ride_summary", SUMMARY, "tr")
    lines = text.splitlines()
    assert lines[0].startswith("11,0 km sürdün, yaklaşık 18 dk 36 sn.")
    assert "Isınma süresi: 57 sn" in lines
    assert "ride_mystery" not in text  # unlabelled names stay in the tool card only
    assert "ride_distance" not in text and "1115" not in text and " s\n" not in text


def test_ride_template_caps_extra_lines_and_skips_duplicate_units():
    signals = [
        {"name": "ride_distance", "kind": "scalar", "unit": "km", "value": 11.03},
        {"name": "ride_coolant_rate_max", "kind": "scalar", "unit": "degC/min", "value": 30},
        *[{"name": f"ride_x{i}", "kind": "scalar", "unit": "s", "value": i} for i in range(5)],
    ]
    text = templates.render("get_ride_summary", {"signals": signals}, "tr")
    assert "degC/min" not in text  # the label already says (°C/dk)
    assert "ride_x" not in text
    assert len(text.splitlines()) <= 1 + templates.RIDE_EXTRA_LINES


def test_converted_numbers_derive_only_from_the_result_values():
    """The guard would accept the template: every number is a rounding of a result number
    (durations and counts are also checked against their own components)."""
    text = templates.render("get_ride_summary", {"signals": SUMMARY["signals"][:1]}, "tr")
    assert numbers_grounded(text, {"signals": SUMMARY["signals"][:1]})
    km_only = rider_text.ride_sentence({"ride_distance": 11.0333})
    assert km_only is not None
    assert numbers_grounded(km_only, {"v": 11.0333})
    assert not numbers_grounded(km_only, {"v": 99.0})


def test_one_stop_is_singular() -> None:
    assert rider_text.ride_sentence({"ride_stop_count": 1.0}) == "You stopped 1 time."
    assert rider_text.ride_sentence({"ride_stop_count": 0.0}) == "You stopped 0 times."
    result = {"signals": [{"name": "ride_stop_count", "value": 1.0, "unit": "count"}]}
    plan = Plan("get_ride_summary", {}, "stops")
    assert answers.render(plan, result, "en") == "You stopped 1 time."


def test_a_rate_unit_is_written_for_the_rider() -> None:
    body = notifications.render_alert_body(
        "anomaly_measured", {"value": 2.6, "unit": "degC/min", "threshold": 2.0}
    )
    assert body == "Measured 2.6 °C/min (threshold 2.0 °C/min)."
