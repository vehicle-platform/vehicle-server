"""G8-4 label echo audit: ensure no internal identifiers leak in rider-facing answers (en, tr).

Tests concrete inputs across every audited template and label path in `chat/answers.py` and
`chat/templates.py`: `did.X`, `sensor.x`, `derived.x`, upper-case catalog names, `snake_case`
identifiers, and bare fault ids without labels.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from vehicle_server.chat import answers, templates
from vehicle_server.chat.planner import Plan

INTERNAL_RE = re.compile(
    r"\b(?:did|derived|sensor|window|const)\.[A-Za-z0-9_]+\b"
    r"|\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"
    r"|\bCOOLANT_TEMP\b|\bOIL_TEMP\b"
)
BARE_FAULT_RE = re.compile(r"^[A-Z]{2,5}-\d{2,4}(?::\s*None)?$")


def _assert_clean(text: str | None, locale: str, case: str) -> str:
    assert text is not None and text.strip(), f"{case} ({locale}) returned empty"
    found = INTERNAL_RE.findall(text)
    assert not found, f"{case} ({locale}) leaked internal identifier(s) {found} in {text!r}"
    assert not BARE_FAULT_RE.match(text.strip()), (
        f"{case} ({locale}) emitted bare fault id: {text!r}"
    )
    assert ": None" not in text, f"{case} ({locale}) emitted raw None in {text!r}"
    return text


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_stats_card_compare_never_echo_raw_signal_or_snake_case(locale: str) -> None:
    generic = "Signal" if locale == "en" else "Sinyal"

    # 1. compute_signal_stats with raw did.X / UPPER_CASE label and unknown focus
    stats_res = {
        "signal": "did.OIL_PRESSURE",
        "label": "OIL_PRESSURE",
        "unit": "kPa",
        "values": [
            {"name": "oil_pressure_min", "unit": "kPa", "value": 120.0},
            {"name": "oil_pressure_max", "unit": "kPa", "value": 380.0},
        ],
    }
    out_stats = _assert_clean(
        answers.render(Plan("compute_signal_stats", {}, None), stats_res, locale),
        locale,
        "stats_raw_label",
    )
    assert generic in out_stats

    # 2. get_data_card with second signal lacking `label` (previously fell back to snake_case)
    card_res = {
        "signals": [
            {
                "signal": "did.COOLANT_TEMP",
                "label": "coolant temp",
                "values": [{"name": "coolant_temp_max", "unit": "degC", "value": 92.0}],
            },
            {
                "signal": "sensor.oil_pressure",
                # intentionally no `label` key -> must use generic fallback, not `oil_pressure`
                "values": [{"name": "oil_pressure_max", "unit": "kPa", "value": 410.0}],
            },
        ]
    }
    out_card = _assert_clean(
        answers.render(Plan("get_data_card", {}, "coolant"), card_res, locale),
        locale,
        "card_missing_label",
    )
    assert generic in out_card

    # 3. compare_sessions on unmapped signal (previously fell back to raw snake_case `sig`)
    cmp_res = {
        "signal": "derived.road_grade",
        "session_a": {
            "session_id": "20261118-090000-aaaa",
            "values": [
                {"name": "road_grade_mean_a", "unit": "%", "value": 2.0},
                {"name": "road_grade_max_a", "unit": "%", "value": 6.5},
            ],
        },
        "session_b": {
            "session_id": "20261122-090000-bbbb",
            "values": [
                {"name": "road_grade_mean_b", "unit": "%", "value": 3.1},
                {"name": "road_grade_max_b", "unit": "%", "value": 8.0},
            ],
        },
    }
    out_cmp = _assert_clean(
        answers.render(Plan("compare_sessions", {}, "compare"), cmp_res, locale),
        locale,
        "compare_derived",
    )
    # Reuses existing `rider.inputs` localized map for `derived.road_grade`.
    expected_lbl = "Road grade" if locale == "en" else "Yol eğimi"
    assert expected_lbl in out_cmp

    # 4. compare_sessions on totally unknown signal falls back to generic word, never snake_case
    cmp_unknown = {
        "signal": "sensor.mystery_channel",
        "session_a": {
            "session_id": "20261118-090000-aaaa",
            "values": [
                {"name": "mystery_channel_mean_a", "unit": "V", "value": 1.0},
                {"name": "mystery_channel_max_a", "unit": "V", "value": 2.0},
            ],
        },
        "session_b": {
            "session_id": "20261122-090000-bbbb",
            "values": [
                {"name": "mystery_channel_mean_b", "unit": "V", "value": 1.5},
                {"name": "mystery_channel_max_b", "unit": "V", "value": 2.5},
            ],
        },
    }
    out_cmp_unk = _assert_clean(
        answers.render(Plan("compare_sessions", {}, "compare"), cmp_unknown, locale),
        locale,
        "compare_unknown",
    )
    assert generic in out_cmp_unk


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_symptom_data_only_and_fault_templates_never_echo_identifiers(locale: str) -> None:
    generic_fault = "Catalog entry" if locale == "en" else "Katalog kaydı"

    # 1. check_symptom data_only entry with did./sensor. names and humanised labels
    data_only_res = {
        "matched": [
            {
                "kind": "data_only",
                "signals": [
                    {
                        "signal": "did.BATTERY_VOLTAGE",
                        "values": [
                            {
                                "name": "did.BATTERY_VOLTAGE",
                                "unit": "V",
                                "value": 12.1,
                                "label": "battery voltage",
                            },
                            {
                                "name": "sensor.mystery_probe",
                                "unit": "V",
                                "value": 5.0,
                                "label": "sensor.mystery_probe",  # raw -> generic fallback
                            },
                        ],
                    }
                ],
            }
        ]
    }
    out_data = _assert_clean(
        answers.render(Plan("check_symptom", {}, "symptom"), data_only_res, locale),
        locale,
        "symptom_data_only",
    )
    expected_batt = "Battery voltage" if locale == "en" else "Akü voltajı"
    assert expected_batt in out_data

    # 2. Fault entry without root_cause must not render bare fault id or `: None`
    bare_fault = {"entry": {"id": "ENG-001", "root_cause": None, "advise_stop": False}}
    out_fault = _assert_clean(
        answers.render(Plan("get_fault", {}), bare_fault, locale),
        locale,
        "get_fault_missing_cause",
    )
    assert generic_fault in out_fault

    list_faults = {
        "available": True,
        "count": 1,
        "entries": [{"id": "ENG-001", "root_cause": None, "advise_stop": False}],
    }
    out_list = _assert_clean(
        templates.render("list_fault_catalog", list_faults, locale),
        locale,
        "templates_fault_missing_cause",
    )
    assert generic_fault in out_list


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_explain_context_and_search_knowledge_templates_never_leak_snake_case(locale: str) -> None:
    # 1. explain_context rendered via both answers.render and templates.render
    explain_res: dict[str, Any] = {
        "kind": "explain_context",
        "available": True,
        "topic": "coolant",
        "signal": "did.COOLANT_TEMP",
        "label": "coolant temp",
        "session_id": "20261118-090000-aaaa",
        "reading": {
            "unit": "degC",
            "values": [
                {"name": "coolant_temp_min", "unit": "degC", "value": 75.0, "label": "min"},
                {"name": "coolant_temp_max", "unit": "degC", "value": 106.0, "label": "max"},
            ],
        },
        "directions_shown": {"up": "ride trend"},
        "references_reason": "none yet",
        "catalog": [
            {
                "id": "CLG-001",
                "root_cause": "Thermostat stuck closed near did.COOLANT_TEMP limit",
                "advise_stop": True,
            }
        ],
    }
    for fn_name, rendered in (
        ("answers", answers.render(Plan("explain_context", {}), explain_res, locale)),
        ("templates", templates.render("explain_context", explain_res, locale)),
    ):
        txt = _assert_clean(rendered, locale, f"explain_context_{fn_name}")
        assert "106 °C" in txt
        assert "CLG-001" in txt

    unavail_explain = {"kind": "explain_context", "available": False, "reason": "did.X missing"}
    _assert_clean(
        templates.render("explain_context", unavail_explain, locale),
        locale,
        "explain_unavailable",
    )

    # 2. search_knowledge rendered via both answers.render and templates.render
    knowledge_res: dict[str, Any] = {
        "kind": "knowledge_search",
        "available": True,
        "query": "fan",
        "hits": [
            {
                "rank": 1,
                "citation": {"title": "ENG-001", "section": "fault entry"},
                "snippet": "Check did.COOLANT_TEMP and sensor.imu_accel_x when engine_running.",
            },
            {
                "rank": 2,
                "citation": {"title": "ride_llm_notes", "section": "intro"},
                "snippet": {"untrusted_text": "See derived.road_grade in summary."},
            },
        ],
    }
    for fn_name, rendered in (
        ("answers", answers.render(Plan("search_knowledge", {}), knowledge_res, locale)),
        ("templates", templates.render("search_knowledge", knowledge_res, locale)),
    ):
        _assert_clean(rendered, locale, f"search_knowledge_{fn_name}")

    # 3. Generic fallback never prints raw snake_case keys or did.X values
    generic_out = _assert_clean(
        templates.render(
            "unknown_future_tool",
            {"ride_stop_count": 3, "raw_signal": "did.COOLANT_TEMP"},
            locale,
        ),
        locale,
        "generic_fallback",
    )
    assert "3" in generic_out
