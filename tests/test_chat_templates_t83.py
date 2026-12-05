"""T83: ride comparisons and LLM-chosen fact plans are template-first, en and tr."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vehicle_server.chat import answers, router
from vehicle_server.chat.planner import Plan

from .chat_eval_offline import TOKEN, make_client

SA, SB = "20261118-090000-8394", "20261122-090000-5fa8"
TOOLS = {"compare_sessions", "compute_signal_stats", "get_data_card"}
DRAFT = "The LLM draft that must not be used."


def _side(sid: str, side: str, mean: float, top: float | None) -> dict[str, Any]:
    values = [{"name": f"coolant_temp_mean_{side}", "unit": "degC", "value": mean}]
    if top is not None:
        values.append({"name": f"coolant_temp_max_{side}", "unit": "degC", "value": top})
    return {"session_id": sid, "values": values}


def _compare(top: bool = True) -> dict[str, Any]:
    return {
        "signal": "did.COOLANT_TEMP",
        "session_a": _side(SA, "a", 79.86, 90.0 if top else None),
        "session_b": _side(SB, "b", 84.11, 92.0 if top else None),
    }


@pytest.mark.parametrize(
    ("locale", "expected"),
    [
        (
            "en",
            "Coolant temperature: 2026-11-18 average 79.9 °C, highest 90 °C; "
            "2026-11-22 average 84.1 °C, highest 92 °C.",
        ),
        (
            "tr",
            "Soğutma suyu sıcaklığı: 2026-11-18 ortalama 79,9 °C, en yüksek 90 °C; "
            "2026-11-22 ortalama 84,1 °C, en yüksek 92 °C.",
        ),
    ],
)
def test_compare_template_exact(locale: str, expected: str) -> None:
    plan = Plan("compare_sessions", {}, "compare")
    assert answers.render(plan, _compare(), locale) == expected  # type: ignore[arg-type]
    assert not answers.uses_llm(plan, _compare())


@pytest.mark.parametrize(
    ("locale", "expected"),
    [
        ("en", "Coolant temperature: 2026-11-18 average 79.9 °C; 2026-11-22 average 84.1 °C."),
        ("tr", "Soğutma suyu sıcaklığı: 2026-11-18 ortalama 79,9 °C; 2026-11-22 ortalama 84,1 °C."),
    ],
)
def test_compare_mean_only_template_exact(locale: str, expected: str) -> None:
    plan = Plan("compare_sessions", {}, "compare")
    assert answers.render(plan, _compare(top=False), locale) == expected  # type: ignore[arg-type]
    assert not answers.uses_llm(plan, _compare(top=False))


def test_compare_without_values_still_goes_to_the_llm() -> None:
    plan = Plan("compare_sessions", {}, "compare")
    empty: dict[str, Any] = {"signal": "did.COOLANT_TEMP", "session_a": {}, "session_b": {}}
    assert answers.render(plan, empty, "en") is None
    assert answers.uses_llm(plan, empty)


STATS = {
    "signal": "did.BATTERY_VOLTAGE",
    "unit": "V",
    "values": [
        {"name": "battery_voltage_min", "unit": "V", "value": 12.1},
        {"name": "battery_voltage_mean", "unit": "V", "value": 13.456},
        {"name": "battery_voltage_max", "unit": "V", "value": 14.2},
    ],
}


@pytest.mark.parametrize(
    ("locale", "expected"),
    [
        ("en", "Battery voltage: lowest 12.1 V, average 13.46 V, highest 14.2 V."),
        ("tr", "Akü voltajı: en düşük 12,1 V, ortalama 13,46 V, en yüksek 14,2 V."),
    ],
)
def test_llm_chosen_stats_plan_is_template_first(locale: str, expected: str) -> None:
    plan = Plan("compute_signal_stats", {"signal": "did.BATTERY_VOLTAGE"})  # focus None
    assert answers.uses_llm(plan, STATS) is False
    text = answers.render(plan, STATS, locale)  # type: ignore[arg-type]
    assert text is not None and text == expected


@pytest.mark.parametrize(
    ("tool", "result", "template_first"),
    [
        ("list_sessions", {"total": 3}, True),
        ("list_fault_catalog", {"available": True, "count": 5}, True),
        (
            "query_ride_history",
            {"count": 2, "start_utc": "2026-11-01", "end_utc": "2026-11-30"},
            True,
        ),
        ("get_fault", {"entry": {"id": "IGN-001", "root_cause": "Ignition coil."}}, True),
        ("get_fault", {}, False),  # nothing for the template: the LLM may phrase
        ("get_ride_summary", {"signals": []}, False),  # no focus: not a template tool
        ("check_symptom", {"matched": [{"id": "x"}]}, False),  # open question stays LLM
        ("search_knowledge", {"hits": [{"snippet": "s"}]}, False),
    ],
)
def test_llm_chosen_plans_by_tool(tool: str, result: dict[str, Any], template_first: bool) -> None:
    assert (not answers.uses_llm(Plan(tool, {}), result)) is template_first


def test_router_picks_compare_with_its_focus() -> None:
    plan = router.route(f"Compare the coolant of {SA} and {SB}", TOOLS, None, "en")
    assert plan is not None and (plan.tool, plan.focus) == ("compare_sessions", "compare")
    assert plan.arguments["session_a"] == SA


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_chat_compare_answers_from_the_template_not_the_llm(tmp_path: Path, locale: str) -> None:
    message = {
        "en": f"Compare the coolant temperature of {SA} and {SB}",
        "tr": f"{SA} ve {SB} sürüşlerinin soğutma suyu sıcaklığını karşılaştır",
    }[locale]
    with make_client(tmp_path, DRAFT) as client:
        resp = client.post(
            "/chat",
            json={"message": message, "locale": locale},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
    body = resp.json()
    assert resp.status_code == 200
    assert body["tool"]["name"] == "compare_sessions"
    assert body["source"] == "template" and DRAFT not in body["answer"]
    assert "°C" in body["answer"] and SA[:4] in body["answer"]
