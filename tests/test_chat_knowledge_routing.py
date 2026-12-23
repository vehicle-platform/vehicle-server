"""General "how / why / what happens if" questions go to the cited library (T84), and questions
about the rider's own bike keep the live tools. Floors, not targets: see the set's README."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vehicle_server.chat.router import route

from .chat_eval_offline import TOOLS

SET = Path(__file__).parent / "eval_knowledge_routing"
ITEMS = json.loads((SET / "spec.json").read_text(encoding="utf-8"))["items"]
NAMES = {tool.name for tool in TOOLS} | {"search_knowledge"}
# Questions that reached the library already before the rule (known miss, kept visible).
KNOWN_LIVE_MISSES = {("tr", "l-stall")}


def _questions(locale: str) -> dict[str, str]:
    data = json.loads((SET / "locales" / f"{locale}.json").read_text(encoding="utf-8"))
    questions: dict[str, str] = data["questions"]
    return questions


def _to_library(text: str, locale: Any, names: set[str] = NAMES) -> bool:
    plan = route(text, names, None, locale)
    return plan is not None and plan.tool == "search_knowledge"


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_set_is_complete(locale: str) -> None:
    assert set(_questions(locale)) == {item["id"] for item in ITEMS}


@pytest.mark.parametrize(("locale", "floor"), [("en", 21), ("tr", 16)])
def test_general_questions_reach_the_library(locale: str, floor: int) -> None:
    questions = _questions(locale)
    general = [i["id"] for i in ITEMS if i["route"] == "knowledge"]
    assert sum(_to_library(questions[i], locale) for i in general) >= floor


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_questions_about_the_own_bike_stay_live(locale: str) -> None:
    questions = _questions(locale)
    live = [i["id"] for i in ITEMS if i["route"] == "live"]
    missed = {(locale, i) for i in live if _to_library(questions[i], locale)}
    assert missed <= KNOWN_LIVE_MISSES


def test_ride_on_question_wins_over_the_general_form() -> None:
    plan = route("What happens if a chain snaps, is it safe to ride?", NAMES)
    assert plan is not None and plan.tool == "check_symptom"


def test_without_the_library_the_old_rules_apply() -> None:
    plan = route("What happens if a chain is too tight?", NAMES - {"search_knowledge"})
    assert plan is not None and plan.tool == "check_symptom"
