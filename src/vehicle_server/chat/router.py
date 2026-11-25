"""Deterministic tool routing (T42): the question's words and ids pick the tool and its
arguments before any LLM is asked.

A 1.5B local model chooses tools unreliably and every choice costs seconds, so the common
rider questions are routed by locale keyword tables (`locales/<locale>.json`, section
`routes`, D-125); the LLM only sees what no rule matched. This module holds the
language-independent rules. A rule that needs a tool the server does not offer is skipped.
"""

from __future__ import annotations

import json
import re
from functools import cache
from importlib import resources
from typing import Any

from vehicle_server.chat.keywords import LOCALES, _series, normalize
from vehicle_server.chat.planner import Plan

SESSION_ID_FIND = re.compile(r"\b\d{8}-\d{6}-[0-9a-f]{4}\b")
DATE_FIND = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
FAULT_ID_FIND = re.compile(r"\b[A-Za-z]{2,5}-\d{3}\b")
SHORT_WORD = 4  # words up to this length must start at a word boundary

# topic -> catalog DID whose statistics answer it (names checked against the defs at import)
SIGNAL_TOPICS = {
    "coolant": "COOLANT_TEMP",
    "battery": "BATTERY_VOLTAGE",
    "rpm": "ENGINE_SPEED",
    "speed": "VEHICLE_SPEED",
    "throttle": "THROTTLE_POS",
}
# topic -> ride-level scalar answered from `get_ride_summary`
RIDE_TOPICS = ("warmup", "idle", "stops", "distance", "time")
# topic -> `get_data_card` topic for topics without a single signal
CARD_TOPICS = {"fuel": "fuel", "gears": "gears"}
STAT_PARTS = ("max", "min", "mean")
SIGNALS = {topic: _series(did) for topic, did in SIGNAL_TOPICS.items()}


@cache
def load_routes() -> dict[str, tuple[str, ...]]:
    """`{rule: folded words}` merged over every locale's `routes` section."""
    merged: dict[str, list[str]] = {}
    for locale in LOCALES:
        raw = resources.files("vehicle_server.chat").joinpath("locales", f"{locale}.json")
        for rule, words in json.loads(raw.read_text(encoding="utf-8"))["routes"].items():
            merged.setdefault(rule, []).extend(normalize(w).strip() for w in words)
    return {rule: tuple(words) for rule, words in merged.items()}


def _has(text: str, words: tuple[str, ...]) -> bool:
    for word in words:
        if len(word) <= SHORT_WORD:
            if re.search(r"\b" + re.escape(word), text):
                return True
        elif word in text:
            return True
    return False


def _parts(text: str, routes: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(p for p in STAT_PARTS if _has(text, routes[f"stat_{p}"]))


def route(
    message: str, tool_names: set[str], session_id: str | None = None, locale: str = "en"
) -> Plan | None:
    """The plan a rule yields, None when no rule matches or its tool is not offered."""
    routes = load_routes()
    text = normalize(message)
    ids = list(dict.fromkeys(SESSION_ID_FIND.findall(message)))
    pinned = session_id or (ids[0] if len(ids) == 1 else None)
    base = {"session_id": pinned} if pinned else {}

    def has(rule: str) -> bool:
        return _has(text, routes[rule])

    def plan(
        tool: str, arguments: dict[str, Any], focus: str, parts: tuple[str, ...] = ()
    ) -> Plan | None:
        return Plan(tool, arguments, focus, parts) if tool in tool_names else None

    fault = FAULT_ID_FIND.search(message)
    if fault:
        return plan("get_fault", {"fault_id": fault.group(0).upper()}, "fault")
    topic = next((t for t in SIGNAL_TOPICS if has(t)), None)
    if len(ids) >= 2 and topic:
        args = {"session_a": ids[0], "session_b": ids[1], "signal": SIGNALS[topic]}
        return plan("compare_sessions", args, "compare")
    dates = DATE_FIND.findall(message)
    if len(dates) >= 2:
        args = {"start_date": min(dates[:2]), "end_date": max(dates[:2])}
        return plan("query_ride_history", args, "history")
    if has("symptom"):
        return plan(
            "check_symptom", {"complaint": message[:500], "locale": locale, **base}, "symptom"
        )
    if has("warmup"):
        return plan("get_ride_summary", dict(base), "warmup")
    if topic:
        return plan(
            "compute_signal_stats", {"signal": SIGNALS[topic], **base}, topic, _parts(text, routes)
        )
    ride = next((t for t in RIDE_TOPICS if has(t)), None)
    if ride:
        return plan("get_ride_summary", dict(base), ride)
    card = next((t for t in CARD_TOPICS if has(t)), None)
    if card:
        return plan("get_data_card", {"topic": CARD_TOPICS[card], **base}, card)
    if has("summary"):
        return plan("get_ride_summary", dict(base), "summary")
    if has("sessions"):
        return plan("list_sessions", {"limit": 5}, "sessions")
    if has("faults"):
        return plan("list_fault_catalog", {}, "faults")
    return None
