"""Deterministic tool routing (T42): the question's words and ids pick the tool and its
arguments before any LLM is asked.

A 1.5B local model chooses tools unreliably and every choice costs seconds, so the common
rider questions are routed by locale keyword tables (`locales/<locale>.json`, section
`routes`, D-125; matching: `keywords.has_word`); the LLM only sees what no rule matched. This
module holds the language-independent rules. A rule that needs a tool the server does not offer
is skipped.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import cache
from typing import Any

from vehicle_server import i18n
from vehicle_server.chat import complaints, explain
from vehicle_server.chat.keywords import LOCALES, _series, has_word, normalize
from vehicle_server.chat.planner import Plan
from vehicle_server.defs import faults as fault_defs

SESSION_ID_FIND = re.compile(r"\b\d{8}-\d{6}-[0-9a-f]{4}\b")
DATE_FIND = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
FAULT_ID_FIND = re.compile(r"\b[A-Za-z]{2,5}-\d{3}\b")
# The shape also fits a motorcycle's name (CL-250): only a catalog prefix makes it a fault id.
FAULT_PREFIXES = frozenset(fault_id.split("-")[0] for fault_id in fault_defs.FAULTS)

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
# questions of one stored ride value that a wider topic would answer with something else
STORED_TOPICS = (
    "warmup",
    "fuel_use",
    "shifts",
    "start_temp",
    "end_temp",
    "intensity",
    "speedometer",
)
# topic -> `get_data_card` topic for topics without a single signal
CARD_TOPICS = {"fuel": "fuel", "gears": "gears"}
OVERVIEW_RULES: dict[str, tuple[str, dict[str, Any]]] = {
    "summary": ("get_ride_summary", {}),
    "sessions": ("list_sessions", {"limit": 5}),
    "faults": ("list_fault_catalog", {}),
}
STAT_PARTS = ("max", "min", "mean")
SIGNALS = {topic: _series(did) for topic, did in SIGNAL_TOPICS.items()}


@cache
def load_routes() -> dict[str, tuple[str, ...]]:
    """`{rule: folded words}` merged over every locale's `routes` section."""
    merged: dict[str, list[str]] = {}
    for locale in LOCALES:
        for rule, words in i18n.load_chat(locale)["routes"].items():
            merged.setdefault(rule, []).extend(normalize(w).strip() for w in words)
    return {rule: tuple(words) for rule, words in merged.items()}


def _parts(text: str, routes: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(p for p in STAT_PARTS if has_word(text, routes[f"stat_{p}"]))


def explain_topic(text: str, routes: dict[str, tuple[str, ...]]) -> str | None:
    """The topic of the reading a why-question is about (folded text), None when it names none."""
    for rule in (*SIGNAL_TOPICS, "warmup", "idle", "stops", "fuel", "gears", "distance", "time"):
        if has_word(text, routes[rule]):
            return explain.topic_for(rule)
    return None


def explain_plan(
    text: str,
    routes: dict[str, tuple[str, ...]],
    base: dict[str, Any],
    make: Callable[..., Plan | None],
) -> Plan | None:
    """`explain_context` for a why / is-it-normal question about a named reading (D-131)."""
    topic = explain_topic(text, routes) if has_word(text, routes["explain"]) else None
    if topic is None:
        return None
    return make("explain_context", {"topic_or_signal": topic, **base}, topic)


def find_fault_id(message: str) -> str | None:
    """The first catalog-style fault id in `message`, upper case (it may still be unknown)."""
    found = (m.group(0).upper() for m in FAULT_ID_FIND.finditer(message))
    return next((f for f in found if f.split("-")[0] in FAULT_PREFIXES), None)


def fault_or_relation(
    message: str, topic: str | None, relation: bool, make: Callable[..., Plan | None]
) -> Plan | None:
    """The plan of a message that names a catalog fault id: `get_related` for a clear relation
    question (T61), else `get_fault`. With no fault id, a relation question about a signal topic
    is `get_related` on the defs signal behind the topic words, never a hand-typed name
    (invariant 2). Anything vaguer is left to the LLM planner."""
    fault_id = find_fault_id(message)
    if relation and (fault_id or topic):
        node = ("fault", fault_id) if fault_id else ("signal", SIGNALS[str(topic)])
        related = make("get_related", {"kind": node[0], "node_id": node[1], "depth": 1}, "related")
        if related is not None:
            return related
    if fault_id:
        return make("get_fault", {"fault_id": fault_id}, "fault")
    return None


def route(
    message: str, tool_names: set[str], session_id: str | None = None, locale: i18n.Locale = "en"
) -> Plan | None:
    """The plan a rule yields, None when no rule matches or its tool is not offered."""
    routes = load_routes()
    text = normalize(message)
    ids = list(dict.fromkeys(SESSION_ID_FIND.findall(message)))
    pinned = session_id or (ids[0] if len(ids) == 1 else None)
    base = {"session_id": pinned} if pinned else {}

    def has(rule: str) -> bool:
        return has_word(text, routes[rule])

    def plan(
        tool: str, arguments: dict[str, Any], focus: str, parts: tuple[str, ...] = ()
    ) -> Plan | None:
        return Plan(tool, arguments, focus, parts) if tool in tool_names else None

    topic = next((t for t in SIGNAL_TOPICS if has(t)), None)
    named = fault_or_relation(message, topic, has("relation"), plan) or (
        # a catalog complaint before its topic word: "overheating" is not a coolant question
        plan("check_symptom", {"complaint": message[:500], "locale": locale, **base}, "symptom")
        if complaints.is_complaint(message)
        else None
    )
    if named is not None:
        return named
    if len(ids) >= 2 and topic:
        args = {"session_a": ids[0], "session_b": ids[1], "signal": SIGNALS[topic]}
        return plan("compare_sessions", args, "compare")
    dates = DATE_FIND.findall(message)
    if len(dates) >= 2:
        args = {"start_date": min(dates[:2]), "end_date": max(dates[:2])}
        return plan("query_ride_history", args, "history")
    if has("marks"):
        return plan("get_ride_marks", dict(base), "marks")
    # "Can I keep riding?" is a symptom question, never a statistic of the topic it names.
    if has("ride_on") or has("symptom"):
        return plan(
            "check_symptom", {"complaint": message[:500], "locale": locale, **base}, "symptom"
        )
    explained = explain_plan(text, routes, base, plan)
    if explained is not None:
        return explained
    # Before the topics: "fuel_use" is the litres of the ride, the `fuel` card the fuel trim.
    asked = {rule: has(rule) for rule in STORED_TOPICS}
    asked["fuel_use"] = asked["fuel_use"] and not has("tank")
    stored = next((rule for rule, named in asked.items() if named), None)
    if stored:
        return plan("get_ride_summary", dict(base), stored)
    if topic:
        return plan(
            "compute_signal_stats", {"signal": SIGNALS[topic], **base}, topic, _parts(text, routes)
        )
    ride = next((t for t in RIDE_TOPICS if has(t)), None)
    if ride:
        return plan("get_ride_summary", dict(base), ride)
    # The level of the tank is neither the litres of a ride nor the fuel trim.
    card = next((t for t in CARD_TOPICS if has(t) and not has("tank")), None)
    if card:
        return plan("get_data_card", {"topic": CARD_TOPICS[card], **base}, card)
    overview = next((r for r in OVERVIEW_RULES if has(r)), None)
    if overview is None:
        if has("knowledge"):  # a how/what-is question no live-data rule claimed: cited library
            return plan(
                "search_knowledge", {"query": message, "locale": locale, "k": 3}, "knowledge"
            )
        return None
    tool, arguments = OVERVIEW_RULES[overview]
    return plan(tool, {**arguments, **(base if tool == "get_ride_summary" else {})}, overview)


# Intents the embedding stage (T53, `embedroute.py`) can route: the topics of the rules above
# that need no argument beyond the pinned ride. "defer" (see the locale `embed_examples`) is
# the explicit "leave it to the LLM" class and is not here.
EMBED_INTENTS = (
    *SIGNAL_TOPICS,
    *RIDE_TOPICS,
    *CARD_TOPICS,
    *OVERVIEW_RULES,
    "marks",
    "symptom",
    "knowledge",
)


def plan_for_intent(
    intent: str,
    message: str,
    tool_names: set[str],
    session_id: str | None = None,
    locale: i18n.Locale = "en",
) -> Plan | None:
    """The plan of a topic the embedding stage picked, built like the keyword rules build it
    (same tools, arguments and focus). None for an unknown intent, a message that names two
    rides (a comparison is not a topic) or a tool the server does not offer."""
    ids = list(dict.fromkeys(SESSION_ID_FIND.findall(message)))
    if len(ids) >= 2:
        return None
    pinned = session_id or (ids[0] if ids else None)
    base = {"session_id": pinned} if pinned else {}

    def plan(
        tool: str, arguments: dict[str, Any], focus: str, parts: tuple[str, ...] = ()
    ) -> Plan | None:
        return Plan(tool, arguments, focus, parts) if tool in tool_names else None

    if intent in SIGNAL_TOPICS:
        parts = _parts(normalize(message), load_routes())
        return plan("compute_signal_stats", {"signal": SIGNALS[intent], **base}, intent, parts)
    if intent in RIDE_TOPICS:
        return plan("get_ride_summary", dict(base), intent)
    if intent in CARD_TOPICS:
        return plan("get_data_card", {"topic": CARD_TOPICS[intent], **base}, intent)
    if intent in OVERVIEW_RULES:
        tool, arguments = OVERVIEW_RULES[intent]
        return plan(tool, {**arguments, **(base if tool == "get_ride_summary" else {})}, intent)
    if intent == "marks":
        return plan("get_ride_marks", dict(base), "marks")
    if intent == "symptom":
        return plan(
            "check_symptom", {"complaint": message[:500], "locale": locale, **base}, "symptom"
        )
    if intent == "knowledge":
        return plan("search_knowledge", {"query": message, "locale": locale, "k": 3}, "knowledge")
    return None
