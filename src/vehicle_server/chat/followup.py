"""Deterministic follow-up resolution (D-128 item 2b): references in a question are resolved
against the conversation state before any tool choice or LLM call.

Handled (words from the locale `followups` tables, D-125):
- "and the one before?" / "the next one": the same question on the previous / next ride by
  ride start time; a topic or statistic part the message names itself wins over the carried one;
- "what about coolant?" / "and the lowest?": the same ride, a new topic or statistic part;
- "compare it with yesterday / the last one": `compare_sessions` of the carried ride and the
  other one; "compare the two" takes the neighbour of the carried ride.
Anything not resolvable returns None and the normal path runs.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import cache
from typing import Any

from vehicle_server import i18n
from vehicle_server.chat import explain
from vehicle_server.chat.keywords import LOCALES, has_word, normalize
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import (
    CARD_TOPICS,
    SIGNAL_TOPICS,
    SIGNALS,
    STAT_PARTS,
    explain_topic,
    load_routes,
    route,
)
from vehicle_server.chat.state import ConvState

Ride = tuple[str, str]  # (session_id, ride start created_utc), newest start first
RideLister = Callable[[], Awaitable[list[Ride]]]
MAX_FOLLOWUP_WORDS = 8  # a longer question is a fresh question, not a reference
MAX_NAMED_WORDS = 16  # "... on the previous ride" with its own topic refers to a ride all the same
MAX_EXPLAIN_WORDS = 16  # a why-question may name its reading and still refer to the carried ride


@dataclass(frozen=True)
class Resolution:
    plan: Plan | None  # None with a `notice`: the reference cannot be satisfied
    session_id: str  # the ride the answer is about, named in the answer
    ride_date: str | None
    notice: str | None = None  # answers-table key of a fixed reply (e.g. `no_other_ride`)


@cache
def load_followups() -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for locale in LOCALES:
        for rule, words in i18n.load_chat(locale).get("followups", {}).items():
            merged.setdefault(rule, []).extend(normalize(w).strip() for w in words)
    return {rule: tuple(words) for rule, words in merged.items()}


def _rebuild(state: ConvState, session_id: str) -> Plan | None:
    """The previous question's plan on another ride."""
    if state.tool is None or state.tool in ("compare_sessions", "query_ride_history"):
        return None
    if "session_id" not in state.arguments:
        return None
    args = {**state.arguments, "session_id": session_id}
    parts = tuple(p for p in (state.metric or "").split(",") if p)
    return Plan(state.tool, args, state.topic, parts)


def _is_followup_shape(text: str) -> bool:
    return len(text.split()) <= MAX_FOLLOWUP_WORDS


async def resolve(
    message: str,
    state: ConvState,
    tool_names: set[str],
    list_rides: RideLister,
    session_id_pinned: str | None = None,
    locale: i18n.Locale = "en",
) -> Resolution | None:
    if state.empty or state.session_id is None or session_id_pinned is not None:
        return None
    text = normalize(message)
    words = load_followups()
    wants_compare = has_word(text, words["compare"])
    wants_explain = has_word(text, load_routes()["explain"])
    neighbour = next(
        (offset for rule, offset in (("previous", 1), ("next", -1)) if has_word(text, words[rule])),
        None,
    )
    if has_word(text, words["same_ride"]) and not (wants_compare or neighbour or wants_explain):
        # "How many times did I stop on that one?": its own topic, on the carried ride.
        own = _own_plan(message, state.session_id, tool_names, locale)
        if own is not None:
            return _made(own, state.session_id, state.ride_date, tool_names)
    short = _is_followup_shape(text)
    if not short and neighbour is not None and len(text.split()) <= MAX_NAMED_WORDS:
        # "What was the highest coolant temperature on the previous ride?"
        short = _own_plan(message, state.session_id, tool_names, locale) is not None
    if not short and not wants_compare and not wants_explain:
        return None
    if wants_compare:
        return await _compare(text, state, tool_names, list_rides)
    if neighbour is not None:
        return await _neighbour(neighbour, message, state, tool_names, list_rides, locale)
    if wants_explain:
        return _explain(text, state, tool_names)
    return _refocus(message, text, state, tool_names, locale)


def _own_plan(message: str, sid: str, names: set[str], locale: i18n.Locale) -> Plan | None:
    """The plan of a message that names its own topic, on ride `sid`; else None."""
    plan = route(message, names, sid, locale)
    return plan if plan is not None and plan.arguments.get("session_id") == sid else None


def _made(plan: Plan | None, sid: str, ride_date: str | None, names: set[str]) -> Resolution | None:
    return Resolution(plan, sid, ride_date) if plan and plan.tool in names else None


async def _shifted(state: ConvState, list_rides: RideLister, offset: int) -> Ride | None:
    rides = await list_rides()
    ids = [sid for sid, _ in rides]
    if state.session_id not in ids:
        return None
    index = ids.index(state.session_id) + offset
    return rides[index] if 0 <= index < len(rides) else None


async def _compare(
    text: str, state: ConvState, names: set[str], list_rides: RideLister
) -> Resolution | None:
    """compare it with yesterday / the previous one: the carried ride against another."""
    assert state.session_id is not None
    words, routes = load_followups(), load_routes()
    if "compare_sessions" not in names:
        return None
    named = next((SIGNALS[t] for t in SIGNAL_TOPICS if has_word(text, routes[t])), None)
    signal = named or state.arguments.get("signal")
    if signal is None and has_word(text, words["both"]):
        signal = state.signal  # a summary question in between does not change the subject
    if signal is None:
        return None
    target: Ride | None = None
    if has_word(text, words["yesterday"]) and state.ride_date:
        day = (date.fromisoformat(state.ride_date) - timedelta(days=1)).isoformat()
        target = next(((s, c) for s, c in await list_rides() if c[:10] == day), None)
    elif has_word(text, words["previous"]) or has_word(text, words["last"]):
        target = await _shifted(state, list_rides, 1)
    elif has_word(text, words["both"]):
        # "Compare the two": the carried ride and its newer neighbour (the one the talk usually
        # came from), else the older one; the answer names both days.
        newer = await _shifted(state, list_rides, -1)
        if newer is not None:
            args = {"session_a": newer[0], "session_b": state.session_id, "signal": signal}
            return _made(Plan("compare_sessions", args, "compare"), newer[0], newer[1][:10], names)
        target = await _shifted(state, list_rides, 1)
    if target is None:
        return None
    args = {"session_a": state.session_id, "session_b": target[0], "signal": signal}
    return _made(
        Plan("compare_sessions", args, "compare"), state.session_id, state.ride_date, names
    )


async def _neighbour(
    offset: int,
    message: str,
    state: ConvState,
    names: set[str],
    list_rides: RideLister,
    locale: i18n.Locale,
) -> Resolution | None:
    """The one before / after: the question of the message itself on the adjacent ride by start
    time, else (it names no topic) the previous question."""
    assert state.session_id is not None

    def plan_on(sid: str) -> Plan | None:
        own = _own_plan(message, sid, names, locale)
        if own is not None:
            return own
        carried = _rebuild(state, sid)
        if carried is None or carried.tool != "compute_signal_stats":
            return carried
        text, routes = normalize(message), load_routes()
        parts = tuple(p for p in STAT_PARTS if has_word(text, routes[f"stat_{p}"]))
        return replace(carried, parts=parts) if parts else carried

    if plan_on(state.session_id) is None:
        return None
    ride = await _shifted(state, list_rides, offset)
    if ride is None:
        return Resolution(None, state.session_id, state.ride_date, "no_other_ride")
    return _made(plan_on(ride[0]), ride[0], ride[1][:10], names)


def _explain(text: str, state: ConvState, names: set[str]) -> Resolution | None:
    """why / is that normal: explain the reading named in the question, else the one just
    answered (the carried topic or signal), on the carried ride (D-131 item 1)."""
    assert state.session_id is not None
    routes = load_routes()
    topic = explain_topic(text, routes) or explain.topic_for(state.topic)
    if topic is None and state.signal is not None:
        topic = next((t for t in SIGNAL_TOPICS if SIGNALS[t] == state.signal), None)
    if topic is None or len(text.split()) > MAX_EXPLAIN_WORDS:
        return None
    args = {"topic_or_signal": topic, "session_id": state.session_id}
    plan = Plan("explain_context", args, topic)
    return _made(plan, state.session_id, state.ride_date, names)


def _refocus(
    message: str, text: str, state: ConvState, names: set[str], locale: i18n.Locale
) -> Resolution | None:
    """what about <topic> / and the <part>: the same ride, a new topic or statistic part."""
    assert state.session_id is not None
    words, routes = load_followups(), load_routes()
    topic = next(
        (t for t in (*SIGNAL_TOPICS, *CARD_TOPICS, "marks") if has_word(text, routes[t])), None
    )
    cue = has_word(text, words["cue"])
    if topic and (cue or len(text.split()) <= 4):
        plan = route(message, names, state.session_id, locale)
        return _made(plan, state.session_id, state.ride_date, names)
    parts = tuple(p for p in STAT_PARTS if has_word(text, routes[f"stat_{p}"]))
    if parts and (cue or len(text.split()) <= 4) and state.tool == "compute_signal_stats":
        base = _rebuild(state, state.session_id)
        if base is not None:
            plan = Plan(base.tool, base.arguments, base.focus, parts)
            return _made(plan, state.session_id, state.ride_date, names)
    return None


def ride_order(rows: Any) -> list[Ride]:
    """`(session_id, created_utc)` sorted by ride start, newest first (never import order)."""
    out: list[Ride] = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("session_id"), str):
            created = row.get("created_utc")
            out.append((row["session_id"], created if isinstance(created, str) else ""))
    return sorted(out, key=lambda r: (r[1], r[0]), reverse=True)
