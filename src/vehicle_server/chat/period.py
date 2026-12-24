"""A question about a period: "how far did I ride this month", "how many km in total".

Runs next to `dayref`, without an LLM. Distance, ride time, idle time and stops of a period are
added up over its rides from the stored ride values (`query_ride_history`); every other
question of one ride uses the newest ride of the period, named with its date. Before this step
the period was ignored and the newest ride answered for all of them.

Words live in the locale section `days`. Days are UTC days of the ride start; a week starts on
Monday. A message that names one ride ("in total on my last ride") is left to the other rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache

from vehicle_server import i18n
from vehicle_server.chat import answers
from vehicle_server.chat.dayref import PROBE_ID, day_words, plan_on
from vehicle_server.chat.followup import Resolution, Ride, RideLister, load_followups
from vehicle_server.chat.keywords import LOCALES, has_word, normalize
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import DATE_FIND, SESSION_ID_FIND, STAT_PARTS, load_routes

HISTORY = "query_ride_history"


@dataclass(frozen=True)
class Period:
    start: date | None  # None: from the first ride on
    end: date


@cache
def _last_days() -> tuple[re.Pattern[str], ...]:
    phrases = [p for loc in LOCALES for p in i18n.load_chat(loc)["days"]["last_days"]]
    return tuple(
        re.compile(r"\b" + r"(\d{1,3})".join(re.escape(normalize(x)) for x in p.split("{n}")))
        for p in phrases
    )


def named_period(message: str, today: date) -> Period | None:
    """The one period the message names, else None."""
    if SESSION_ID_FIND.search(message) or DATE_FIND.search(message):
        return None
    text, words, carried = normalize(message), day_words(), load_followups()
    if has_word(text, words["one_ride"]) or any(
        has_word(text, carried[rule]) for rule in ("compare", "previous", "next")
    ):
        return None
    monday = today - timedelta(days=today.weekday())
    first = today.replace(day=1)
    new_year = today.replace(month=1, day=1)
    day = timedelta(days=1)
    named = {
        "this_week": Period(monday, today),
        "last_week": Period(monday - timedelta(days=7), monday - day),
        "this_month": Period(first, today),
        "last_month": Period((first - day).replace(day=1), first - day),
        "this_year": Period(new_year, today),
        "last_year": Period((new_year - day).replace(month=1, day=1), new_year - day),
    }
    found = [period for rule, period in named.items() if has_word(text, words[rule])]
    for pattern in _last_days():
        found += [
            Period(today - timedelta(days=int(m[1]) - 1), today)
            for m in pattern.finditer(text)
            if int(m[1]) > 0
        ]
    if not found and has_word(text, (*words["total"], *words["longest"], *words["shortest"])):
        return Period(None, today)
    return found[0] if len(found) == 1 else None


async def resolve(
    message: str,
    tool_names: set[str],
    list_rides: RideLister,
    today: date,
    locale: i18n.Locale = "en",
    max_listed: int | None = None,
) -> Resolution | None:
    """`max_listed`: a ride list this long may be cut, so its oldest ride is not the first."""
    period = named_period(message, today)
    if period is None:
        return None
    extreme = _extreme(message)
    if extreme is not None and HISTORY in tool_names:
        rides = await list_rides()
        return _history(period, rides, extreme, max_listed) if rides else None
    probe = plan_on(message, PROBE_ID, tool_names, locale)
    if probe is None or probe.tool == "check_symptom":
        return None
    counting = probe.tool == "list_sessions"
    if counting and period.start is None:
        return None  # "how many rides in total": the listing knows the total
    if not counting and probe.arguments.get("session_id") != PROBE_ID:
        return None
    rides = await list_rides()
    if not rides:
        return None
    text, routes = normalize(message), load_routes()
    adds_up = probe.focus in answers.PERIOD_VALUES and not any(
        has_word(text, routes[f"stat_{p}"]) for p in STAT_PARTS
    )
    if HISTORY in tool_names and (counting or adds_up):
        return _history(period, rides, Plan(HISTORY, {}, probe.focus), max_listed)
    if counting:
        return None
    low, high = period.start.isoformat() if period.start else "", period.end.isoformat()
    inside = [r for r in rides if low <= r[1][:10] and (not low or r[1][:10] <= high)]
    if not inside:
        return Resolution(None, "", None, "period_none", answers.period_bounds(low, high, locale))
    sid, created = inside[0]
    return Resolution(plan_on(message, sid, tool_names, locale), sid, created[:10])


def _extreme(message: str) -> Plan | None:
    """ "Which was my longest ride": by distance, or by ride time when the question says so."""
    text, words = normalize(message), day_words()
    kind = next((k for k in ("longest", "shortest") if has_word(text, words[k])), None)
    if kind is None:
        return None
    basis = "time" if has_word(text, words["by_time"]) else "distance"
    return Plan(HISTORY, {}, kind, (basis,))


def _history(period: Period, rides: list[Ride], asked: Plan, max_listed: int | None) -> Resolution:
    """The history call of the period; without a start from the first ride on."""
    start, end = period.start, period.end.isoformat()
    first = start.isoformat() if start else rides[-1][1][:10]
    if start is None:
        end = max(end, rides[0][1][:10])
        if max_listed is not None and len(rides) >= max_listed:
            first = date(2000, 1, 1).isoformat()
    args = {"start_date": first, "end_date": end}
    plan = Plan(HISTORY, args, f"{answers.PERIOD_FOCUS}{asked.focus}", asked.parts)
    return Resolution(plan, "", None)
