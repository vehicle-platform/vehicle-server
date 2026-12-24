"""A question that names one day: "how far did I ride yesterday", "the ride on 22 December".

Runs before the follow-ups and the tool choice, without an LLM. The named day picks the ride;
without a ride on that day the answer says so. Without this step the day was ignored and the
newest ride answered for it.

Day words live in the locale section `days`, matched on the folded text (`keywords.has_word`,
`$` = whole word). Days are UTC days of the ride start, like the ride dates of the answers. A
message with a session id, two days, a period ("since yesterday") or a reference to another ride
is left to the other rules, and so is a symptom ("it does not start today").
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from functools import cache

from vehicle_server import i18n
from vehicle_server.chat import answers
from vehicle_server.chat.followup import Resolution, Ride, RideLister, load_followups
from vehicle_server.chat.keywords import LOCALES, WHOLE_WORD, has_word, normalize
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import DATE_FIND, SESSION_ID_FIND, route

_LEAP_CYCLE = 8  # years to look back for a day without a year (29 February)
PROBE_ID = "00000000-000000-0000"


@cache
def day_words() -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for locale in LOCALES:
        for rule, words in i18n.load_chat(locale)["days"].items():
            if rule not in ("months", "last_days"):
                merged.setdefault(rule, []).extend(normalize(w).strip() for w in words)
    return {rule: tuple(words) for rule, words in merged.items()}


@cache
def _month_patterns() -> tuple[tuple[int, re.Pattern[str]], ...]:
    """`22 December 2026`, `22nd of Dec` and `December 22nd, 2026`, per month."""
    out = []
    for index in range(12):
        names = [n for loc in LOCALES for n in i18n.load_chat(loc)["days"]["months"][index]]
        name = "|".join(
            re.escape(normalize(n).removesuffix(WHOLE_WORD))
            + (r"\b" if n.endswith(WHOLE_WORD) else r"\w*")
            for n in names
        )
        day = r"\b(?P<{0}>\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)"
        year = r"(?:,?\s+(?P<{0}>(?:19|20)\d\d)\b)?"
        pattern = (
            rf"{day.format('d1')}\.?\s+(?:of\s+)?(?:{name}){year.format('y1')}"
            rf"|\b(?:{name})\s+{day.format('d2')}{year.format('y2')}"
        )
        out.append((index + 1, re.compile(pattern)))
    return tuple(out)


def _calendar_day(month: int, day: int, year: int | None, today: date) -> date | None:
    """Without a year the newest such day that is not in the future (one day of slack: the
    rider's calendar can be ahead of UTC)."""
    years = [year] if year is not None else range(today.year + 1, today.year - _LEAP_CYCLE - 1, -1)
    for candidate in years:
        try:
            found = date(candidate, month, day)
        except ValueError:
            continue
        if year is not None or found <= today + timedelta(days=1):
            return found
    return None


def named_day(message: str, today: date) -> date | None:
    """The one day the message names, else None."""
    if SESSION_ID_FIND.search(message):
        return None
    text, words, carried = normalize(message), day_words(), load_followups()
    if has_word(text, words["period"]) or any(
        has_word(text, carried[rule]) for rule in ("compare", "previous", "next")
    ):
        return None
    days: set[date] = set()
    if has_word(text, words["today"]):
        days.add(today)
    if has_word(text, words["yesterday"]):
        days.add(today - timedelta(days=1))
    for iso in DATE_FIND.findall(message):
        try:
            days.add(date.fromisoformat(iso))
        except ValueError:
            return None
    for month, pattern in _month_patterns():
        for m in pattern.finditer(text):
            year = m["y1"] or m["y2"]
            found = _calendar_day(
                month, int(m["d1"] or m["d2"]), int(year) if year else None, today
            )
            if found is None:
                return None
            days.add(found)
    return days.pop() if len(days) == 1 else None


def plan_on(message: str, sid: str, names: set[str], locale: i18n.Locale) -> Plan | None:
    plan = route(message, names, sid, locale)
    text = normalize(message)
    if plan is None and has_word(text, day_words()["ride"]) and "get_ride_summary" in names:
        return Plan("get_ride_summary", {"session_id": sid}, "summary")
    return plan


async def resolve(
    message: str,
    tool_names: set[str],
    list_rides: RideLister,
    today: date,
    locale: i18n.Locale = "en",
    max_listed: int | None = None,
) -> Resolution | None:
    """The question on the newest ride of the named day, or a notice when there is none.

    `max_listed`: a list this long may be cut, so a missing day proves nothing."""
    day = named_day(message, today)
    if day is None:
        return None
    # Which ride does not matter yet: only whether the question is about one ride.
    probe = plan_on(message, PROBE_ID, tool_names, locale)
    if probe is None or probe.tool == "check_symptom":
        return None
    counting = probe.tool == "list_sessions"
    if not counting and probe.arguments.get("session_id") != PROBE_ID:
        return None
    rides = await list_rides()
    if not rides:
        return None
    iso = day.isoformat()
    on_day: list[Ride] = [r for r in rides if r[1][:10] == iso]
    label = answers.ride_label(iso, locale)
    if not on_day:
        if max_listed is not None and len(rides) >= max_listed:
            return None
        newest = answers.ride_label(rides[0][1], locale)
        return Resolution(None, "", iso, "day_no_ride", {"date": label, "newest": newest})
    if counting:
        key = "day_rides_one" if len(on_day) == 1 else "day_rides"
        return Resolution(None, "", iso, key, {"date": label, "count": len(on_day)})
    sid = on_day[0][0]
    plan = plan_on(message, sid, tool_names, locale)
    return Resolution(plan, sid, iso, rides_on_day=len(on_day))
