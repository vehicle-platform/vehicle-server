"""Rider-language labels of the values in a tool result, for the data card of an answer.

vehicle-mcp names every number in English ("Coolant temp average"). The app shows these labels
under the answer, so a Turkish answer had an English card. Only the `label` of an entry changes,
and only when the locale tables know the quantity; names, numbers and units stay as computed.
"""

from __future__ import annotations

import re
from typing import Any

from vehicle_server import i18n, rider_text
from vehicle_server.chat import answers
from vehicle_server.chat.state import date_of_session

_STAT = re.compile(r"(?P<base>.+)_(?P<stat>min|max|mean|p05|p50|p95|std|last)(?:_(?P<side>[ab]))?")
_LISTS = ("values", "signals")
_RIDES = ("session_a", "session_b")


def _label(name: str, locale: i18n.Locale, day: str | None) -> str | None:
    own = rider_text.label(name, locale)
    if own is not None:
        return own
    match = _STAT.fullmatch(name)
    if match is None:
        return None
    quantity = answers.existing_label(match["base"], locale)
    if quantity is None:
        return None
    text = answers.fixed(f"card_{match['stat']}", locale, label=quantity)
    return f"{text} ({day or match['side']})" if match["side"] else text


def localized(result: Any, locale: i18n.Locale, day: str | None = None) -> Any:
    """The result with translated labels; the given object is never changed (it may be cached).

    A comparison holds one block of values per ride: `day` then names the ride of a block, where
    the tool only says "(a)" and "(b)".
    """
    if not isinstance(result, dict):
        return result
    out = dict(result)
    for key in _LISTS:
        rows = result.get(key)
        if isinstance(rows, list):
            out[key] = [_row(row, locale, day) for row in rows]
    for key in _RIDES:
        ride = result.get(key)
        if isinstance(ride, dict):
            iso = date_of_session(ride.get("session_id"))
            out[key] = localized(ride, locale, answers.ride_label(iso, locale) if iso else None)
    return out


def _row(row: Any, locale: i18n.Locale, day: str | None) -> Any:
    if not isinstance(row, dict) or not isinstance(row.get("name"), str) or "label" not in row:
        return row
    label = _label(row["name"], locale, day)
    return row if label is None else {**row, "label": label}
