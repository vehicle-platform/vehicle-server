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

_STAT = re.compile(r"(?P<base>.+)_(?P<stat>min|max|mean|p05|p50|p95|std|last)(?:_(?P<side>[ab]))?")
_LISTS = ("values", "signals")


def _label(name: str, locale: i18n.Locale) -> str | None:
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
    return f"{text} ({match['side']})" if match["side"] else text


def localized(result: Any, locale: i18n.Locale) -> Any:
    """The result with translated labels; the given object is never changed (it may be cached)."""
    if not isinstance(result, dict):
        return result
    out = dict(result)
    for key in _LISTS:
        rows = result.get(key)
        if isinstance(rows, list):
            out[key] = [_row(row, locale) for row in rows]
    return out


def _row(row: Any, locale: i18n.Locale) -> Any:
    if not isinstance(row, dict) or not isinstance(row.get("name"), str) or "label" not in row:
        return row
    label = _label(row["name"], locale)
    return row if label is None else {**row, "label": label}
