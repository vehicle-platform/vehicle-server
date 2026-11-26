"""Rider-readable labels and unit formatting, shared by the chat templates and the
notifications (D-121, D-123, D-125).

Formatting is a unit conversion of a stored or tool-returned value, never new math: seconds
become "18 min 36 s" / "18 dk 36 sn", kilometres keep one decimal, counts are integers.
Locale strings and decimal separators come from `locales/<locale>.json`. Every number in a
sentence comes from the values passed in.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from vehicle_server import i18n

# signal -> how the value is written: duration (seconds in), km, count, c (degC), v, pct, rpm, num
_SIGNAL_KINDS: dict[str, str] = {
    "ride_distance": "km",
    "ride_time": "duration",
    "ride_idle_time": "duration",
    "ride_stop_count": "count",
    "ride_warmup_time": "duration",
    "ride_start_coolant_temp": "c",
    "ride_end_coolant_temp": "c",
    "ride_coolant_rate_max": "num",
    "ride_thermal_cycle_count": "count",
    "ride_cranking_dip": "v",
    "ride_rest_voltage": "v",
    "ride_shift_count": "count",
    "ride_launch_count": "count",
    "ride_over_rev_time": "duration",
    "ride_aggressiveness_score": "num",
}

_UNIT_TEXT = {"c": " °C", "v": " V", "pct": " %", "rpm": " rpm"}

# Rider-relevant values of the one-sentence ride summary, in reading order.
SENTENCE_NAMES = ("ride_distance", "ride_time", "ride_stop_count", "ride_idle_time")


def _rider(locale: str) -> dict[str, object]:
    data: dict[str, object] = i18n.load(locale)["rider"]
    return data


def _decimal(text: str, locale: str) -> str:
    sep = str(_rider(locale)["decimal"])
    return text.replace(".", sep) if sep != "." else text


def _number(value: float, decimals: int, locale: str, strip: bool = False) -> str:
    text = f"{value:.{decimals}f}"
    if strip and "." in text:
        text = text.rstrip("0").rstrip(".")
    return _decimal(text, locale)


def format_duration(seconds: float, locale: str = i18n.DEFAULT_LOCALE) -> str:
    """Whole seconds as "18 min 36 s" / "18 dk 36 sn"; zero parts after the first drop."""
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    raw_units = _rider(locale)["duration_units"]
    assert isinstance(raw_units, list)
    units = (str(raw_units[0]), str(raw_units[1]), str(raw_units[2]))
    parts = [(hours, units[0]), (minutes, units[1]), (secs, units[2])]
    while parts and parts[0][0] == 0 and len(parts) > 1:
        parts.pop(0)
    shown = [f"{n} {u}" for n, u in parts if n or len(parts) == 1]
    return " ".join(shown) if shown else f"0 {units[2]}"


def format_km(value: float, locale: str = i18n.DEFAULT_LOCALE) -> str:
    return f"{_number(value, 1, locale)} km"


def format_count(value: float) -> str:
    return str(int(round(value)))


def format_value(
    name: str,
    value: float,
    unit: str | None,
    locale: str = i18n.DEFAULT_LOCALE,
    label_has_unit: bool = False,
) -> str:
    """One signal value as text: the table decides the kind, else the tool's own unit.

    `label_has_unit`: the label already names the unit ("... (°C/min)"), so no suffix is added.
    """
    kind = _SIGNAL_KINDS.get(name, "num")
    if kind == "duration":
        return format_duration(value, locale)
    if kind == "km":
        return format_km(value, locale)
    if kind == "count":
        return format_count(value)
    suffix = "" if label_has_unit else (_UNIT_TEXT.get(kind) or (f" {unit}" if unit else ""))
    if kind in ("c", "v"):
        return _number(value, 1, locale) + suffix
    return _number(value, 2, locale, strip=True) + suffix


def label(name: str, locale: str = i18n.DEFAULT_LOCALE) -> str | None:
    signals = _rider(locale)["signals"]
    assert isinstance(signals, dict)
    value = signals.get(name)
    return str(value) if value is not None else None


def _usable(values: Mapping[str, float], name: str) -> float | None:
    value = values.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def ride_sentence(values: Mapping[str, float], locale: str = i18n.DEFAULT_LOCALE) -> str | None:
    """The natural-language ride summary, from whichever of the four values exist."""
    distance = _usable(values, "ride_distance")
    duration = _usable(values, "ride_time")
    stops = _usable(values, "ride_stop_count")
    idle = _usable(values, "ride_idle_time")
    tpl = _rider(locale)["sentence"]
    assert isinstance(tpl, dict)
    sentences: list[str] = []
    if distance is not None and duration is not None:
        d, t = format_km(distance, locale), format_duration(duration, locale)
        sentences.append(str(tpl["distance_and_duration"]).format(d=d, t=t))
    elif distance is not None:
        d = format_km(distance, locale)
        sentences.append(str(tpl["distance_only"]).format(d=d))
    elif duration is not None:
        t = format_duration(duration, locale)
        sentences.append(str(tpl["duration_only"]).format(t=t))
    tail: list[str] = []
    if stops is not None:
        n = format_count(stops)
        tail.append(str(tpl["stops"]).format(n=n))
    if idle is not None:
        i = format_duration(idle, locale)
        tail.append(str(tpl["idle"]).format(i=i))
    if tail:
        joined = str(tpl["tail_join"]).join(tail)
        sentences.append(joined[0].upper() + joined[1:] + ".")
    return " ".join(sentences) or None


def input_label(name: str, locale: str = i18n.DEFAULT_LOCALE) -> str:
    """Human label of an input a ride summary can lack (data-quality notifications)."""
    inputs = _rider(locale)["inputs"]
    assert isinstance(inputs, dict)
    known = inputs.get(name)
    if known is not None:
        return str(known)
    base = name.split(".", 1)[-1].replace("_", " ").lower()
    return base[:1].upper() + base[1:]
