"""Deterministic answers rendered from a tool result (no LLM): fallback of the number guard."""

from __future__ import annotations

from typing import Any

from vehicle_server import rider_text

MAX_LINES = 8
RIDE_EXTRA_LINES = 3  # labelled values after the ride sentence

UNSUPPORTED = {
    "tr": "Bunu motorun verilerinden cevaplayamıyorum.",
    "en": "I cannot answer that from the bike's data.",
}
ERROR = {
    "tr": "Motorun verilerine şu an ulaşılamadı.",
    "en": "The bike's data is not available right now.",
}
NO_SESSIONS = {
    "tr": "Kayıtlı sürüş bulunamadı.",
    "en": "No recorded ride was found.",
}
_LABELS = {
    "tr": {
        "total": "Kayıtlı sürüş sayısı",
        "ride": "Sürüş",
        "loss": "veri kaybı %",
        "faults": "Katalogdaki arıza kaydı sayısı",
        "stop": "Güvenli bir yerde durup motoru kontrol ettirin.",
        "items": "kayıt",
        "empty": "Sonuç boş.",
        "more": "(devamı kısaltıldı)",
        "stats": "Veri noktası",
        "min": "En düşük",
        "max": "En yüksek",
        "mean": "Ortalama",
    },
    "en": {
        "total": "Recorded rides",
        "ride": "Ride",
        "loss": "data loss %",
        "faults": "Fault catalog entries",
        "stop": "Stop somewhere safe and have the bike inspected.",
        "items": "items",
        "empty": "The result is empty.",
        "more": "(truncated)",
        "stats": "Samples",
        "min": "Lowest",
        "max": "Highest",
        "mean": "Average",
    },
}


def fmt_number(value: float | int, locale: str = "tr") -> str:
    """Up to two decimals, locale decimal separator; the guard accepts this rounding."""
    if isinstance(value, int):
        return str(value)
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") if locale == "tr" else text


def _scalar(value: Any, locale: str) -> str:
    if isinstance(value, bool):
        return ("evet" if value else "hayır") if locale == "tr" else str(value).lower()
    if isinstance(value, (int, float)):
        return fmt_number(value, locale)
    if isinstance(value, dict) and "untrusted_text" in value:
        return str(value["untrusted_text"])
    return str(value)


def _sessions(result: dict[str, Any], locale: str) -> list[str]:
    labels = _LABELS[locale]
    lines = []
    if isinstance(result.get("total"), int):
        lines.append(f"{labels['total']}: {result['total']}")
    for row in result.get("sessions", []):
        if not isinstance(row, dict):
            continue
        day = str(row.get("created_utc", ""))[:10]
        line = f"{labels['ride']} {row.get('session_id')} ({day})"
        loss = row.get("loss_percent")
        if isinstance(loss, (int, float)) and not isinstance(loss, bool):
            line += f", {labels['loss']}{fmt_number(loss, locale)}"
        lines.append(line)
    return lines


def _ride_summary(result: dict[str, Any], locale: str) -> list[str]:
    """A natural sentence from the rider-relevant values, then the other labelled scalars.

    Every number is the tool's own value, only converted to a unit the rider reads
    (seconds -> "18 dk 36 sn", km with one decimal); nothing is computed.
    """
    scalars: dict[str, tuple[float, str | None]] = {}
    for entry in result.get("signals", []):
        if not isinstance(entry, dict) or entry.get("kind") != "scalar":
            continue
        value = entry.get("value")
        name = entry.get("name")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if isinstance(name, str):
            unit = entry.get("unit")
            scalars[name] = (float(value), unit if isinstance(unit, str) else None)
    lines: list[str] = []
    sentence = rider_text.ride_sentence({k: v[0] for k, v in scalars.items()}, locale)
    if sentence:
        lines.append(sentence)
    extras = 0
    for name, (value, unit) in scalars.items():
        label = rider_text.label(name, locale)
        # Rider text only: unlabelled (engineering) names stay in the tool card, not here.
        if name in rider_text.SENTENCE_NAMES or label is None or extras >= RIDE_EXTRA_LINES:
            continue
        text = rider_text.format_value(name, value, unit, locale, label_has_unit="(" in label)
        lines.append(f"{label}: {text}")
        extras += 1
    return lines


def _faults(result: dict[str, Any], locale: str) -> list[str]:
    labels = _LABELS[locale]
    if result.get("available") is False:
        return [str(result.get("reason", ""))]
    lines = []
    count = result.get("count")
    if isinstance(count, int):
        lines.append(f"{labels['faults']}: {count}")
    stop = False
    for entry in result.get("entries", []):
        if isinstance(entry, dict):
            lines.append(f"{entry.get('id')}: {_scalar(entry.get('root_cause'), locale)}")
            stop = stop or entry.get("advise_stop") is True
    if stop:
        lines.append(labels["stop"])
    return lines


def _generic(result: Any, locale: str) -> list[str]:
    labels = _LABELS[locale]
    if isinstance(result, str):
        return result.splitlines()
    if isinstance(result, list):
        return [f"{len(result)} {labels['items']}"]
    lines = []
    for key, value in (result or {}).items():
        if key == "note":
            continue
        if isinstance(value, list):
            lines.append(f"{key}: {len(value)} {labels['items']}")
        elif isinstance(value, dict) and "untrusted_text" not in value:
            lines.append(f"{key}: ...")
        else:
            lines.append(f"{key}: {_scalar(value, locale)}")
    return lines


def _signal_stats(result: dict[str, Any], locale: str) -> list[str]:
    """count / min / max / mean of `compute_signal_stats`, with the signal's own unit."""
    labels = _LABELS[locale]
    unit = result.get("unit")
    suffix = f" {unit}" if isinstance(unit, str) and unit else ""
    lines = []
    for key in ("min", "max", "mean"):
        value = result.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            lines.append(f"{labels[key]}: {fmt_number(value, locale)}{suffix}")
    count = result.get("count")
    if isinstance(count, int) and not isinstance(count, bool):
        lines.append(f"{labels['stats']}: {count}")
    return lines


_RENDERERS = {
    "compute_signal_stats": _signal_stats,
    "list_sessions": _sessions,
    "get_ride_summary": _ride_summary,
    "list_fault_catalog": _faults,
}


def render(tool: str, result: Any, locale: str = "tr") -> str:
    """Tool-specific for the common tools, `key: value` lines otherwise; at most 8 lines."""
    renderer = _RENDERERS.get(tool)
    lines = renderer(result, locale) if renderer and isinstance(result, dict) else []
    lines = [line for line in lines if line.strip()] or _generic(result, locale)
    lines = [line for line in lines if line.strip()]
    if not lines:
        return _LABELS[locale]["empty"]
    if len(lines) > MAX_LINES:
        lines = [*lines[: MAX_LINES - 1], _LABELS[locale]["more"]]
    return "\n".join(lines)
