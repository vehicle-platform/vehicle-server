"""Deterministic answers rendered from a tool result (no LLM): fallback of the number guard."""

from __future__ import annotations

from typing import Any

from vehicle_server import i18n, rider_text

MAX_LINES = 8
RIDE_EXTRA_LINES = 3  # labelled values after the ride sentence


def _tpl(locale: i18n.Locale) -> dict[str, Any]:
    data: dict[str, Any] = i18n.load(locale)["templates"]
    return data


def _labels(locale: i18n.Locale) -> dict[str, str]:
    labels: dict[str, str] = _tpl(locale)["labels"]
    return labels


def unsupported(locale: i18n.Locale) -> str:
    """The fixed reply for a question no tool can answer (read on use, not at import)."""
    return str(i18n.get("templates.unsupported", locale))


def error(locale: i18n.Locale) -> str:
    """The fixed reply when answering failed."""
    return str(i18n.get("templates.error", locale))


def no_sessions(locale: i18n.Locale) -> str:
    """The fixed reply when no ride is stored yet."""
    return str(i18n.get("templates.no_sessions", locale))


def fmt_number(value: float | int, locale: i18n.Locale = i18n.DEFAULT_LOCALE) -> str:
    """Up to two decimals, locale decimal separator; the guard accepts this rounding."""
    if isinstance(value, int):
        return str(value)
    return i18n.format_decimal(value, 2, locale, strip=True)


def _scalar(value: Any, locale: i18n.Locale) -> str:
    if isinstance(value, bool):
        tpl = _tpl(locale)
        return str(tpl["bool_true"] if value else tpl["bool_false"])
    if isinstance(value, (int, float)):
        return fmt_number(value, locale)
    if isinstance(value, dict) and "untrusted_text" in value:
        return str(value["untrusted_text"])
    return str(value)


def _sessions(result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    labels = _labels(locale)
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


def _ride_summary(result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    """A natural sentence from the rider-relevant values, then the other labelled scalars.

    Every number is the tool's own value, only converted to a unit the rider reads
    (seconds -> "18 min 36 s" / "18 dk 36 sn", km with one decimal); nothing is computed.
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
        lbl = rider_text.label(name, locale)
        # Rider text only: unlabelled (engineering) names stay in the tool card, not here.
        if name in rider_text.SENTENCE_NAMES or lbl is None or extras >= RIDE_EXTRA_LINES:
            continue
        text = rider_text.format_value(name, value, unit, locale, label_has_unit="(" in lbl)
        lines.append(f"{lbl}: {text}")
        extras += 1
    return lines


def _faults(result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    labels = _labels(locale)
    if result.get("available") is False:
        return [str(result.get("reason", ""))]
    lines = []
    count = result.get("count")
    if isinstance(count, int):
        lines.append(f"{labels['faults']}: {count}")
    stop = False
    for entry in result.get("entries", []):
        if isinstance(entry, dict):
            raw_cause = entry.get("root_cause")
            cause = (
                _scalar(raw_cause, locale)
                if isinstance(raw_cause, str) and raw_cause.strip()
                else str(i18n.load_chat(locale)["answers"]["generic_fault"])
            )
            fid = str(entry.get("id") or "").strip()
            lines.append(f"{fid}: {cause}" if fid else cause)
            stop = stop or entry.get("advise_stop") is True
    if stop:
        lines.append(labels["stop"])
    return lines


def _render_via_answers(tool: str, result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    from vehicle_server.chat import answers
    from vehicle_server.chat.planner import Plan

    rendered = answers.render(Plan(tool, {}), result, locale)
    return rendered.splitlines() if rendered else []


def _explain_context(result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    return _render_via_answers("explain_context", result, locale)


def _search_knowledge(result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    return _render_via_answers("search_knowledge", result, locale)


def _related(result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    return _render_via_answers("get_related", result, locale)


def _generic(result: Any, locale: i18n.Locale) -> list[str]:
    from vehicle_server.chat import answers

    labels = _labels(locale)
    if isinstance(result, str):
        return [answers.clean_rider_text(line, locale) for line in result.splitlines()]
    if isinstance(result, list):
        return [f"{len(result)} {labels['items']}"]
    lines = []
    for key, value in (result or {}).items():
        if key == "note":
            continue
        shown_key = answers.clean_rider_text(str(key), locale)
        if isinstance(value, list):
            lines.append(f"{shown_key}: {len(value)} {labels['items']}")
        elif isinstance(value, dict) and "untrusted_text" not in value:
            lines.append(f"{shown_key}: ...")
        else:
            shown_val = answers.clean_rider_text(_scalar(value, locale), locale)
            lines.append(f"{shown_key}: {shown_val}")
    return lines


def _signal_stats(result: dict[str, Any], locale: i18n.Locale) -> list[str]:
    """count / min / max / mean of `compute_signal_stats`, with the signal's own unit."""
    labels = _labels(locale)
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
    "explain_context": _explain_context,
    "search_knowledge": _search_knowledge,
    "get_related": _related,
}


def render(tool: str, result: Any, locale: i18n.Locale = i18n.DEFAULT_LOCALE) -> str:
    """Tool-specific for the common tools, `key: value` lines otherwise; at most 8 lines."""
    renderer = _RENDERERS.get(tool)
    lines = renderer(result, locale) if renderer and isinstance(result, dict) else []
    lines = [line for line in lines if line.strip()] or _generic(result, locale)
    lines = [line for line in lines if line.strip()]
    if not lines:
        return _labels(locale)["empty"]
    if len(lines) > MAX_LINES:
        lines = [*lines[: MAX_LINES - 1], _labels(locale)["more"]]
    return "\n".join(lines)
