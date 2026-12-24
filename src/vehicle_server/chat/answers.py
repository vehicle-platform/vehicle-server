"""Template-first answers (T42): a small set of labelled values becomes a sentence without the
LLM; the LLM only phrases multi-value narratives, and its text passes `output_ok` first.

Sentences live in the locale resource files (`locales/<locale>.json`, section `answers`,
D-125); this module holds the language-independent logic. Every number is a tool value,
formatted (never computed) with a precision that suits its unit.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from functools import cache
from typing import Any

from vehicle_server import i18n, rider_text
from vehicle_server.chat.numbers import numbers_grounded
from vehicle_server.chat.planner import Plan
from vehicle_server.marks import MARK_KINDS

# Rider-readable unit text and decimals per tool unit.
_UNITS = {"degC": " °C", "V": " V", "km/h": " km/h", "rpm": " rpm", "%": " %", "kPa": " kPa"}
_DECIMALS = {"degC": 1, "V": 2, "km/h": 1, "rpm": 0, "%": 1, "kPa": 1}
# Phrased by the LLM (then filtered); everything else answers from templates. The ride
# summary overview is template-first too: the stored values already make a correct sentence
# (`rider_text.ride_sentence`), while the 1.5B model dropped values and mixed up units.
# T83: a ride comparison is a fact answer too (two signal summaries), so it is template-first.
LLM_FOCUS = frozenset({"symptom", "knowledge"})
# T83: tools whose result is a fact, unit, count or comparison a template says exactly. Template-
# first also when the LLM chose the plan (no focus); the LLM only phrases when the result lacks a
# value the template needs. `get_ride_summary` is not here: without a focus the question may ask
# for any one ride value, so only the router's focus picks the right sentence.
TEMPLATE_TOOLS = frozenset(
    {
        "compute_signal_stats",
        "get_data_card",
        "compare_sessions",
        "get_fault",
        "get_related",
        "list_sessions",
        "list_fault_catalog",
        "query_ride_history",
    }
)
MAX_LLM_TOKENS = 120
# A question about a period (`period.py`): topic -> the stored ride value that adds up over
# rides. The plan's focus is the prefix + the topic, or the prefix + "sessions" for a count.
PERIOD_FOCUS = "period_"
PERIOD_VALUES = {
    "distance": "ride_distance",
    "time": "ride_time",
    "idle": "ride_idle_time",
    "stops": "ride_stop_count",
}
MAX_MARKS_SHOWN = 5
MAX_MARK_NOTE_CHARS = 80
_INTERNAL = re.compile(
    r"\b(?:did|derived|sensor|window|const)\.[A-Za-z]|\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"
    r"|\.gguf\b|(?:^|[\s(])/[\w.-]+/[\w./-]+|\b[A-Za-z]:\\|\d[.,]\d{3,}"
)
_INTERNAL_TOKEN = re.compile(
    r"\b(?:did|derived|sensor|window|const)\.[A-Za-z0-9_]+\b|\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"
)
_UPPER_CATALOG = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
_BARE_FAULT_ID = re.compile(r"^[A-Z]{2,5}-\d{2,4}$")
_STAT_SUFFIXES = ("_min", "_mean", "_max", "_last", "_p05", "_p50", "_p95", "_std")


@cache
def _texts(locale: i18n.Locale) -> dict[str, Any]:
    answers: dict[str, Any] = i18n.load_chat(locale)["answers"]
    return answers


def texts(locale: i18n.Locale) -> dict[str, Any]:
    """The locale's whole `answers` table."""
    return _texts(locale)


def format_number(value: float, unit: str | None, locale: i18n.Locale) -> str:
    """A tool value with its unit, as the other answers write it."""
    return _num(value, unit, locale)


def stat_pieces(
    values: dict[str, tuple[float, str | None]],
    prefix: str,
    parts: tuple[str, ...],
    locale: i18n.Locale,
) -> str | None:
    """`lowest 20 °C, average 82.5 °C, highest 85 °C` for the signal named by `prefix`."""
    return _pieces(values, prefix, parts, locale)


def fixed(key: str, locale: i18n.Locale, **values: Any) -> str:
    """A fixed sentence of the locale's `answers` table."""
    return str(_texts(locale)[key]).format(**values)


def ride_label(iso_date: str, locale: i18n.Locale) -> str:
    """`24 Nov` / `24 Kas` from an ISO date or a timestamp."""
    texts = _texts(locale)
    try:
        month = texts["months"][int(iso_date[5:7]) - 1]
        day = int(iso_date[8:10])
    except (ValueError, IndexError):
        return iso_date[:10]
    return str(texts["date_format"]).format(day=day, month=month)


def with_assumed(answer: str, iso_date: str, locale: i18n.Locale, rides: int = 1) -> str:
    """Names the ride an answer assumed from the conversation state (D-128 item 2) or took from
    the day in the question; `rides` > 1 says that it is the newest of that day."""
    label = ride_label(iso_date, locale)
    if rides > 1:
        return fixed("assumed_newest", locale, date=label, count=rides, answer=answer)
    return fixed("assumed", locale, date=label, answer=answer)


def with_relaxed(answer: str, key: str, iso_date: str, locale: i18n.Locale) -> str:
    """Says that the asked data is missing and which data answered instead (D-128 item 5)."""
    return fixed(key, locale, date=ride_label(iso_date, locale) if iso_date else "", answer=answer)


def _num(value: float, unit: str | None, locale: i18n.Locale) -> str:
    decimals = _DECIMALS.get(unit or "", 2)
    text = i18n.format_decimal(value, decimals, locale, strip=True)
    return text + _UNITS.get(unit or "", f" {unit}" if unit else "")


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def values_by_name(
    node: Any, out: dict[str, tuple[float, str | None]] | None = None
) -> dict[str, tuple[float, str | None]]:
    """Every `{name, value, unit}` entry anywhere in the result, first one per name wins."""
    found: dict[str, tuple[float, str | None]] = {} if out is None else out
    if isinstance(node, dict):
        name, value = node.get("name"), node.get("value")
        if (
            isinstance(name, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and name not in found
        ):
            unit = node.get("unit")
            found[name] = (float(value), unit if isinstance(unit, str) else None)
        for child in node.values():
            values_by_name(child, found)
    elif isinstance(node, list):
        for child in node:
            values_by_name(child, found)
    return found


def _day(session_id: Any) -> str:
    sid = str(session_id)
    return f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}" if len(sid) >= 8 and sid[:8].isdigit() else sid


def _pieces(
    values: dict[str, tuple[float, str | None]],
    prefix: str,
    parts: tuple[str, ...],
    locale: i18n.Locale,
) -> str | None:
    """`lowest 20 °C, average 82.5 °C, highest 85 °C` for the asked parts (all when none)."""
    texts = _texts(locale)
    order = [p for p in ("min", "mean", "max") if not parts or p in parts]
    pieces = []
    for part in order:
        entry = values.get(f"{prefix}_{part}")
        if entry is not None:
            pieces.append(texts[f"stat_{part}"].format(v=_num(entry[0], entry[1], locale)))
    return ", ".join(pieces) or None


def _is_raw_identifier(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return bool(
        _INTERNAL_TOKEN.search(stripped)
        or _UPPER_CATALOG.match(stripped)
        or _BARE_FAULT_ID.match(stripped)
    )


def _lookup_existing_label(identifier: str, locale: i18n.Locale) -> str | None:
    """Resolve an identifier through the existing locale label maps only (no second map)."""
    texts = _texts(locale)
    raw = identifier.strip()
    if not raw:
        return None
    # 1. Existing `rider.inputs` map (keyed by full `did.X` / `sensor.x` / `derived.x`).
    inputs_table = i18n.load(locale)["rider"]["inputs"]
    if isinstance(inputs_table, dict) and raw in inputs_table:
        return str(inputs_table[raw])
    # 2. Strip prefix (did./sensor./derived.) and stat suffix (_min/_max) for topic/rider maps.
    tail = raw.split(".", 1)[-1].lower()
    base = tail
    for suffix in _STAT_SUFFIXES:
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    topic = _topic_of(base)
    if topic in texts["labels"]:
        return str(texts["labels"][topic])
    rider_lbl = rider_text.label(tail, locale) or rider_text.label(base, locale)
    if rider_lbl is not None:
        return rider_lbl
    return None


def _rider_label(
    raw_signal: str | None,
    raw_label: Any,
    focus: str | None,
    locale: i18n.Locale,
) -> str:
    """Rider-readable label from existing maps or MCP's humanised label; generic word fallback."""
    texts = _texts(locale)
    if focus and focus in texts["labels"]:
        return str(texts["labels"][focus])
    if isinstance(raw_signal, str) and raw_signal.strip():
        mapped = _lookup_existing_label(raw_signal, locale)
        if mapped is not None:
            return mapped
    if isinstance(raw_label, str) and not _is_raw_identifier(raw_label):
        return raw_label.strip()
    return str(texts["generic_signal"])


def clean_rider_text(text: str, locale: i18n.Locale) -> str:
    """Replace embedded internal identifiers in rider-facing text via existing maps or generic."""
    fallback = str(_texts(locale)["generic_signal"]).lower()

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        mapped = _lookup_existing_label(token, locale)
        return mapped if mapped is not None else fallback

    return _INTERNAL_TOKEN.sub(_replace, text)


def _labelled_values(
    node: Any, out: list[tuple[str, float, str | None, str | None]] | None = None
) -> list[tuple[str, float, str | None, str | None]]:
    """Every `{name, value, unit, label?}` entry in traversal order (first one per name wins)."""
    found: list[tuple[str, float, str | None, str | None]] = [] if out is None else out
    seen = {item[0] for item in found}
    if isinstance(node, dict):
        name, value = node.get("name"), node.get("value")
        if (
            isinstance(name, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and name not in seen
        ):
            unit = node.get("unit")
            lbl = node.get("label")
            found.append(
                (
                    name,
                    float(value),
                    unit if isinstance(unit, str) else None,
                    lbl if isinstance(lbl, str) else None,
                )
            )
            seen.add(name)
        for child in node.values():
            _labelled_values(child, found)
    elif isinstance(node, list):
        for child in node:
            _labelled_values(child, found)
    return found


def _stats(plan: Plan, result: dict[str, Any], locale: i18n.Locale) -> str | None:
    texts = _texts(locale)
    signal = result.get("signal")
    if not isinstance(signal, str):
        return None
    prefix = signal.split(".", 1)[-1].lower()
    pieces = _pieces(values_by_name(result), prefix, plan.parts, locale)
    label = _rider_label(signal, result.get("label"), plan.focus, locale)
    return texts["stats"].format(label=label, pieces=pieces) if pieces else None


def _card(plan: Plan, result: dict[str, Any], locale: i18n.Locale) -> str | None:
    texts = _texts(locale)
    focus_label = texts["labels"].get(plan.focus or "")
    lines: list[str] = []
    for signal in result.get("signals", [])[:2]:
        if not isinstance(signal, dict) or not isinstance(signal.get("signal"), str):
            continue
        raw_sig = signal["signal"]
        prefix = raw_sig.split(".", 1)[-1].lower()
        pieces = _pieces(values_by_name(signal), prefix, plan.parts, locale)
        if pieces:
            name = (
                str(focus_label)
                if focus_label and not lines
                else _rider_label(raw_sig, signal.get("label"), None, locale)
            )
            lines.append(texts["card"].format(label=name, pieces=pieces))
    return " ".join(lines) or None


def _ride(plan: Plan, result: dict[str, Any], locale: i18n.Locale) -> str | None:
    if plan.focus == "summary":
        values = {name: v[0] for name, v in values_by_name(result).items()}
        return rider_text.ride_sentence(values, locale)
    key = {
        "distance": "ride_distance",
        "time": "ride_time",
        "stops": "ride_stop_count",
        "idle": "ride_idle_time",
        "warmup": "ride_warmup_time",
    }.get(plan.focus or "")
    entry = values_by_name(result).get(key or "")
    if key is None or entry is None:
        return None
    text = rider_text.format_value(key, entry[0], entry[1], locale)
    return str(_texts(locale)[key]).format(value=text)


def period_bounds(start: str, end: str, locale: i18n.Locale) -> dict[str, str]:
    """`1 Dec` and `24 Dec`; with the years when they differ."""
    labels = [ride_label(d, locale) for d in (start, end)]
    if start[:4] != end[:4]:
        labels = [f"{label} {d[:4]}" for label, d in zip(labels, (start, end), strict=True)]
    return {"start": labels[0], "end": labels[1]}


def _period(plan: Plan, result: dict[str, Any], locale: i18n.Locale) -> str | None:
    """The rides of the period and, for a value that adds up, its sum over the rides that
    have it. A sum over some of the rides only says so."""
    count, sessions = result.get("count"), result.get("sessions")
    if not isinstance(count, int) or not isinstance(sessions, list):
        return None
    bounds = period_bounds(
        str(result.get("start_utc"))[:10], str(result.get("end_utc"))[:10], locale
    )
    if count == 0:
        return fixed("period_none", locale, **bounds)
    rides = fixed(
        "period_rides_one" if count == 1 else "period_rides", locale, count=count, **bounds
    )
    focus = (plan.focus or "").removeprefix(PERIOD_FOCUS)
    extreme = {"longest": max, "shortest": min}.get(focus)
    name = PERIOD_VALUES.get(plan.parts[0] if extreme and plan.parts else focus)
    if name is None:
        return f"{rides}."
    found: list[tuple[float, str]] = []  # (value, ride start)
    for session in sessions:
        ride = session.get("ride") if isinstance(session, dict) else None
        value = (ride.get("values") or {}).get(name) if isinstance(ride, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            found.append((float(value), str(session.get("created_utc"))))
    if not found:
        return f"{rides}. {fixed('period_no_value', locale)}"
    if extreme is not None:
        value, start = extreme(found)
        shown = rider_text.format_value(name, value, None, locale)
        date = ride_label(start, locale)
        key = f"period_{focus}"
        return fixed(key, locale, **bounds, date=date, value=shown, known=len(found))
    total = rider_text.format_value(name, sum(value for value, _ in found), None, locale)
    key = "period_total" if len(found) == count else "period_total_some"
    return fixed(
        key, locale, rides=rides, total=total, topic=_period_topic(name, locale), known=len(found)
    )


def _period_topic(name: str, locale: i18n.Locale) -> str:
    label = rider_text.label(name, locale) or name
    return label[:1].lower() + label[1:]


def _compare(plan: Plan, result: dict[str, Any], locale: i18n.Locale) -> str | None:
    texts = _texts(locale)
    values = values_by_name(result)
    sig = str(result.get("signal", "")).split(".", 1)[-1].lower()
    wanted = {
        f"{field}_{side}": values.get(f"{sig}_{field}_{side}")
        for field in ("mean", "max")
        for side in ("a", "b")
    }
    key = "compare"
    if any(wanted[f"max_{side}"] is None for side in ("a", "b")):  # means only (T83)
        wanted = {k: v for k, v in wanted.items() if k.startswith("mean")}
        key = "compare_mean"
    if any(v is None for v in wanted.values()):
        return None
    shown = {k: _num(v[0], v[1], locale) for k, v in wanted.items() if v is not None}
    a, b = result.get("session_a"), result.get("session_b")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    label = _rider_label(
        result.get("signal") if isinstance(result.get("signal"), str) else None,
        result.get("label"),
        plan.focus,
        locale,
    )
    return str(texts[key]).format(
        label=label,
        day_a=_day(a.get("session_id")),
        day_b=_day(b.get("session_id")),
        **shown,
    )


def _topic_of(signal: str) -> str:
    from vehicle_server.chat.router import SIGNAL_TOPICS

    for topic, did in SIGNAL_TOPICS.items():
        if did.lower() == signal:
            return topic
    return signal


def _symptom(result: dict[str, Any], locale: i18n.Locale) -> str | None:
    texts = _texts(locale)
    matched = result.get("matched")
    if not isinstance(matched, list):
        return None
    if not matched:
        return str(texts["symptom_none"])
    data_only = [e for e in matched if isinstance(e, dict) and e.get("kind") == "data_only"]
    matched = [e for e in matched if e not in data_only]
    items = []
    stop = False
    for entry in matched[:3]:
        if isinstance(entry, dict):
            cause = entry.get("root_cause") or entry.get("cause") or entry.get("title")
            fid = str(entry.get("id") or "").strip()
            if isinstance(cause, str) and cause.strip():
                clean_cause = clean_rider_text(cause.strip(), locale)
                items.append(f"{fid} {clean_cause}".strip())
            elif fid:
                items.append(f"{fid} {texts['generic_fault']}")
            stop = stop or entry.get("advise_stop") is True
    data = _data_only_text(data_only, locale)
    if not items:
        return data
    text = str(texts["symptom_found"]).format(items="; ".join(items))
    text = f"{text} {texts['stop']}" if stop else text
    return f"{text} {data}" if data else text


def _data_only_text(entries: list[Any], locale: i18n.Locale) -> str | None:
    """Values only, for entries without a confirmed description: never a cause."""
    pieces: list[str] = []
    for entry in entries:
        for name, value, unit, raw_label in _labelled_values(entry):
            label = _rider_label(name, raw_label, None, locale)
            pieces.append(f"{label} {_num(value, unit, locale)}")
    if not pieces:
        return None
    return fixed("symptom_data", locale, items=", ".join(pieces[:6]))


def _knowledge(result: dict[str, Any], locale: i18n.Locale) -> str:
    """Rider-safe template rendering for `search_knowledge` (no snake_case or bare fault ids)."""
    texts = _texts(locale)
    if result.get("available") is False:
        return str(texts["knowledge_unavailable"])
    hits = result.get("hits")
    if not isinstance(hits, list) or not hits:
        return str(texts["knowledge_none"])
    items: list[str] = []
    for hit in hits[:3]:
        if not isinstance(hit, dict):
            continue
        raw_cit = hit.get("citation")
        raw_title = raw_cit.get("title") if isinstance(raw_cit, dict) else ""
        title_str = raw_title.strip() if isinstance(raw_title, str) else ""
        title = clean_rider_text(title_str, locale) if title_str else ""
        if not title or _BARE_FAULT_ID.match(title) or _UPPER_CATALOG.match(title):
            title = (
                f"{title} ({texts['generic_fault']})"
                if _BARE_FAULT_ID.match(title)
                else str(texts["generic_reference"])
            )
        snippet_text = clean_rider_text(_unwrap_text(hit.get("snippet")).strip(), locale)
        if len(snippet_text) > 120:
            snippet_text = snippet_text[:117].rstrip() + "..."
        items.append(f"{title}: {snippet_text}" if snippet_text else title)
    if not items:
        return str(texts["knowledge_none"])
    return str(texts["knowledge_found"]).format(items="; ".join(items))


MAX_RELATED_GROUPS = 5
MAX_RELATED_NAMES = 3
# Neighbour kinds whose ids are not rider text: only their number is said.
_RELATED_COUNTED = ("alert_rule", "check")


def _related_name(kind: str, ident: str, locale: i18n.Locale) -> str | None:
    """Rider text of one neighbour; None for a kind (or an unlabelled signal) that is counted."""
    if kind in _RELATED_COUNTED:
        return None
    if kind == "signal":
        return _lookup_existing_label(ident, locale)
    return clean_rider_text(ident.replace("_", " ").strip(), locale) or None


def _related_subject(node: Any, locale: i18n.Locale) -> str:
    kind = str(node.get("kind") if isinstance(node, dict) else "")
    ident = str(node.get("id") if isinstance(node, dict) else "")
    name = _related_name(kind, ident, locale)
    return name or str(_texts(locale)["generic_signal"]).lower()


def _plural(table: Any, kind: str, n: int) -> str:
    one, many = table[kind]
    return str(one if n == 1 else many).format(n=n)


def _related(result: dict[str, Any], locale: i18n.Locale) -> str:
    """Neighbours grouped by edge type, as rider text. No source references, and the number of
    entries without a confirmed description (`data_only`) in its fixed sentence, never names."""
    texts = _texts(locale)
    if result.get("available") is False:
        return str(texts["related_unavailable"])
    subject = _related_subject(result.get("node"), locale)
    rows = [r for r in result.get("neighbours") or [] if isinstance(r, dict)]
    rows = [r for r in rows if r.get("status") != "unconfirmed"]
    edges = texts["related_edges"]
    names: dict[str, list[str]] = {}  # group label -> rider names, first seen first
    counted: dict[str, dict[str, int]] = {}  # group label -> kind -> number of items
    for row in rows:
        kind, ident = str(row.get("kind")), str(row.get("id"))
        label = str(edges.get(f"{row.get('edge')}:{row.get('direction')}", edges["other"]))
        names.setdefault(label, [])
        counted.setdefault(label, {})
        name = _related_name(kind, ident, locale)
        if name is None:
            counted[label][kind] = counted[label].get(kind, 0) + 1
        elif name not in names[label]:
            names[label].append(name)
    lines: list[str] = []
    for label in list(names)[:MAX_RELATED_GROUPS]:
        shown = names[label][:MAX_RELATED_NAMES]
        parts = [", ".join(shown)] if shown else []
        if len(names[label]) > len(shown):
            parts.append(str(texts["related_more"]).format(n=len(names[label]) - len(shown)))
        parts += [_plural(texts["related_counted"], k, n) for k, n in counted[label].items()]
        lines.append(str(texts["related_item"]).format(label=label, names="; ".join(parts)))
    hidden = result.get("data_only")
    hidden_n = hidden if isinstance(hidden, int) and not isinstance(hidden, bool) else 0
    if not lines:
        lines = [str(texts["related_none"]).format(subject=subject)]
    else:
        lines.insert(0, str(texts["related_head"]).format(subject=subject))
    if hidden_n > 0:
        lines.append(str(texts["related_data_only"]).format(n=hidden_n))
    return "\n".join(lines)


def _unwrap_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("untrusted_text"), str):
        return str(value["untrusted_text"])
    return ""


def _mark_kind_label(kind: str, mark_kinds: dict[str, Any]) -> str:
    if kind in MARK_KINDS and kind in mark_kinds:
        return str(mark_kinds[kind])
    return str(mark_kinds["unknown"])


def _format_mark_note(raw: Any) -> str | None:
    """The rider's note as plain one-line text: control and format characters (bidi overrides,
    zero-width) dropped, double quotes swapped so the note cannot close its own quotes."""
    text = "".join(
        " " if unicodedata.category(ch) in ("Cc", "Zl", "Zp") else ch
        for ch in _unwrap_text(raw)
        if unicodedata.category(ch) != "Cf"
    ).replace('"', "'")
    clean = " ".join(text.split())
    if not clean:
        return None
    if len(clean) > MAX_MARK_NOTE_CHARS:
        clean = clean[: MAX_MARK_NOTE_CHARS - 3].rstrip() + "..."
    return clean


def one_line(raw: Any) -> str | None:
    """Untrusted outside text (a cited web page title, D-131 item 4) as plain one-line text,
    cleaned exactly like a rider note."""
    return _format_mark_note(raw)


def _mark_kind_counts(
    values: dict[str, tuple[float, str | None]],
    raw_marks: list[Any],
    mark_kinds: dict[str, Any],
    total: int,
) -> str:
    counts: dict[str, int] = {}
    for name, (val, _unit) in values.items():
        if name.startswith("mark_count_"):
            slug = name[len("mark_count_") :]
            bucket = slug if slug in MARK_KINDS else "unknown"
            n = max(0, int(round(val)))
            if n > 0:
                counts[bucket] = counts.get(bucket, 0) + n
    if not counts and len(raw_marks) == total:  # the list is complete, so counting it is exact
        for entry in raw_marks:
            raw_k = _unwrap_text(entry.get("kind")).strip() if isinstance(entry, dict) else ""
            bucket = raw_k if raw_k in MARK_KINDS else "unknown"
            counts[bucket] = counts.get(bucket, 0) + 1
    if sum(counts.values()) < total:  # marks the per-kind numbers do not cover
        counts["unknown"] = counts.get("unknown", 0) + total - sum(counts.values())
    ordered = [k for k in (*MARK_KINDS, "unknown") if counts.get(k, 0) > 0]
    return ", ".join(f"{counts[k]} {mark_kinds[k]}" for k in ordered)


def _format_mark_item(
    entry: Any, texts: dict[str, Any], mark_kinds: dict[str, Any], locale: i18n.Locale
) -> str:
    if not isinstance(entry, dict):
        return f"{texts['marks_no_offset']} — {mark_kinds['unknown']}"
    offset_obj = entry.get("offset")
    if isinstance(offset_obj, dict) and _is_num(offset_obj.get("value")):
        offset_text = rider_text.format_duration(float(offset_obj["value"]), locale)
    else:
        offset_text = str(texts["marks_no_offset"])
    kind_label = _mark_kind_label(_unwrap_text(entry.get("kind")).strip(), mark_kinds)
    note_text = _format_mark_note(entry.get("note"))
    base = f"{offset_text} — {kind_label}"
    return f'{base} ("{note_text}")' if note_text is not None else base


def _marks(result: dict[str, Any], locale: i18n.Locale) -> str:
    """Template-only rendering for `get_ride_marks` (D-133 item 4): never phrased by an LLM."""
    texts = _texts(locale)
    if result.get("available") is False:
        return str(texts["marks_unavailable"])
    mark_kinds: dict[str, Any] = texts["mark_kinds"]
    raw_marks_val = result.get("marks")
    raw_marks: list[Any] = raw_marks_val if isinstance(raw_marks_val, list) else []
    values = values_by_name(result)
    mark_count_entry = values.get("mark_count")
    total = (
        max(0, int(round(mark_count_entry[0]))) if mark_count_entry is not None else len(raw_marks)
    )
    has_warnings = isinstance(result.get("warnings"), list) and len(result["warnings"]) > 0
    if total == 0:
        parts = [str(texts["marks_none"])]
        if has_warnings:
            parts.append(str(texts["marks_warnings"]))
        return " ".join(parts)

    kinds_str = _mark_kind_counts(values, raw_marks, mark_kinds, total)
    listed = [_format_mark_item(e, texts, mark_kinds, locale) for e in raw_marks[:MAX_MARKS_SHOWN]]
    if listed:
        key = "marks_count_one" if total == 1 else "marks_count_many"
        sentences = [str(texts[key]).format(count=total, kinds=kinds_str, items="; ".join(listed))]
    else:
        key = "marks_count_one_bare" if total == 1 else "marks_count_many_bare"
        sentences = [str(texts[key]).format(count=total, kinds=kinds_str)]

    if result.get("truncated") is True:
        sentences.append(str(texts["marks_truncated"]))
    elif len(raw_marks) > MAX_MARKS_SHOWN:
        sentences.append(str(texts["marks_more"]).format(shown=MAX_MARKS_SHOWN))
    if has_warnings:
        sentences.append(str(texts["marks_warnings"]))
    return " ".join(sentences)


def _fault_entry(result: dict[str, Any], locale: i18n.Locale) -> str | None:
    entry = result.get("entry")
    if not isinstance(entry, dict):
        return None
    texts = _texts(locale)
    raw_cause = entry.get("root_cause")
    cause = (
        clean_rider_text(raw_cause.strip(), locale)
        if isinstance(raw_cause, str) and raw_cause.strip()
        else str(texts["generic_fault"])
    )
    fid = str(entry.get("id") or "").strip()
    text = str(texts["fault"]).format(id=fid, root_cause=cause) if fid else cause
    return f"{text} {texts['stop']}" if entry.get("advise_stop") is True else text


def _explain(result: dict[str, Any], locale: i18n.Locale) -> str:
    from vehicle_server.chat import explain  # lazy: explain imports this module

    return explain.render(result, locale)


def render(plan: Plan, result: Any, locale: i18n.Locale) -> str | None:
    """The template answer, None when the result lacks what the template needs."""
    if plan.tool == "get_ride_marks":
        if not isinstance(result, dict):
            return str(_texts(locale)["marks_unavailable"])
        return _marks(result, locale)
    if not isinstance(result, dict):
        return None
    texts = _texts(locale)
    tool = plan.tool
    if tool == "explain_context":
        return _explain(result, locale)
    planned = {
        "compute_signal_stats": _stats,
        "get_data_card": _card,
        "get_ride_summary": _ride,
        "compare_sessions": _compare,
    }
    if tool in planned:
        return planned[tool](plan, result, locale)
    if tool == "check_symptom":
        return _symptom(result, locale)
    if tool == "search_knowledge":
        return _knowledge(result, locale)
    if tool == "query_ride_history" and (plan.focus or "").startswith(PERIOD_FOCUS):
        return _period(plan, result, locale)
    if tool == "query_ride_history" and _is_num(result.get("count")):
        return str(texts["history"]).format(
            count=result["count"],
            start=str(result.get("start_utc", ""))[:10],
            end=str(result.get("end_utc", ""))[:10],
        )
    if tool == "list_sessions" and isinstance(result.get("total"), int):
        return str(texts["sessions"]).format(total=result["total"])
    if tool == "list_fault_catalog" and isinstance(result.get("count"), int):
        return (
            None
            if result.get("available") is False
            else str(texts["faults"]).format(count=result["count"])
        )
    if tool == "get_fault":
        return _fault_entry(result, locale)
    if tool == "get_related":
        return _related(result, locale)
    return None


def uses_llm(plan: Plan, result: Any = None) -> bool:
    """LLM phrasing for narratives and for plans the LLM chose itself. A symptom check that
    matched nothing is a fixed sentence; ride marks are always template-only."""
    if plan.tool == "get_ride_marks":
        return False
    if plan.tool == "search_knowledge":  # nothing cited: the fixed "nothing found" sentence
        hits = result.get("hits") if isinstance(result, dict) else None
        return isinstance(hits, list) and bool(hits)
    if plan.tool in TEMPLATE_TOOLS and plan.focus in (None, "compare"):
        return render(plan, result, "en") is None  # locale-independent: None = values missing
    if plan.focus == "symptom":
        matched = result.get("matched") if isinstance(result, dict) else None
        return isinstance(matched, list) and any(
            not (isinstance(e, dict) and e.get("kind") == "data_only") for e in matched
        )
    return plan.focus in LLM_FOCUS or plan.focus is None


def _flag_true(node: Any, key: str) -> bool:
    if isinstance(node, dict):
        return node.get(key) is True or any(_flag_true(v, key) for v in node.values())
    if isinstance(node, list):
        return any(_flag_true(v, key) for v in node)
    return False


def advises_stop(result: Any) -> bool:
    """True when a tool result carries `advise_stop` anywhere: the one case where the stop
    instruction (`answers.stop` in the chat locale) is sanctioned."""
    return _flag_true(result, "advise_stop")


def general_ok(text: str, locale: i18n.Locale) -> bool:
    """Output check of a general-knowledge answer (D-149): no result exists to ground numbers
    in, so only internal identifiers and reassurance that riding on is safe are refused."""
    if _INTERNAL.search(text):
        return False
    return not any(
        re.search(pattern, text, re.IGNORECASE) for pattern in _texts(locale)["advice_reassure"]
    )


def output_ok(text: str, result: Any, locale: i18n.Locale, cited: Sequence[str] = ()) -> bool:
    """False for an LLM answer with an internal identifier, a path, excess decimals, a number
    outside the result, advice the result does not carry (`advise_stop` for stopping), or any
    reassurance that riding on is safe (`advice_reassure`): no tool result ever sanctions that,
    so such text always falls back to the template, which keeps the catalog's stop advice.

    `cited`: the returned text of cited web sources (D-131 item 4), a second source of numbers
    only; advice is still sanctioned by the result alone."""
    if _INTERNAL.search(text) or not numbers_grounded(text, result, locale, cited):
        return False
    texts = _texts(locale)
    flat = json.dumps(result, ensure_ascii=False, default=str).lower()
    advised_stop = advises_stop(result)
    for pattern in texts["advice_stop"]:
        if re.search(pattern, text, re.IGNORECASE) and not advised_stop:
            return False
    for pattern in texts["advice_reassure"]:
        if re.search(pattern, text, re.IGNORECASE):
            return False
    for pattern in texts["advice_words"]:
        for found in re.finditer(pattern, text, re.IGNORECASE):
            if found.group(0).lower() not in flat:
                return False
    return True
