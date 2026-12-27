"""Explain mode, server side (D-131, T57): the `explain_context` result as a short interpretation.

Three pure pieces around one vehicle-mcp result:

- `render`: the fixed template explanation (at most 3 sentences) used with the small local
  model (D-131 item 3, D-137), also the fallback of the LLM path. Every number is a value of
  the result, formatted and never computed; labels come from the locale tables.
- `compact`: the payload the LLM sees, trimmed to a token budget (oldest and least relevant
  parts first, deterministic) and without any rider-written text.
- `prose_allowed`: the capability rule, free prose only for a model that is big enough.

Sentence order of the template: reading and history, ride conditions and references, possible
causes, the stop instruction (only when the result carries `advise_stop`). When all four
exist the conditions sentence is dropped, so the stop instruction is never the one that goes.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from vehicle_server import i18n, rider_text
from vehicle_server.chat import answers
from vehicle_server.chat.budget import estimate_tokens
from vehicle_server.chat.models import ModelUsed

MAX_SENTENCES = 3
MAX_CONDITIONS = 4
MAX_CAUSES = 3
MAX_REFERENCES = 2
LLM_TOKENS = 500  # D-131 item 3: the context sent to the LLM
DEFAULT_PROSE_MIN_B = 4.0  # D-131 item 3: free prose needs a >= 4B model or a cloud provider
LOCAL_PROVIDER = "local"
UNTRUSTED_KEY = "untrusted_text"

# topics `explain_context` understands (vehicle-mcp matching.TOPICS); routes map onto them
EXPLAIN_TOPICS = (
    "coolant",
    "battery",
    "rpm",
    "speed",
    "throttle",
    "fuel",
    "gears",
    "stops",
    "idle",
    "ride",
)
# router / state focus -> explain topic word, for the foci that are not a topic themselves
FOCUS_TOPIC = {"warmup": "coolant", "distance": "ride", "time": "ride"}

_SIZE = re.compile(r"(?<![a-z0-9.])(?:\d+x)?(\d+(?:\.\d+)?)b(?![a-z0-9])")
_SERIES_STATS = ("mean", "max")
_MEASURE_ORDER = ("max", "min", "mean")


def topic_for(focus: str | None) -> str | None:
    """The explain topic word for a router focus or a conversation topic, None when none."""
    if focus is None:
        return None
    topic = FOCUS_TOPIC.get(focus, focus)
    return topic if topic in EXPLAIN_TOPICS else None


# -- capability rule ---------------------------------------------------------------------------


def model_size_b(model: str | None) -> float | None:
    """Billions of parameters read from a model id (`qwen2.5-1.5b-instruct` -> 1.5), else None."""
    if not model:
        return None
    found = _SIZE.search(model.lower())
    return float(found.group(1)) if found else None


def prose_allowed(ref: ModelUsed, min_b: float = DEFAULT_PROSE_MIN_B) -> bool:
    """True when the provider may write the explanation as free prose.

    A model id that names its size decides by that size (`min_b` billion parameters or more).
    Without a size in the id the provider kind decides: the local llama-server is small until
    proven otherwise (D-137), every other provider is a cloud provider.
    """
    size = model_size_b(ref.model)
    if size is not None:
        return size >= min_b
    return ref.provider_id != LOCAL_PROVIDER


# -- shared reading of the result --------------------------------------------------------------


def _dict(node: Any) -> dict[str, Any]:
    return node if isinstance(node, dict) else {}


def _list(node: Any) -> list[Any]:
    return node if isinstance(node, list) else []


def _slug(signal: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", signal.rsplit(".", 1)[-1].lower()).strip("_")


def _number(node: Any) -> float | None:
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        return None
    return float(node)


def _unit(node: dict[str, Any]) -> str | None:
    unit = node.get("unit")
    return unit if isinstance(unit, str) else None


def _history_measure(result: dict[str, Any]) -> dict[str, Any] | None:
    """The comparison of the measure the data points at: the lowest when only a downward
    direction shows, else the highest, then whichever exists."""
    rows = {
        row.get("measure"): row
        for row in _list(_dict(result.get("history")).get("comparison"))
        if isinstance(row, dict)
    }
    shown = result.get("directions_shown")
    wanted = ["min"] if isinstance(shown, dict) and set(shown) == {"down"} else []
    for measure in (*wanted, *_MEASURE_ORDER):
        if measure in rows:
            return rows[measure]
    return None


def _plain_text(value: Any) -> str | None:
    """A catalog text; rider-written (untrusted) text only as a quoted one-line note."""
    if isinstance(value, dict) and UNTRUSTED_KEY in value:
        note = answers._format_mark_note(value)  # noqa: SLF001
        return f'"{note}"' if note else None
    return value.strip() or None if isinstance(value, str) else None


# -- template ----------------------------------------------------------------------------------


def _label(result: dict[str, Any], locale: i18n.Locale) -> str | None:
    topics = _dict(answers.texts(locale)["explain_topics"])
    topic = result.get("topic")
    if isinstance(topic, str) and topic in topics:
        return str(topics[topic])
    label = result.get("label")
    if isinstance(label, str) and label.strip() and not answers._INTERNAL.search(label):  # noqa: SLF001
        return label.strip().capitalize()
    return None


def reading_text(result: dict[str, Any], locale: i18n.Locale) -> str | None:
    """`Coolant temperature: lowest 30 °C, average 88.5 °C, highest 118 °C`: the reading's
    label, values and units only (no history, conditions or identifiers), None when unusable."""
    signal = result.get("signal")
    label = _label(result, locale)
    if not isinstance(signal, str) or label is None:
        return None
    pieces = answers.stat_pieces(
        answers.values_by_name(_dict(result.get("reading"))), _slug(signal), (), locale
    )
    if pieces is None:
        return None
    return str(answers.texts(locale)["explain_reading"]).format(label=label, pieces=pieces)


def _reading_sentence(result: dict[str, Any], locale: i18n.Locale) -> str | None:
    texts = answers.texts(locale)
    text = reading_text(result, locale)
    if text is None:
        return None
    comparison = _history_measure(result)
    if comparison is None:
        return f"{text}; {texts['explain_no_history']}"
    low, high = _dict(comparison.get("previous_min")), _dict(comparison.get("previous_max"))
    rank, total = _number(comparison.get("rank")), _number(comparison.get("of"))
    lo, hi = _number(low.get("value")), _number(high.get("value"))
    position = comparison.get("outside_previous_range")
    if (
        rank is None
        or total is None
        or lo is None
        or hi is None
        or position not in _dict(texts["explain_position"])
    ):
        return f"{text}; {texts['explain_no_history']}"
    measure = _dict(texts["explain_measure"]).get(str(comparison.get("measure")))
    if measure is None:
        return text
    history = str(texts["explain_history"]).format(
        measure=measure,
        rank=int(rank),
        of=int(total),
        position=_dict(texts["explain_position"])[position],
        low=answers.format_number(lo, _unit(low), locale),
        high=answers.format_number(hi, _unit(high), locale),
    )
    return f"{text}; {history}"


def _condition(
    item: Any, labels: dict[str, Any], texts: dict[str, Any], locale: i18n.Locale
) -> str | None:
    """`stops 3`, `average speed 45 km/h`: only items with a locale label, never a raw name."""
    entry = _dict(item)
    name, value = entry.get("name"), _number(entry.get("value"))
    if not isinstance(name, str) or value is None:
        return None
    unit = _unit(entry)
    if name in labels:
        text = rider_text.format_value(name, value, unit, locale)
        return str(texts["explain_cond_item"]).format(label=labels[name], v=text)
    for stat in _SERIES_STATS:
        base = name.removesuffix(f"_{stat}")
        if base != name and base in labels:
            text = answers.format_number(value, unit, locale)
            return str(texts[f"explain_cond_{stat}"]).format(label=labels[base], v=text)
    return None


def _status(raw: Any, texts: dict[str, Any]) -> str | None:
    if not isinstance(raw, str):
        return None
    table = _dict(texts["explain_status"])
    return str(table[raw.upper()]) if raw.upper() in table else None


def _reference(item: Any, locale: i18n.Locale) -> str | None:
    """`fan on 98 to 104 °C (to be confirmed; source: ...)`: a referenced range or value with its
    status and source label, when the server gives them (D-131 item 2)."""
    texts = answers.texts(locale)
    entry = _dict(item)
    label = entry.get("label") or entry.get("name")
    if not isinstance(label, str) or answers._INTERNAL.search(label):  # noqa: SLF001
        return None
    unit = _unit(entry)
    low, high, value = (_number(entry.get(k)) for k in ("low", "high", "value"))
    label = label.strip()
    if low is not None and high is not None:
        base = str(texts["explain_ref_range"]).format(
            label=label,
            low=answers.format_number(low, unit, locale),
            high=answers.format_number(high, unit, locale),
        )
    elif value is not None:
        base = str(texts["explain_ref_value"]).format(
            label=label, value=answers.format_number(value, unit, locale)
        )
    else:
        return None
    details = []
    status = _status(entry.get("status"), texts)
    if status:
        details.append(status)
    source = entry.get("source")
    if isinstance(source, str) and source.strip() and not answers._INTERNAL.search(source):  # noqa: SLF001
        details.append(str(texts["explain_ref_source"]).format(source=source.strip()))
    return (
        str(texts["explain_ref_detail"]).format(base=base, detail="; ".join(details))
        if details
        else base
    )


def _context_sentence(result: dict[str, Any], locale: i18n.Locale) -> str | None:
    texts = answers.texts(locale)
    labels = _dict(texts["explain_labels"])
    parts = []
    refs = [r for r in (_reference(i, locale) for i in _list(result.get("references"))) if r]
    if refs:
        parts.append(str(texts["explain_refs"]).format(items="; ".join(refs[:MAX_REFERENCES])))
    conds = [
        c
        for c in (_condition(i, labels, texts, locale) for i in _list(result.get("conditions")))
        if c
    ]
    if conds:
        parts.append(str(texts["explain_conds"]).format(items=", ".join(conds[:MAX_CONDITIONS])))
    if not parts:
        return None
    text = "; ".join(parts)
    return text[0].upper() + text[1:]


def _causes_sentence(result: dict[str, Any], locale: i18n.Locale) -> str | None:
    causes: list[str] = []
    for entry in _list(result.get("catalog")):
        item = _dict(entry)
        if item.get("kind") == "data_only":  # unconfirmed entries stay data, never wording (D-127)
            continue
        cause = _plain_text(item.get("root_cause"))
        if cause:
            cause = answers.clean_rider_text(cause, locale)
        if cause and cause not in causes:
            causes.append(cause)
    if not causes:
        return None
    return str(answers.texts(locale)["explain_causes"]).format(items="; ".join(causes[:MAX_CAUSES]))


def render(result: dict[str, Any], locale: i18n.Locale) -> str:
    """The template explanation: at most 3 sentences, every number from the result.

    Never says riding on is safe and carries the stop instruction when any catalog entry has
    `advise_stop`. A result without a usable reading is the fixed "nothing to explain" reply.
    """
    if result.get("available") is False:
        return answers.fixed("explain_unavailable", locale)
    reading = _reading_sentence(result, locale)
    if reading is None:
        return answers.fixed("explain_unavailable", locale)
    context = _context_sentence(result, locale)
    causes = _causes_sentence(result, locale)
    stop = answers.fixed("stop", locale) if answers.advises_stop(result) else None
    # drop order when over the limit: the conditions go first, then the causes, never the stop
    slots: list[tuple[str, str | None]] = [
        ("reading", f"{reading}."),
        ("context", f"{context}." if context else None),
        ("causes", causes),
        ("stop", stop),
    ]
    present = [(name, text) for name, text in slots if text]
    for drop in ("context", "causes"):
        if len(present) > MAX_SENTENCES:
            present = [(n, t) for n, t in present if n != drop]
    return " ".join(text for _, text in present)


# -- compact payload for the LLM ---------------------------------------------------------------


def _quantity(item: Any) -> dict[str, Any] | None:
    """`{value, unit}` of a labelled quantity (the name becomes the key of its map)."""
    entry = _dict(item)
    if _number(entry.get("value")) is None:
        return None
    out: dict[str, Any] = {"value": entry["value"]}
    if _unit(entry):
        out["unit"] = _unit(entry)
    return out


def _quantities(items: Any) -> dict[str, dict[str, Any]]:
    """`{name: {value, unit}}` in the result's order (a first name wins)."""
    out: dict[str, dict[str, Any]] = {}
    for item in _list(items):
        name, quantity = _dict(item).get("name"), _quantity(item)
        if isinstance(name, str) and quantity is not None and name not in out:
            out[name] = quantity
    return out


def _comparison(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "measure": row.get("measure"),
        "rank": row.get("rank"),
        "of": row.get("of"),
    }
    for key in ("this_ride", "previous_min", "previous_median", "previous_max"):
        quantity = _quantity(row.get(key))
        if quantity:
            out[key] = quantity
    if isinstance(row.get("outside_previous_range"), str):
        out["outside_previous_range"] = row["outside_previous_range"]
    return out


def _catalog(items: list[Any], with_text: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in items:
        item = _dict(entry)
        if item.get("kind") == "data_only":
            continue
        cause = item.get("root_cause")
        if not isinstance(cause, str):  # rider-written text never reaches the LLM
            continue
        row: dict[str, Any] = {"root_cause": cause}
        if _number(item.get("severity")) is not None:
            row["severity"] = item["severity"]
        if item.get("advise_stop") is True:
            row["advise_stop"] = True
        for key in ("action",) if with_text else ():
            if isinstance(item.get(key), str):
                row[key] = item[key]
        out.append(row)
    return out


def _base(result: dict[str, Any]) -> dict[str, Any]:
    reading = _dict(result.get("reading"))
    bands = [
        {"from": b.get("from"), "to": b.get("to"), "share": _quantity(_dict(b).get("share"))}
        for b in _list(reading.get("time_in_bands"))
        if isinstance(b, dict)
    ]
    comparisons = [
        _comparison(row)
        for row in _list(_dict(result.get("history")).get("comparison"))
        if isinstance(row, dict)
    ]
    out: dict[str, Any] = {"kind": "explain_context", "topic": result.get("topic")}
    if answers.advises_stop(result):
        out["advise_stop"] = True  # first, so that a final clip never removes it
    out["reading"] = {
        "values": _quantities(reading.get("values")),
        "trend": reading.get("trend"),
        "time_in_bands": [b for b in bands if b["share"]],
    }
    out["history"] = {"count": _dict(result.get("history")).get("count"), "comparison": comparisons}
    out["references"] = [
        {
            k: v
            for k, v in _dict(r).items()
            if k in ("label", "unit", "low", "high", "value", "status", "source")
        }
        for r in _list(result.get("references"))
        if isinstance(r, dict)
    ]
    out["catalog"] = _catalog(_list(result.get("catalog")), True)
    out["conditions"] = _quantities(result.get("conditions"))
    shown = result.get("directions_shown")
    if isinstance(shown, dict) and shown:
        out["directions_shown"] = sorted(shown)
    return out


def _cut_conditions(count: int) -> Callable[[dict[str, Any]], None]:
    return lambda doc: doc.__setitem__("conditions", dict(list(doc["conditions"].items())[:count]))


def _cut_catalog(count: int) -> Callable[[dict[str, Any]], None]:
    return lambda doc: doc.__setitem__("catalog", doc["catalog"][:count])


def _drop_bands(doc: dict[str, Any]) -> None:
    doc["reading"]["time_in_bands"] = []


def _one_measure(doc: dict[str, Any]) -> None:
    rows = doc["history"]["comparison"]
    doc["history"]["comparison"] = sorted(
        rows,
        key=lambda r: (
            _MEASURE_ORDER.index(r["measure"]) if r.get("measure") in _MEASURE_ORDER else 9
        ),
    )[:1]


def _drop_action(doc: dict[str, Any]) -> None:
    for row in doc["catalog"]:
        row.pop("action", None)


def _drop_median(doc: dict[str, Any]) -> None:
    for row in doc["history"]["comparison"]:
        row.pop("previous_median", None)


def _drop_directions(doc: dict[str, Any]) -> None:
    doc.pop("directions_shown", None)


def _drop_references(doc: dict[str, Any]) -> None:
    doc["references"] = []


# least relevant first; the reading, the stop flag and the first cause are never cut
_TRIM_STEPS: tuple[Callable[[dict[str, Any]], None], ...] = (
    _drop_bands,
    _cut_conditions(6),
    _drop_action,
    _cut_conditions(4),
    _one_measure,
    _cut_catalog(2),
    _cut_conditions(2),
    _drop_median,
    _drop_directions,
    _cut_conditions(0),
    _cut_catalog(1),
    _drop_references,
)


def compact(
    result: dict[str, Any],
    measure: Callable[[dict[str, Any]], int],
    max_tokens: int = LLM_TOKENS,
) -> dict[str, Any]:
    """The `explain_context` payload for the LLM: only values and catalog causes, no ids, ride
    list or rider-written text, trimmed step by step until `measure(doc)` fits `max_tokens`.

    `measure` is the token estimate of the text the prompt will carry (the caller's
    formatter), so the budget holds for exactly what is sent.
    """
    doc = _base(result)
    for step in _TRIM_STEPS:
        if measure(doc) <= max_tokens:
            break
        step(doc)
    return doc


def estimate(doc: dict[str, Any], format_result: Callable[[Any], str]) -> int:
    return estimate_tokens(format_result(doc))


def reassures(text: str, locale: i18n.Locale) -> bool:
    """True for LLM text that says or implies riding on is fine (D-131 item 3: never)."""
    patterns = answers.texts(locale)["explain_never"]
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def with_stop(text: str, result: Any, locale: i18n.Locale) -> str:
    """LLM text plus the fixed stop instruction when the result advises stopping: the prompt
    asks for it, but a small model can leave it out."""
    stop = answers.fixed("stop", locale)
    if answers.advises_stop(result) and stop not in text:
        return f"{text} {stop}"
    return text
