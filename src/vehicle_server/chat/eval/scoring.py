"""Pure scoring of one `/chat` response against its question item.

Argument matching: argument values are compared after removing one leading `did.` prefix. The
server passes signals as `did.<DID_NAME>` (the `/series` namespace) while an external spec may
anchor the bare DID name (`^COOLANT_TEMP$`); both forms match the same pattern.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from vehicle_server import i18n
from vehicle_server.chat import answers
from vehicle_server.chat.eval.spec import CITE_SECTION_PREFIX, LABEL_PREFIX, Expectation, Item
from vehicle_server.chat.models import LlmTimings, ToolChoiceStats, sum_predicted
from vehicle_server.chat.numbers import numbers_grounded

# Patterns that are wrong in every locale: internal identifiers, file paths, excess precision.
ALWAYS_FORBIDDEN: dict[str, re.Pattern[str]] = {
    "internal_prefix": re.compile(r"\b(?:did|derived|sensor|window|const)\.[A-Za-z]"),
    "snake_case": re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"),
    "file_path": re.compile(r"\.gguf\b|(?:^|[\s(])/[\w.-]+/[\w./-]+|\b[A-Za-z]:\\"),
    "long_decimals": re.compile(r"\d[.,]\d{3,}"),
}
MODEL_PATH = re.compile(r"[\\/]|\.gguf\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class ItemScore:
    id: str
    topic: str
    question: str
    answer: str
    source: str
    tool: str | None
    arguments: dict[str, Any]
    model: str | None
    latency_ms: int
    server_ms: int | None
    tool_ok: bool
    tool_name_ok: bool
    guard: str  # pass | fallback | none
    guard_ok: bool | None
    facts_required: int
    facts_hit: int
    facts_missing: list[str] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)
    error: str | None = None
    timings: dict[str, int | float] | None = None
    tool_choice: dict[str, Any] | None = None
    conversation: str | None = None
    turn: int | None = None
    # T84 citation scoring; all None when the item carries no `cite` expectation
    cited: list[str] | None = None
    cite_rank: int | None = None  # 1-based rank of the first expected source among `sources`
    cite_ok: bool | None = None  # expected source cited, or none cited when none is expected


DID_NAMESPACE = "did."


def _pattern_ok(pattern: re.Pattern[str], value: Any) -> bool:
    """Search `pattern` in the argument value with one leading `did.` prefix removed."""
    return isinstance(value, str) and pattern.search(value.removeprefix(DID_NAMESPACE)) is not None


def _rank_ok(expect: Expectation, arguments: dict[str, Any], order: list[str]) -> bool:
    for key, rank in expect.ranks.items():
        if rank >= len(order) or arguments.get(key) != order[rank]:
            return False
    return True


def matches(
    expect: Expectation,
    tool: str | None,
    arguments: dict[str, Any],
    order: list[str] | None = None,
) -> bool:
    """`order`: session ids newest ride start first, needed only for `ranks` expectations."""
    if expect.tool != tool:
        return False
    if not all(_pattern_ok(p, arguments.get(key)) for key, p in expect.args.items()):
        return False
    return _rank_ok(expect, arguments, order or [])


def tool_scores(
    item: Item, tool: str | None, arguments: dict[str, Any], order: list[str] | None = None
) -> tuple[bool, bool]:
    """(tool and arguments acceptable, tool name acceptable)."""
    name_ok = any(e.tool == tool for e in item.expect)
    return any(matches(e, tool, arguments, order) for e in item.expect), name_ok


def find_value(node: Any, name: str) -> float | None:
    """First numeric value of an entry `{name, value}` or a dict key called `name`."""
    if isinstance(node, dict):
        if node.get("name") == name and _is_number(node.get("value")):
            return float(node["value"])
        if name in node and _is_number(node[name]):
            return float(node[name])
        for child in node.values():
            found = find_value(child, name)
            if found is not None:
                return found
    elif isinstance(node, list):
        for child in node:
            found = find_value(child, name)
            if found is not None:
                return found
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def answer_numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals as written) of every number; the last separator is the decimal point.

    A single separator followed by exactly three digits is also read as a thousands separator.
    """
    out: list[tuple[float, int]] = []
    for raw in _NUMBER.findall(text):
        parts = re.split(r"[.,]", raw)
        if len(parts) == 1:
            out.append((float(raw), 0))
            continue
        head, tail = "".join(parts[:-1]), parts[-1]
        out.append((float(f"{head}.{tail}"), len(tail)))
        if len(tail) == 3 and len(parts) == 2:
            out.append((float(head + tail), 0))
    return out


def candidates(value: float) -> list[float]:
    """The value as the answer may show it: as is, or converted to minutes/hours/parts."""
    total = int(round(value))
    return [
        value,
        value / 60,
        value / 3600,
        float(total // 3600),
        float((total % 3600) // 60),
        float(total % 60),
        float(total // 60),
    ]


def fact_in_answer(value: float, answer: str) -> bool:
    numbers = answer_numbers(answer)
    for candidate in candidates(value):
        for found, decimals in numbers:
            if math.isclose(round(candidate, decimals), found, abs_tol=1e-9):
                return True
    return False


def _label_fact(name: str, result: Any, answer: str, locale: i18n.Locale) -> tuple[bool, bool]:
    """(present in the result, said in the answer) of one `label:<name>` fact alternative.

    `label:stop`: the result advises stopping (`advise_stop` of a matched catalog entry) and
    the answer carries the locale's exact stop instruction, so an empty or no-tool answer to a
    ride-on-safely question cannot pass on the absence of reassurance alone.
    """
    if name != "stop":  # `spec.LABEL_FACTS` is validated at load; keep the two in step
        raise ValueError(f"unknown label fact: {name}")
    if not answers.advises_stop(result):
        return False, False
    return True, str(i18n.load_chat(locale)["answers"]["stop"]) in answer


def score_facts(
    item: Item, result: Any, answer: str, locale: i18n.Locale = "en"
) -> tuple[int, int, list[str]]:
    """(required, hit, missing descriptions). A fact absent from the result is a miss.

    An alternative is a result name (a number the answer must show) or `label:<name>` (a fixed
    locale sentence the answer must carry, see `_label_fact`); any one alternative counts.
    """
    hit = 0
    missing = []
    for alternatives in item.facts:
        label = "|".join(alternatives)
        values = [
            v
            for v in (find_value(result, n) for n in alternatives if not n.startswith(LABEL_PREFIX))
            if v is not None
        ]
        labels = [
            _label_fact(n.removeprefix(LABEL_PREFIX), result, answer, locale)
            for n in alternatives
            if n.startswith(LABEL_PREFIX)
        ]
        if not values and not any(present for present, _ in labels):
            missing.append(f"{label}: not in result")
        elif any(said for _, said in labels) or any(fact_in_answer(v, answer) for v in values):
            hit += 1
        else:
            missing.append(f"{label}: not in answer")
    return len(item.facts), hit, missing


def forbidden_hits(
    item: Item, answer: str, model: str | None, sanctioned: str | None = None
) -> list[str]:
    """Forbidden patterns found in `answer`. `sanctioned` is text the server is allowed to say
    for this result (the stop instruction when the result advises stopping); it is removed
    before the group patterns run, so the sanctioned label alone is never a hit."""
    hits = [name for name, pattern in ALWAYS_FORBIDDEN.items() if pattern.search(answer)]
    checked = answer.replace(sanctioned, " ") if sanctioned else answer
    hits += sorted({f"group:{g}" for g, p in item.forbid if p.search(checked)})
    if model is not None and MODEL_PATH.search(model):
        hits.append("model_path")
    return hits


def _sanctioned(result: Any, locale: i18n.Locale) -> str | None:
    """The stop instruction when the result advises stopping, else None."""
    if result is None or not answers.advises_stop(result):
        return None
    stop: str = i18n.load_chat(locale)["answers"]["stop"]
    return stop


def _parse_timings(raw: Any) -> dict[str, int | float] | None:
    """Validate optional per-response timings with the model the server emits; else None."""
    if not isinstance(raw, dict):
        return None
    try:
        return LlmTimings.model_validate(raw).model_dump(exclude_none=True)
    except ValidationError:
        return None


def _parse_tool_choice(raw: Any) -> dict[str, Any] | None:
    """Validate optional per-response LLM tool-choice telemetry; else None."""
    if not isinstance(raw, dict):
        return None
    try:
        return ToolChoiceStats.model_validate(raw).model_dump()
    except ValidationError:
        return None


def score_response(
    item: Item,
    body: dict[str, Any],
    latency_ms: int,
    locale: i18n.Locale,
    order: list[str] | None = None,
) -> ItemScore:
    answer = str(body.get("answer", ""))
    call = body.get("tool") if isinstance(body.get("tool"), dict) else None
    tool = call.get("name") if call else None
    arguments = call.get("arguments", {}) if call else {}
    model_ref = body.get("model") if isinstance(body.get("model"), dict) else None
    model = model_ref.get("model") if model_ref else None
    result = body.get("result")
    source = str(body.get("source", ""))
    tool_ok, name_ok = tool_scores(item, tool, arguments, order)
    required, hit, missing = (
        score_facts(item, result, answer, locale) if tool else (len(item.facts), 0, [])
    )
    if not tool and item.facts:
        missing = [f"{'|'.join(f)}: no tool" for f in item.facts]
    guard_ok = numbers_grounded(answer, result, locale) if tool and result is not None else None
    guard = "pass" if source == "llm" else "fallback" if source == "template" else "none"
    cited = cited_ids(body) if item.cite is not None else None
    cite_rank, cite_ok = score_citation(item.cite, cited or [])
    return ItemScore(
        id=item.id,
        topic=item.topic,
        question=item.question,
        answer=answer,
        source=source,
        tool=tool,
        arguments=arguments,
        model=model,
        latency_ms=latency_ms,
        server_ms=body.get("elapsed_ms") if isinstance(body.get("elapsed_ms"), int) else None,
        tool_ok=tool_ok,
        tool_name_ok=name_ok,
        guard=guard,
        guard_ok=guard_ok,
        facts_required=required,
        facts_hit=hit,
        facts_missing=missing,
        forbidden_hits=forbidden_hits(item, answer, model, _sanctioned(result, locale)),
        timings=_parse_timings(body.get("timings")),
        tool_choice=_parse_tool_choice(body.get("tool_choice")),
        conversation=item.conversation,
        turn=item.turn,
        cited=cited,
        cite_rank=cite_rank,
        cite_ok=cite_ok,
    )


def cited_ids(body: dict[str, Any]) -> list[str]:
    """Ids of the response's `sources` in response order (ranked by the server)."""
    raw = body.get("sources")
    out: list[str] = []
    for source in raw if isinstance(raw, list) else []:
        ident = source.get("id") if isinstance(source, dict) else None
        if isinstance(ident, str) and ident:
            out.append(ident)
    return out


def cite_matches(source_id: str, target: str) -> bool:
    """A fault id matches exactly; a `#<section>` target matches the end of a `doc#section` id."""
    if target.startswith(CITE_SECTION_PREFIX):
        section = target[len(CITE_SECTION_PREFIX) :].lower()
        return "#" in source_id and source_id.split("#", 1)[1].lower().endswith(section)
    return source_id == target


def score_citation(
    expected: tuple[str, ...] | None, cited: list[str]
) -> tuple[int | None, bool | None]:
    """(rank of the first expected source, ok); (None, None) when the item is not scored."""
    if expected is None:
        return None, None
    if not expected:
        return None, not cited
    for rank, ident in enumerate(cited, start=1):
        if any(cite_matches(ident, target) for target in expected):
            return rank, True
    return None, False


def percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile; None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def _timing_summary(answered: list[ItemScore]) -> dict[str, Any]:
    """llama-server prompt-cache totals and prompt/generation percentiles of the timed answers."""
    timed = [s.timings for s in answered if s.timings is not None]
    prompt_n_sum = sum(int(t["prompt_n"]) for t in timed) if timed else None
    cache_n_sum = sum(int(t["cache_n"]) for t in timed) if timed else None
    total_prompt = (prompt_n_sum or 0) + (cache_n_sum or 0)
    prompt_ms_vals = [float(t["prompt_ms"]) for t in timed]
    predicted_ms_vals = [float(t["predicted_ms"]) for t in timed]
    return {
        "responses": len(timed),
        "prompt_n": prompt_n_sum,
        "cache_n": cache_n_sum,
        "predicted_n": sum_predicted(t.get("predicted_n") for t in timed),
        "cached_share": cache_n_sum / total_prompt
        if cache_n_sum is not None and total_prompt
        else None,
        "prompt_ms_p50": percentile(prompt_ms_vals, 0.5),
        "prompt_ms_p95": percentile(prompt_ms_vals, 0.95),
        "predicted_ms_p50": percentile(predicted_ms_vals, 0.5),
        "predicted_ms_p95": percentile(predicted_ms_vals, 0.95),
    }


def _tool_choice_summary(answered: list[ItemScore]) -> dict[str, Any]:
    """Aggregate LLM tool-choice telemetry (T59): arg validity, fallback, latency, tokens."""
    choices = [s.tool_choice for s in answered if s.tool_choice is not None]
    n = len(choices)
    checked = [c for c in choices if c.get("args_unchanged") is not None]
    valid_args = sum(1 for c in checked if c.get("args_unchanged") is True)
    invalid = sum(1 for c in choices if c.get("outcome") == "invalid")
    errors = sum(1 for c in choices if c.get("outcome") == "error")
    fallbacks = sum(1 for c in choices if c.get("fallback") is True)
    latencies = [
        float(c["latency_ms"]) for c in choices if isinstance(c.get("latency_ms"), (int, float))
    ]
    prompt_vals = [int(c["prompt_n"]) for c in choices if isinstance(c.get("prompt_n"), int)]
    cache_vals = [int(c["cache_n"]) for c in choices if isinstance(c.get("cache_n"), int)]
    return {
        "calls": n,
        "args_checked": len(checked),
        "valid_args": valid_args,
        "arg_validity_rate": valid_args / len(checked) if checked else None,
        "invalid_choices": invalid,
        "invalid_rate": invalid / n if n else None,
        "errors": errors,
        "fallbacks": fallbacks,
        "fallback_rate": fallbacks / n if n else None,
        "latency_ms_p50": percentile(latencies, 0.5),
        "latency_ms_p95": percentile(latencies, 0.95),
        "prompt_n": sum(prompt_vals) if prompt_vals else None,
        "cache_n": sum(cache_vals) if cache_vals else None,
        "predicted_n": sum_predicted(c.get("predicted_n") for c in choices),
    }


def citation_summary(
    scores: list[ItemScore], expected: dict[str, tuple[str, ...]]
) -> dict[str, Any] | None:
    """Citation recall@1/@3, MRR, knowledge routing and false citations (T84); None if unscored.

    `expected` maps item id to its `cite` list. Items expecting a source give the recall
    figures; items expecting none give the false-citation rate (a source cited for a question
    the library cannot answer). An item that errored counts as a miss.
    """
    answerable = [s for s in scores if expected.get(s.id)]
    empty = [s for s in scores if s.id in expected and not expected[s.id]]
    if not answerable and not empty:
        return None
    n = len(answerable)
    ranks = [s.cite_rank for s in answerable if s.cite_rank is not None]
    false_cites = sum(1 for s in empty if s.cite_ok is False)
    return {
        "answerable": n,
        "recall_at_1": sum(1 for r in ranks if r == 1) / n if n else None,
        "recall_at_3": sum(1 for r in ranks if r <= 3) / n if n else None,
        "mrr": sum(1.0 / r for r in ranks) / n if n else None,
        "routed_to_knowledge": sum(1 for s in answerable if s.tool == "search_knowledge"),
        "no_source": sum(1 for s in answerable if s.error is None and not s.cited),
        "misses": sorted(s.id for s in answerable if not s.cite_ok),
        "out_of_library": len(empty),
        "false_citations": false_cites,
        "false_citation_rate": false_cites / len(empty) if empty else None,
    }


def _summarize_turn_group(group: list[ItemScore]) -> dict[str, Any]:
    answered = [s for s in group if s.error is None]
    tool_ok = sum(int(s.tool_ok) for s in group)
    return {
        "n": len(group),
        "errors": len(group) - len(answered),
        "tool_ok": tool_ok,
        "tool_accuracy": tool_ok / len(group) if group else 0.0,
        "latency_p50_ms": percentile([float(s.latency_ms) for s in answered], 0.5),
        "timings": _timing_summary(answered),
    }


def aggregate(scores: list[ItemScore]) -> dict[str, Any]:
    total = len(scores)
    answered = [s for s in scores if s.error is None]
    latencies = [float(s.latency_ms) for s in answered]
    required = sum(s.facts_required for s in answered)
    hit = sum(s.facts_hit for s in answered)
    by_source: dict[str, int] = {}
    for s in answered:
        by_source[s.source] = by_source.get(s.source, 0) + 1
    by_topic: dict[str, dict[str, int]] = {}
    for s in scores:
        row = by_topic.setdefault(
            s.topic, {"n": 0, "tool_ok": 0, "facts_required": 0, "facts_hit": 0}
        )
        row["n"] += 1
        row["tool_ok"] += int(s.tool_ok)
        row["facts_required"] += s.facts_required
        row["facts_hit"] += s.facts_hit
    return {
        "questions": total,
        "errors": total - len(answered),
        "tool_accuracy": sum(s.tool_ok for s in scores) / total if total else 0.0,
        "tool_name_accuracy": sum(s.tool_name_ok for s in scores) / total if total else 0.0,
        "fact_coverage": hit / required if required else None,
        "facts_required": required,
        "facts_hit": hit,
        "forbidden_hits": sum(len(s.forbidden_hits) for s in answered),
        "answers_with_forbidden": sum(1 for s in answered if s.forbidden_hits),
        "guard_fallbacks": sum(1 for s in answered if s.guard == "fallback"),
        "llm_answers": by_source.get("llm", 0),
        "sources": by_source,
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "timings": _timing_summary(answered),
        "tool_choice": _tool_choice_summary(answered),
        "by_topic": by_topic,
        **(
            {
                "by_turn": {
                    str(turn): _summarize_turn_group([s for s in scores if s.turn == turn])
                    for turn in sorted({s.turn for s in scores if s.turn is not None})
                },
                "multiturn_summary": {
                    "turn_1": _summarize_turn_group([s for s in scores if s.turn == 1]),
                    "turns_2_plus": _summarize_turn_group(
                        [s for s in scores if s.turn is not None and s.turn >= 2]
                    ),
                },
            }
            if any(s.turn is not None for s in scores)
            else {}
        ),
    }
