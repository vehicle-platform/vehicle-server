"""Markdown summary of a run: aggregate numbers and failing ids, never raw answers."""

from __future__ import annotations

from typing import Any


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _secs(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def _ms(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms:.1f} ms"


def _timings_rows(scores: dict[str, Any]) -> list[str]:
    t = scores.get("timings") if isinstance(scores.get("timings"), dict) else None
    if not t or not t.get("responses"):
        return [
            "| prompt cache share | n/a |",
            "| prompt eval (TTFT) p50 / p95 | n/a |",
            "| generation (predicted) p50 / p95 | n/a |",
        ]
    prompt_n = t.get("prompt_n")
    cache_n = t.get("cache_n")
    total = prompt_n + cache_n if isinstance(prompt_n, int) and isinstance(cache_n, int) else None
    share = _pct(t.get("cached_share"))
    detail = (
        f" ({cache_n}/{total} tokens, {t['responses']} timed)"
        if total is not None
        else f" ({t['responses']} timed)"
    )
    ttft = f"{_ms(t.get('prompt_ms_p50'))} / {_ms(t.get('prompt_ms_p95'))}"
    gen = f"{_ms(t.get('predicted_ms_p50'))} / {_ms(t.get('predicted_ms_p95'))}"
    return [
        f"| prompt cache share | {share}{detail} |",
        f"| prompt eval (TTFT) p50 / p95 | {ttft} |",
        f"| generation (predicted) p50 / p95 | {gen} |",
    ]


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _turn_rows(scores: dict[str, Any]) -> list[str]:
    by_turn = scores.get("by_turn")
    if not isinstance(by_turn, dict) or not by_turn:
        return []
    lines = [
        "",
        "### Multi-turn per-turn metrics",
        "",
        "| turn | n | tool ok | timed | cache_n / prompt_n | cached share | TTFT p50 / p95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for turn in sorted(by_turn, key=lambda k: int(k)):
        row = by_turn[turn]
        cache_n, prompt_n = row.get("cache_n"), row.get("prompt_n")
        ratio = _ratio(row.get("cache_to_prompt"))
        ratio_cell = (
            f"{ratio} ({cache_n}/{prompt_n})"
            if cache_n is not None and prompt_n is not None
            else "n/a"
        )
        ttft = f"{_ms(row.get('prompt_ms_p50'))} / {_ms(row.get('prompt_ms_p95'))}"
        lines.append(
            f"| {turn} | {row['n']} | {row['tool_ok']}/{row['n']} ({_pct(row['tool_accuracy'])}) "
            f"| {row['timed_responses']} | {ratio_cell} | {_pct(row.get('cached_share'))} "
            f"| {ttft} |"
        )
    mt = scores.get("multiturn_summary")
    if isinstance(mt, dict):
        t1 = mt.get("turn_1") or {}
        t2 = mt.get("turns_2_plus") or {}
        lines.append(
            f"\nTurn 1 cached share: {_pct(t1.get('cached_share'))} "
            f"(TTFT p50 {_ms(t1.get('prompt_ms_p50'))}) vs turns 2+: "
            f"{_pct(t2.get('cached_share'))} (TTFT p50 {_ms(t2.get('prompt_ms_p50'))})."
        )
    return lines


def _suite_lines(run: dict[str, Any]) -> list[str]:
    meta, s = run["meta"], run["scores"]
    suite_prefix = f"Suite `{meta['suite']}`, " if meta.get("suite") else ""
    lines = [
        f"{suite_prefix}Locale `{meta['locale']}`, {s['questions']} questions, "
        f"model(s): {', '.join(meta['models_seen']) or 'none reported'}.",
        "",
        "| metric | value |",
        "|---|---|",
        f"| tool accuracy (name and arguments) | {_pct(s['tool_accuracy'])} |",
        f"| tool name accuracy | {_pct(s['tool_name_accuracy'])} |",
        f"| fact coverage | {_pct(s['fact_coverage'])} ({s['facts_hit']}/{s['facts_required']}) |",
        f"| answers with forbidden patterns | {s['answers_with_forbidden']} "
        f"({s['forbidden_hits']} hits) |",
        f"| LLM answers / template fallbacks | {s['llm_answers']} / {s['guard_fallbacks']} |",
        f"| latency p50 / p95 | {_secs(s['latency_p50_ms'])} / {_secs(s['latency_p95_ms'])} |",
        *_timings_rows(s),
        f"| request errors | {s['errors']} |",
        "",
        "| topic | questions | tool ok | facts hit |",
        "|---|---|---|---|",
    ]
    for topic, row in sorted(s["by_topic"].items()):
        facts = f"{row['facts_hit']}/{row['facts_required']}" if row["facts_required"] else "-"
        lines.append(f"| {topic} | {row['n']} | {row['tool_ok']}/{row['n']} | {facts} |")
    lines.extend(_turn_rows(s))
    wrong = [i["id"] for i in run["items"] if not i["tool_ok"]]
    forbidden = {i["id"]: i["forbidden_hits"] for i in run["items"] if i["forbidden_hits"]}
    lines += ["", f"Wrong tool or arguments: {', '.join(wrong) or 'none'}."]
    if forbidden:
        lines.append(
            "Forbidden hits: " + "; ".join(f"{k} ({', '.join(v)})" for k, v in forbidden.items())
        )
    return lines


def markdown(run: dict[str, Any], title: str) -> str:
    return "\n".join([f"# {title}", "", *_suite_lines(run)]) + "\n"


def markdown_suites(payload: dict[str, Any], title: str) -> str:
    """Render a multi-suite run with one separate section per suite."""
    lines = [f"# {title}", ""]
    for name, run in payload["suites"].items():
        lines.extend([f"## Suite: {name}", "", *_suite_lines(run), ""])
    return "\n".join(lines).rstrip() + "\n"
