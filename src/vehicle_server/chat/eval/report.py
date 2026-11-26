"""Markdown summary of a run: aggregate numbers and failing ids, never raw answers."""

from __future__ import annotations

from typing import Any


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _secs(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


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
        f"| request errors | {s['errors']} |",
        "",
        "| topic | questions | tool ok | facts hit |",
        "|---|---|---|---|",
    ]
    for topic, row in sorted(s["by_topic"].items()):
        facts = f"{row['facts_hit']}/{row['facts_required']}" if row["facts_required"] else "-"
        lines.append(f"| {topic} | {row['n']} | {row['tool_ok']}/{row['n']} | {facts} |")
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
