"""Confidence intervals and repeated runs for the chat eval (T78, D-149).

A single accuracy number on 40-100 questions hides a wide interval and, for a live model, the
run-to-run noise. `bootstrap_ci` resamples the questions (a question's value is its mean over
the repeated runs), so the interval reflects question sampling, and `summarize` reports every
run next to the pooled mean. Stdlib only; the generator is seeded, so a report is reproducible.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

RESAMPLES = 2000
CONFIDENCE = 0.95
BOOTSTRAP_SEED = 20261204

# metric name -> item key; a truthy value counts as 1 (a list counts when it is non-empty)
_METRICS: dict[str, str] = {
    "tool_accuracy": "tool_ok",
    "tool_name_accuracy": "tool_name_ok",
    "answers_with_forbidden": "forbidden_hits",
}


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = RESAMPLES,
    confidence: float = CONFIDENCE,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean; (0, 0) for no values."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1.0 - confidence) / 2.0
    low = means[int(tail * resamples)]
    high = means[min(resamples - 1, int((1.0 - tail) * resamples))]
    return (low, high)


def _per_item(runs: Sequence[dict[str, Any]], key: str) -> list[float]:
    """Mean of `key` over the runs, one value per question id (errors count as failures)."""
    by_id: dict[str, list[float]] = {}
    for run in runs:
        for item in run["items"]:
            by_id.setdefault(item["id"], []).append(1.0 if item[key] else 0.0)
    return [sum(v) / len(v) for _, v in sorted(by_id.items())]


def _metric(name: str, runs: Sequence[dict[str, Any]], key: str, seed: int) -> dict[str, Any]:
    per_item = _per_item(runs, key)
    mean = sum(per_item) / len(per_item) if per_item else 0.0
    low, high = bootstrap_ci(per_item, seed=seed)
    per_run = [
        sum(1 for i in r["items"] if i[key]) / len(r["items"]) if r["items"] else 0.0 for r in runs
    ]
    return {"metric": name, "mean": mean, "ci95": [low, high], "per_run": per_run}


def _signature(run: dict[str, Any]) -> list[tuple[str, bool, str]]:
    return [(i["id"], bool(i["tool_ok"]), str(i["answer"])) for i in run["items"]]


def guard_failures(run: dict[str, Any]) -> int:
    """LLM-phrased answers that reached the rider with a number the tool result does not hold.

    A template answer is the guard's fallback (counted in `guard_fallbacks`, not a failure), and
    its unit conversions ("900 s" shown as "15 min") are not a guard miss.
    """
    return sum(1 for i in run["items"] if i.get("source") == "llm" and i.get("guard_ok") is False)


def summarize(runs: Sequence[dict[str, Any]], *, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Pooled metrics with bootstrap intervals for the repeated runs of one suite."""
    if not runs:
        raise ValueError("summarize needs at least one run")
    return {
        "runs": len(runs),
        "questions": len(runs[0]["items"]),
        "metrics": {name: _metric(name, runs, key, seed) for name, key in _METRICS.items()},
        "forbidden_hits_per_run": [int(r["scores"]["forbidden_hits"]) for r in runs],
        "guard_failures_per_run": [guard_failures(r) for r in runs],
        "identical_runs": all(_signature(r) == _signature(runs[0]) for r in runs),
    }


def suite_runs(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """`{suite name: run}` of a single-suite or multi-suite payload."""
    if "suites" in payload:
        return dict(payload["suites"])
    return {str(payload["meta"].get("suite") or "dev"): payload}


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def markdown(summaries: dict[str, dict[str, Any]]) -> list[str]:
    """Table rows (one per suite and metric) plus one line per suite for the interval summary."""
    lines = [
        "| suite | n | runs | metric | mean | bootstrap 95% CI | per run |",
        "|---|---|---|---|---|---|---|",
    ]
    for suite, s in summaries.items():
        for m in s["metrics"].values():
            low, high = m["ci95"]
            per_run = ", ".join(_pct(v) for v in m["per_run"])
            lines.append(
                f"| {suite} | {s['questions']} | {s['runs']} | {m['metric']} | {_pct(m['mean'])} "
                f"| {_pct(low)} - {_pct(high)} | {per_run} |"
            )
    lines.append("")
    for suite, s in summaries.items():
        same = " All runs identical." if s["identical_runs"] and s["runs"] > 1 else ""
        lines.append(
            f"`{suite}`: forbidden hits per run {s['forbidden_hits_per_run']}, guard failures "
            f"per run {s['guard_failures_per_run']}.{same}"
        )
    return lines
