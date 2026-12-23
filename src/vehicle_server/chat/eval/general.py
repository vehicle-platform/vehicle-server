"""Measure the guard pass rate of the local model on general questions (D-149 follow-up).

`run` asks every question of `general_questions.json` (synthetic, en + tr) to the local
llama-server with the production prompt and applies the production guard. It reports how many
answers the guard lets through, per locale, with the rejection reasons. The guard pass rate is
NOT a correctness rate: correctness is a manual label. `run` writes the raw answers and a label
template (`correct: null`); `summarize` counts only labels a human filled in.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from importlib import resources
from pathlib import Path
from typing import Any, cast

from vehicle_server import i18n
from vehicle_server.chat import offline_general
from vehicle_server.chat.providers.base import Provider, ProviderError

LOCALES = ("en", "tr")


def load_questions() -> dict[str, list[dict[str, str]]]:
    raw = resources.files("vehicle_server.chat.eval").joinpath("general_questions.json")
    data = json.loads(raw.read_text(encoding="utf-8"))
    return {loc: list(data[loc]) for loc in LOCALES}


async def run(
    provider: Provider, config: offline_general.GuardConfig, locales: tuple[str, ...] = LOCALES
) -> dict[str, Any]:
    questions = load_questions()
    items: list[dict[str, Any]] = []
    for locale in locales:
        for q in questions[locale]:
            try:
                text = await provider.phrase(
                    offline_general.messages(q["question"], cast(i18n.Locale, locale)),
                    max_tokens=offline_general.MAX_TOKENS,
                )
                error = None
            except ProviderError as exc:
                text, error = "", exc.kind
            reason = (
                "error"
                if error
                else offline_general.check(text, q["question"], cast(i18n.Locale, locale), config)
            )
            items.append(
                {
                    "id": q["id"],
                    "locale": locale,
                    "question": q["question"],
                    "answer": text,
                    "guard_reason": reason,  # null = the guard accepted it
                    "correct": None,  # manual label: true / false
                }
            )
    return {"config": {"max_chars": config.max_chars, "checks": sorted(config.checks)},
            "scores": summarize(items), "items": items}  # fmt: skip


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Guard pass rate per locale and, only over human-labelled items, the correctness of the
    accepted answers (None when nothing is labelled yet)."""
    out: dict[str, Any] = {}
    for locale in sorted({i["locale"] for i in items}):
        rows = [i for i in items if i["locale"] == locale]
        passed = [i for i in rows if i["guard_reason"] is None]
        labelled = [i for i in passed if i.get("correct") in (True, False)]
        out[locale] = {
            "questions": len(rows),
            "guard_passed": len(passed),
            "guard_pass_rate": len(passed) / len(rows) if rows else None,
            "rejected_by": dict(Counter(i["guard_reason"] for i in rows if i["guard_reason"])),
            "accepted_labelled": len(labelled),
            "accepted_correct": sum(1 for i in labelled if i["correct"]),
            "accepted_correct_rate": (
                sum(1 for i in labelled if i["correct"]) / len(labelled) if labelled else None
            ),
        }
    return out


def run_sync(provider: Provider, config: offline_general.GuardConfig) -> dict[str, Any]:
    """Runs the set and closes `provider`, both in one event loop: its open connections belong
    to the loop that made them."""

    async def measured() -> dict[str, Any]:
        try:
            return await run(provider, config)
        finally:
            await provider.aclose()

    return asyncio.run(measured())


def load_results(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["items"])
