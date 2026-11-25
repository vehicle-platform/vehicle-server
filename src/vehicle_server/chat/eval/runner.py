"""Post every question of a set to `POST /chat` and collect the scores."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from vehicle_server.chat.eval.scoring import ItemScore, aggregate, score_response
from vehicle_server.chat.eval.spec import QuestionSet

MAX_RATE_WAITS = 5
RATE_WAIT_CAP_S = 65.0


def _error_score(item_id: str, topic: str, question: str, latency_ms: int, error: str) -> ItemScore:
    return ItemScore(
        id=item_id,
        topic=topic,
        question=question,
        answer="",
        source="",
        tool=None,
        arguments={},
        model=None,
        latency_ms=latency_ms,
        server_ms=None,
        tool_ok=False,
        tool_name_ok=False,
        guard="none",
        guard_ok=None,
        facts_required=0,
        facts_hit=0,
        error=error,
    )


def run(
    client: httpx.Client,
    questions: QuestionSet,
    token: str,
    sleep: Callable[[float], None] = time.sleep,
    only: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Sequential, one question at a time (a 429 waits for the rate-limit window)."""
    headers = {"Authorization": f"Bearer {token}"}
    scores: list[ItemScore] = []
    started = datetime.now(UTC).isoformat(timespec="seconds")
    for item in questions.items:
        if only is not None and item.id not in only:
            continue
        payload = {"message": item.question, "locale": questions.locale}
        body: dict[str, Any] | None = None
        error: str | None = None
        began = time.monotonic()
        for _ in range(MAX_RATE_WAITS):
            began = time.monotonic()
            try:
                response = client.post("/chat", json=payload, headers=headers)
            except httpx.HTTPError as exc:
                error = type(exc).__name__
                break
            if response.status_code == 429:
                wait = float(response.headers.get("Retry-After", "5"))
                sleep(min(max(wait, 1.0), RATE_WAIT_CAP_S))
                error = "rate_limited"
                continue
            if response.status_code != 200:
                error = f"http_{response.status_code}"
            else:
                error = None
                parsed = response.json()
                body = parsed if isinstance(parsed, dict) else None
                if body is None:
                    error = "bad_body"
            break
        latency_ms = int((time.monotonic() - began) * 1000)
        if body is None:
            scores.append(
                _error_score(item.id, item.topic, item.question, latency_ms, error or "no_reply")
            )
        else:
            scores.append(score_response(item, body, latency_ms, questions.locale))
    models = sorted({s.model for s in scores if s.model})
    return {
        "meta": {
            "locale": questions.locale,
            "started_utc": started,
            "models_seen": models,
            "questions_run": len(scores),
        },
        "scores": aggregate(scores),
        "items": [s.__dict__ for s in scores],
    }
