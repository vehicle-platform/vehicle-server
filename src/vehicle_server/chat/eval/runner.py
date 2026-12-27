"""Post every question of a set to `POST /chat` and collect the scores."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx

from vehicle_server.chat.eval.scoring import (
    ItemScore,
    aggregate,
    citation_summary,
    score_response,
)
from vehicle_server.chat.eval.spec import Item, QuestionSet

log = logging.getLogger(__name__)

MAX_RATE_WAITS = 5
RATE_WAIT_CAP_S = 65.0


def _error_score(
    item_id: str,
    topic: str,
    question: str,
    latency_ms: int,
    error: str,
    *,
    conversation: str | None = None,
    turn: int | None = None,
) -> ItemScore:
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
        conversation=conversation,
        turn=turn,
    )


def ride_order(client: httpx.Client, headers: dict[str, str]) -> list[str]:
    """Session ids newest ride start first (what follow-up ranks refer to); empty on failure."""
    try:
        response = client.get("/sessions", headers=headers)
        rows = response.json() if response.status_code == 200 else []
    except (httpx.HTTPError, ValueError):
        return []
    pairs = [
        (str(r.get("created_utc") or ""), str(r["session_id"]))
        for r in rows
        if isinstance(r, dict) and "session_id" in r
    ]
    return [sid for _, sid in sorted(pairs, reverse=True)]


def _post(
    client: httpx.Client,
    payload: dict[str, Any],
    headers: dict[str, str],
    sleep: Callable[[float], None],
) -> tuple[dict[str, Any] | None, str | None, int]:
    """(body, error, latency ms) of one `/chat` request; a 429 waits for the window."""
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
            sleep(min(max(float(response.headers.get("Retry-After", "5")), 1.0), RATE_WAIT_CAP_S))
            error = "rate_limited"
            continue
        if response.status_code != 200:
            error = f"http_{response.status_code}"
        else:
            parsed = response.json()
            if isinstance(parsed, dict):
                return parsed, None, int((time.monotonic() - began) * 1000)
            error = "bad_body"
        break
    return None, error or "no_reply", int((time.monotonic() - began) * 1000)


def _forget(client: httpx.Client, conversation: str | None, headers: dict[str, str]) -> None:
    """Delete a stored eval conversation; a failed delete never hides the run's own error."""
    if not conversation:
        return
    try:
        client.delete(f"/conversations/{conversation}", headers=headers)
    except httpx.HTTPError as exc:
        log.warning("could not delete eval conversation %s: %s", conversation, exc)


def _select_turns(
    conv_key: str, turns: list[Item], only: frozenset[str] | None
) -> tuple[list[Item], set[str]]:
    """Turns to send and ids to score. `--only` with a turn id also sends the earlier turns of
    its conversation (unscored), so the selected turn keeps its context."""
    if only is None or conv_key in only:
        return turns, {t.id for t in turns}
    selected = [t for t in turns if t.id in only]
    if not selected:
        return [], set()
    max_turn = max(t.turn or 0 for t in selected)
    return [t for t in turns if (t.turn or 0) <= max_turn], {t.id for t in selected}


def _run_conversation(
    client: httpx.Client,
    questions: QuestionSet,
    turns: list[Item],
    selected_ids: set[str],
    headers: dict[str, str],
    sleep: Callable[[float], None],
    order: list[str],
) -> list[ItemScore]:
    results: list[ItemScore] = []
    conversation: str | None = None
    failed: str | None = None
    try:
        for turn_item in turns:
            if failed is not None:  # later turns would run without their context: not scored
                if turn_item.id in selected_ids:
                    results.append(_turn_error(turn_item, 0, f"prior_turn_failed:{failed}"))
                continue
            payload: dict[str, Any] = {"message": turn_item.question, "locale": questions.locale}
            if conversation is not None:
                payload["conversation_id"] = conversation
            body, error, latency_ms = _post(client, payload, headers, sleep)
            if body is not None and isinstance(body.get("conversation_id"), str):
                conversation = body["conversation_id"]
            if body is None:
                failed = turn_item.id
            if turn_item.id not in selected_ids:
                continue
            if body is None:
                results.append(_turn_error(turn_item, latency_ms, error or "no_reply"))
            else:
                results.append(score_response(turn_item, body, latency_ms, questions.locale, order))
    finally:
        _forget(client, conversation, headers)
    return results


def _turn_error(item: Item, latency_ms: int, error: str) -> ItemScore:
    return _error_score(
        item.id,
        item.topic,
        item.question,
        latency_ms,
        error,
        conversation=item.conversation,
        turn=item.turn,
    )


def _run_single(
    client: httpx.Client,
    questions: QuestionSet,
    item: Item,
    texts: dict[str, str],
    headers: dict[str, str],
    sleep: Callable[[float], None],
    order: list[str],
) -> ItemScore:
    payload: dict[str, Any] = {"message": item.question, "locale": questions.locale}
    conversation: str | None = None
    try:
        if item.setup:  # earlier turns in one stored conversation, not scored
            for step in item.setup:
                prior, _, _ = _post(
                    client,
                    {
                        "message": texts[step],
                        "locale": questions.locale,
                        "conversation_id": conversation,
                    },
                    headers,
                    sleep,
                )
                if prior is None:  # the question would run without its context: not scored
                    return _error_score(
                        item.id, item.topic, item.question, 0, f"setup_failed:{step}"
                    )
                conversation = prior.get("conversation_id") or conversation
            payload["conversation_id"] = conversation
        else:
            payload["temporary"] = True  # single-turn questions leave no stored history
        body, error, latency_ms = _post(client, payload, headers, sleep)
    finally:
        _forget(client, conversation, headers)
    if body is None:
        return _error_score(item.id, item.topic, item.question, latency_ms, error or "no_reply")
    return score_response(item, body, latency_ms, questions.locale, order)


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
    order = (
        ride_order(client, headers)
        if any(e.ranks for item in questions.items for e in item.expect)
        else []
    )
    texts = {item.id: item.question for item in questions.items}
    grouped: dict[str, list[Item]] = {}
    for item in questions.items:
        if item.conversation is not None:
            grouped.setdefault(item.conversation, []).append(item)
    done_conversations: set[str] = set()

    for item in questions.items:
        if item.conversation is not None:
            conv_key = item.conversation
            if conv_key in done_conversations:
                continue
            done_conversations.add(conv_key)
            turns, selected_ids = _select_turns(
                conv_key, sorted(grouped[conv_key], key=lambda t: t.turn or 0), only
            )
            if turns:
                scores.extend(
                    _run_conversation(client, questions, turns, selected_ids, headers, sleep, order)
                )
            continue

        if only is not None and item.id not in only:
            continue
        scores.append(_run_single(client, questions, item, texts, headers, sleep, order))
    models = sorted({s.model for s in scores if s.model})
    summary = aggregate(scores)
    citation = citation_summary(
        scores, {i.id: i.cite for i in questions.items if i.cite is not None}
    )
    if citation is not None:
        summary["citation"] = citation
    return {
        "meta": {
            "suite": questions.suite,
            "locale": questions.locale,
            "started_utc": started,
            "models_seen": models,
            "questions_run": len(scores),
        },
        "scores": summary,
        "items": [s.__dict__ for s in scores],
    }


def run_suites(
    client: httpx.Client,
    suites: Sequence[QuestionSet],
    token: str,
    sleep: Callable[[float], None] = time.sleep,
    only: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Run multiple question suites sequentially and report each suite separately."""
    started = datetime.now(UTC).isoformat(timespec="seconds")
    results: dict[str, dict[str, Any]] = {}
    for qset in suites:
        results[qset.suite] = run(client, qset, token, sleep=sleep, only=only)
    locales = sorted({q.locale for q in suites})
    return {
        "meta": {
            "locale": locales[0] if len(locales) == 1 else locales,
            "suites": [q.suite for q in suites],
            "started_utc": started,
        },
        "suites": results,
    }
