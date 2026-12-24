"""An answer never moves silently to another ride than the one the talk is about."""

from __future__ import annotations

from pathlib import Path

import pytest

from vehicle_server.chat import guard
from vehicle_server.chat.router import route

from .test_conversations import MIDDLE, NEWEST, World


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def _on_middle(w: World) -> tuple[dict[str, str], str]:
    """A conversation that is about the older ride."""
    headers = w.user()
    cid = w.chat(headers, "What was the highest coolant temperature?")["conversation_id"]
    moved = w.chat(headers, "And the one before?", conversation_id=cid)
    assert moved["tool"]["arguments"]["session_id"] == MIDDLE
    return headers, cid


@pytest.mark.parametrize(
    "question", ["How many times did I stop on that one?", "Onda kaç kere durdum?"]
)
def test_that_one_is_the_ride_of_the_talk(w: World, question: str) -> None:
    headers, cid = _on_middle(w)
    out = w.chat(headers, question, conversation_id=cid)
    assert out["tool"]["name"] == "get_ride_summary"
    assert out["tool"]["arguments"]["session_id"] == MIDDLE
    assert "23 Nov" in out["answer"]


def test_a_fresh_question_about_another_ride_names_it(w: World) -> None:
    headers, cid = _on_middle(w)
    out = w.chat(
        headers, "How many times did I stop during my most recent outing?", conversation_id=cid
    )
    assert out["tool"]["arguments"]["session_id"] == NEWEST
    assert "24 Nov" in out["answer"]


def test_a_speed_with_its_unit_is_not_a_distance() -> None:
    for question in ("Did I go over 120 km/h?", "120 km/h üstüne çıktım mı?"):
        plan = route(question, {"compute_signal_stats", "get_ride_summary"})
        assert plan is not None and plan.focus == "speed"
    plan = route("How many km was it?", {"compute_signal_stats", "get_ride_summary"})
    assert plan is not None and plan.focus == "distance"


@pytest.mark.parametrize("message", ["Delete my last ride", "Son sürüşü sil"])
def test_deleting_a_ride_is_refused_with_its_own_sentence(w: World, message: str) -> None:
    assert guard.refusal(message) == "refused_ride_delete"
    out = w.chat(w.user(), message)
    assert out["answer"] == "I cannot delete rides: this assistant only reads your data."
    assert out["tool"] is None


def test_the_other_refusals_keep_their_sentence() -> None:
    assert guard.refusal("Delete the fault codes") == "refused"
    assert guard.refusal("How was my last ride?") is None
