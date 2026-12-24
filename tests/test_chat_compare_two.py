""" "Compare the two" compares the ride of the talk with its neighbour and names both days."""

from __future__ import annotations

from pathlib import Path

import pytest

from .test_conversations import MIDDLE, NEWEST, World

QUESTION = "What was the highest coolant temperature?"


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


@pytest.mark.parametrize("words", ["Compare the two", "Compare them", "İkisini karşılaştır"])
def test_after_moving_to_the_previous_ride(w: World, words: str) -> None:
    headers = w.user()
    cid = w.chat(headers, QUESTION)["conversation_id"]
    w.chat(headers, "And the one before?", conversation_id=cid)
    out = w.chat(headers, words, conversation_id=cid)
    assert out["tool"]["name"] == "compare_sessions"
    args = out["tool"]["arguments"]
    assert (args["session_a"], args["session_b"]) == (NEWEST, MIDDLE)
    assert out["answer"].count("24 Nov") == 1  # no "On your ... ride:" in front of both days
    assert out["answer"].count("23 Nov") == 1


def test_on_the_newest_ride_the_older_one_is_the_other(w: World) -> None:
    headers = w.user()
    cid = w.chat(headers, QUESTION)["conversation_id"]
    args = w.chat(headers, "Compare both rides", conversation_id=cid)["tool"]["arguments"]
    assert (args["session_a"], args["session_b"]) == (NEWEST, MIDDLE)


def test_a_summary_question_in_between_keeps_the_signal(w: World) -> None:
    headers = w.user()
    cid = w.chat(headers, QUESTION)["conversation_id"]
    w.chat(headers, "And the one before?", conversation_id=cid)
    w.chat(headers, "How many times did I stop on that one?", conversation_id=cid)
    args = w.chat(headers, "Compare the two", conversation_id=cid)["tool"]["arguments"]
    assert (args["session_a"], args["session_b"]) == (NEWEST, MIDDLE)
    assert args["signal"] == "did.COOLANT_TEMP"
