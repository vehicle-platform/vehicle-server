"""A question about something the rider asked to remember is answered with that fact."""

from __future__ import annotations

from pathlib import Path

import pytest

from vehicle_server.chat import memorycmd

from .test_conversations import World

OIL = "I changed the oil on 1 December"
OIL_TR = "yağı 1 Aralıkta değiştirdim"
FACTS = [OIL, OIL_TR, "my bike has an aftermarket exhaust"]


@pytest.mark.parametrize(
    ("question", "found"),
    [
        ("When did I change the oil?", [OIL]),
        ("When was the last time I changed my oil?", [OIL]),
        ("Yağı ne zaman değiştirdim?", [OIL_TR]),
        ("When did I change the tyre?", []),  # another subject
        ("Oil?", []),  # too little to go by
        ("Why?", []),
    ],
)
def test_recall(question: str, found: list[str]) -> None:
    assert memorycmd.recall(question, FACTS) == found


def test_the_fact_is_quoted_to_its_own_rider_only(w: World) -> None:
    headers = w.user()
    w.chat(headers, f"Remember that {OIL}")
    w.chat(headers, f"Remember that {OIL}")  # saved twice, quoted once
    out = w.chat(headers, "When did I change the oil?")
    assert out["answer"] == f"You asked me to remember: {OIL}"
    assert out["tool"] is None
    assert w.chat(w.user("other"), "When did I change the oil?")["source"] == "unsupported"


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)
