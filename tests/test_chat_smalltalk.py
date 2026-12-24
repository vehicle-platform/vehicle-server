"""A greeting gets a greeting, and a question about now is not answered as if it were live."""

from __future__ import annotations

from pathlib import Path

import pytest

from vehicle_server.chat import smalltalk
from vehicle_server.chat.router import route

from .test_conversations import World


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("Hello!", "greeting"),
        ("Merhaba", "greeting"),
        ("Teşekkürler.", "thanks"),
        ("What can you do?", "abilities"),
        ("Neler yapabilirsin?", "abilities"),
        ("How much fuel is in the tank?", "tank"),
        ("Depoda ne kadar benzin var?", "tank"),
        ("How much fuel did I use?", None),
        ("Hi, how was my last ride?", None),
        ("Help, the bike is overheating", None),
        ("", None),
    ],
)
def test_only_a_whole_phrase_is_small_talk(message: str, kind: str | None) -> None:
    assert smalltalk.kind_of(message) == kind


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def test_small_talk_runs_no_tool(w: World) -> None:
    out = w.chat(w.user(), "Hello")
    assert out["answer"].startswith("Hello! Ask me about your rides")
    assert out["tool"] is None and out["source"] == "template"


def test_a_question_about_now_says_that_the_value_is_stored(w: World) -> None:
    headers = w.user()
    now = w.chat(headers, "What is my coolant temperature right now?")["answer"]
    assert now.startswith("On your 24 Nov ride: Coolant temperature: ")
    assert now.endswith("This is from a stored ride, I have no live values here.")
    assert "live" not in w.chat(headers, "What was my coolant temperature?")["answer"]


def test_the_gear_question_is_not_about_the_speed() -> None:
    tools = {"compute_signal_stats", "get_data_card"}
    plan = route("En çok hangi viteste gittim?", tools)
    assert plan is not None and plan.focus == "gears"
    for question in ("Ne kadar hızlı gittim?", "En fazla kaçla gittim?"):
        plan = route(question, tools)
        assert plan is not None and plan.focus == "speed"
