"""Messages that need no data: a greeting, thanks, "what can you do"; and questions about now.

Without this step a greeting got "the bike's data does not cover that". A message counts only
when it is one of the phrases as a whole, so "hi, how was my last ride" stays a question.
The phrases live in the locale section `smalltalk`.

The assistant reads stored rides, never the running bike: `asks_now` marks a question like
"what is my speed right now", whose answer has to say that it is from a stored ride.
"""

from __future__ import annotations

import re
from functools import cache

from vehicle_server import i18n
from vehicle_server.chat.keywords import LOCALES, has_word, normalize

# tools that answer with readings of a stored ride
READING_TOOLS = frozenset({"compute_signal_stats", "get_data_card"})
KINDS = ("greeting", "thanks", "abilities")


@cache
def _phrases() -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for locale in LOCALES:
        for kind, words in i18n.load_chat(locale)["smalltalk"].items():
            merged.setdefault(kind, []).extend(normalize(w).strip() for w in words)
    return {kind: tuple(words) for kind, words in merged.items()}


def kind_of(message: str) -> str | None:
    """The kind of small talk the whole message is, or "tank" for its fuel level, else None."""
    text = " ".join(re.findall(r"[\w']+", normalize(message)))
    if has_word(f" {text} ", _phrases()["tank"]):
        return "tank"  # no topic holds the level; the fuel words would show the fuel trim
    return next((kind for kind in KINDS if text in _phrases()[kind]), None)


def asks_now(message: str) -> bool:
    return has_word(normalize(message), _phrases()["now"])
