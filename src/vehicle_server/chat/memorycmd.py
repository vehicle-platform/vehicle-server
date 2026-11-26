"""Chat commands for the user memory (D-128 item 2d): "remember that ..." and "forget ...".

A fact is saved only when the rider asks; nothing is extracted silently. The phrases live in
the locale files (`memory` section, D-125). A command must start the message, so a sentence
that merely contains the word ("I remember that ride") is not a command.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from importlib import resources

from vehicle_server.chat.keywords import LOCALES, normalize
from vehicle_server.chat.store import ChatStore, MemoryFullError


@dataclass(frozen=True)
class MemoryCommand:
    kind: str  # remember | forget | forget_all
    text: str  # the fact to save, or the words of the fact to forget


@cache
def _phrases() -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for locale in LOCALES:
        raw = resources.files("vehicle_server.chat").joinpath("locales", f"{locale}.json")
        for kind, words in json.loads(raw.read_text(encoding="utf-8"))["memory"].items():
            merged.setdefault(kind, []).extend(normalize(w).strip() for w in words)
    return {k: tuple(sorted(set(v), key=len, reverse=True)) for k, v in merged.items()}


def parse(message: str) -> MemoryCommand | None:
    """The memory command a message is, None for an ordinary question."""
    folded = normalize(message).strip()
    phrases = _phrases()
    for kind in ("forget_all", "remember", "forget"):
        for phrase in phrases[kind]:
            match = re.match(re.escape(phrase) + r"(?=$|[\s:,.;!?])", folded)
            if match is None:
                continue
            rest = message.strip()[match.end() :].lstrip(" :,.;-").strip()
            if kind == "forget_all":
                return MemoryCommand("forget_all", "")
            return MemoryCommand(kind, rest)
    return None


def matches(fact: str, needle: str) -> bool:
    """A saved fact matches when every word of `needle` occurs in it (folded)."""
    words = normalize(needle).split()
    haystack = normalize(fact)
    return bool(words) and all(w in haystack for w in words)


class StoreMemory:
    """The memory operations of one user over a `ChatStore`."""

    def __init__(self, store: ChatStore, user: str) -> None:
        self._store = store
        self._user = user

    def facts(self) -> list[str]:
        return [f.value for f in self._store.memory(self._user)]

    def remember(self, text: str) -> str | None:
        """The saved text; None when the memory is full."""
        try:
            return self._store.add_note(self._user, text).value
        except MemoryFullError:
            return None

    def forget(self, needle: str) -> int:
        removed = 0
        for fact in self._store.memory(self._user):
            if matches(fact.value, needle) and self._store.delete_memory(self._user, fact.key):
                removed += 1
        return removed

    def forget_all(self) -> int:
        return self._store.clear_memory(self._user)
