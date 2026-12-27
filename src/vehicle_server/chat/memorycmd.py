"""Chat commands for the user memory (D-128 item 2d): "remember that ..." and "forget ...".

A fact is saved only when the rider asks; nothing is extracted silently. The phrases live in
the locale files (`memory` section, D-125). A command must start the message, so a sentence
that merely contains the word ("I remember that ride") is not a command.
"""

from __future__ import annotations

import os.path
import re
import unicodedata
from dataclasses import dataclass
from functools import cache

from vehicle_server import i18n
from vehicle_server.chat.keywords import LOCALES, normalize
from vehicle_server.chat.store import ChatStore, MemoryFullError

_STEM = 4  # letters two forms of a word share at least
_WHOLE_STEM = 3  # a short word that is the whole start of the other ("yag" / "yagi")
_RECALL_WORDS = 2


@dataclass(frozen=True)
class MemoryCommand:
    kind: str  # remember | forget | forget_all
    text: str  # the fact to save, or the words of the fact to forget


@cache
def _phrases() -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for locale in LOCALES:
        for kind, words in i18n.load_chat(locale)["memory"].items():
            merged.setdefault(kind, []).extend(normalize(w).strip() for w in words)
    return {k: tuple(sorted(set(v), key=len, reverse=True)) for k, v in merged.items()}


def parse(message: str) -> MemoryCommand | None:
    """The memory command a message is, None for an ordinary question."""
    # Composed letters and single spaces: the folded text then has the same offsets.
    message = " ".join(unicodedata.normalize("NFC", message).split())
    folded = normalize(message)
    phrases = _phrases()
    for kind in ("forget_all", "remember", "forget"):
        for phrase in phrases[kind]:
            match = re.match(re.escape(phrase) + r"(?=$|[\s:,.;!?])", folded)
            if match is None:
                continue
            rest = message[match.end() :].lstrip(" :,.;-").strip()
            if kind == "forget_all":
                return MemoryCommand("forget_all", "")
            return MemoryCommand(kind, rest)
    return None


def matches(fact: str, needle: str) -> bool:
    """A saved fact matches when every word of `needle` starts one of its words (folded), so an
    inflected word still matches but "it" does not match "with"."""
    words = re.findall(r"\w+", normalize(needle))
    haystack = re.findall(r"\w+", normalize(fact))
    return bool(words) and all(any(h.startswith(w) for h in haystack) for w in words)


@cache
def _ignored() -> frozenset[str]:
    """Words of a question that say nothing about its subject, over every locale."""
    words: set[str] = set(_phrases()["recall_ignore"])
    for locale in LOCALES:
        general = i18n.load_chat(locale)["general"]
        for key in ("question_words", "question_starters", "negations", "followup_openers"):
            words.update(normalize(w).strip() for w in general[key])
    return frozenset(words)


def _same_word(a: str, b: str) -> bool:
    """Equal, or forms of one word: a common start of four letters and most of the shorter."""
    if a == b:
        return True
    common = len(os.path.commonprefix([a, b]))
    short = min(len(a), len(b))
    return common == short >= _WHOLE_STEM or common >= max(_STEM, 0.6 * short)


def recall(message: str, facts: list[str]) -> list[str]:
    """The saved facts that hold every subject word of the question, in the saved words.

    Only a quote: no date or number is worked out of a fact. A question with fewer than two
    subject words matches nothing, it would hit too many facts.
    """
    wanted = {w for w in re.findall(r"\w+", normalize(message)) if w not in _ignored()}
    if len(wanted) < _RECALL_WORDS:
        return []
    out = []
    for fact in facts:
        have = re.findall(r"\w+", normalize(fact))
        if all(any(_same_word(w, h) for h in have) for w in wanted):
            out.append(fact)
    return list({normalize(fact): fact for fact in out}.values())  # a fact saved twice, once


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
