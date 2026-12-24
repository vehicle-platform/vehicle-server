"""Recognises the complaint phrases of the fault catalog in a message.

The keyword rules send "the engine is overheating" to the coolant statistics and "it jumps out
of gear" to the gear card, because the topic word comes first. A rider who describes a fault
must reach `check_symptom`, so the phrases vehicle-defs lists for it (every locale) are looked
up before the topics. A question for a value ("how high was my idle") is not a complaint.
"""

from __future__ import annotations

import os.path
import re
from functools import cache

from vehicle_server import i18n
from vehicle_server.chat.keywords import LOCALES, has_word, normalize
from vehicle_server.defs import faults

_MIN_STEM = 3
_STEM_SHARE = 0.7  # of the shorter word: "overheats" / "overheating", never a negated verb form
_MAX_GAP = 2  # other words allowed between two words of a phrase ("the engine is really hot")


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", normalize(text)))


@cache
def _phrases() -> tuple[tuple[str, ...], ...]:
    listed = [p for fault in faults.FAULTS.values() for p in fault.get("complaints", ())]
    for table in faults.COMPLAINTS_I18N.values():
        listed += [p for phrases in table.values() for p in phrases]
    return tuple({_tokens(p) for p in listed})


@cache
def _value_questions() -> tuple[str, ...]:
    return tuple(
        normalize(w).strip() for loc in LOCALES for w in i18n.load_chat(loc)["value_questions"]
    )


@cache
def _ride_starters() -> frozenset[str]:
    return frozenset(w for loc in LOCALES for w in i18n.load_chat(loc)["ride_question_starters"])


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    common = len(os.path.commonprefix([a, b]))
    return common >= max(_MIN_STEM, _STEM_SHARE * min(len(a), len(b)))


def _holds(words: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    """The phrase words in their order, close together."""
    for start, word in enumerate(words):
        if not _same(word, phrase[0]):
            continue
        at = start
        for wanted in phrase[1:]:
            near = range(at + 1, min(at + 2 + _MAX_GAP, len(words)))
            at = next((i for i in near if _same(words[i], wanted)), -1)
            if at < 0:
                break
        else:
            return True
    return False


@cache
def _advice_questions() -> tuple[str, ...]:
    return tuple(
        normalize(w).strip() for loc in LOCALES for w in i18n.load_chat(loc)["advice_questions"]
    )


def asks_advice(message: str) -> bool:
    """A question for a recommended value ("what tyre pressure should I use"): the rider has no
    fault, so a loose catalog match must not tell them to stop."""
    if len(re.findall(r"[^.,;!?]*\w[^.,;!?]*", message)) != 1:
        return False  # "the brakes are spongy, which pads should I use" describes a fault too
    return not is_complaint(message) and has_word(normalize(message), _advice_questions())


def is_complaint(message: str) -> bool:
    if has_word(normalize(message), _value_questions()):
        return False
    words = _tokens(message)
    if not words or words[0] in _ride_starters():
        return False  # "did the engine overheat": the numbers of the ride answer it
    return any(_holds(words, phrase) for phrase in _phrases())
