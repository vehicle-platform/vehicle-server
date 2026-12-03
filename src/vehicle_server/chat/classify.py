"""Bike/data/safety or general knowledge (D-149 items 1-2): deterministic, no LLM call.

A question is **general** only when nothing ties it to the bike or the rider's data:

- the guard does not refuse it and it is not a memory command;
- the router has no rule for it (`router.route` is None, or it only reached the knowledge
  library), and it holds no session id, date or fault id;
- it has a question form (a question word, or an opening auxiliary verb) and is not a help
  request, greeting or thanks (`general.question_words`, `question_starters`, `vague_terms`);
- it holds no bike, data or safety word (`general.bike_terms` of the locale files, en + tr,
  folded, stems unless the word ends in `$`) and has at least `MIN_WORDS` words.

Every doubt resolves to bike, i.e. the unchanged local path: a wrong "general" would send a
question to the cloud, a wrong "bike" only keeps it on the user's own server.
"""

from __future__ import annotations

import re
from functools import cache

from vehicle_server import i18n
from vehicle_server.chat import guard, memorycmd
from vehicle_server.chat.keywords import LOCALES, has_word, normalize
from vehicle_server.chat.router import DATE_FIND, FAULT_ID_FIND, SESSION_ID_FIND, route

MIN_WORDS = 3


@cache
def bike_terms() -> tuple[str, ...]:
    merged: list[str] = []
    for locale in LOCALES:
        merged.extend(normalize(w).strip() for w in i18n.load_chat(locale)["general"]["bike_terms"])
    return tuple(dict.fromkeys(merged))


@cache
def followup_openers() -> tuple[str, ...]:
    merged: list[str] = []
    for locale in LOCALES:
        merged.extend(
            normalize(w).strip() for w in i18n.load_chat(locale)["general"]["followup_openers"]
        )
    return tuple(dict.fromkeys(merged))


@cache
def _word_set(key: str) -> frozenset[str]:
    merged: set[str] = set()
    for locale in LOCALES:
        merged.update(normalize(w).strip() for w in i18n.load_chat(locale)["general"][key])
    return frozenset(merged)


def _tokens(message: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize(message))


def has_question_form(message: str) -> bool:
    """A real question or request: a question word anywhere, or an auxiliary verb that opens
    the message ("is", "can"; en), or a Turkish question word/particle (en + tr lists in the
    locale files, folded, whole tokens)."""
    tokens = _tokens(message)
    return bool(set(tokens) & _word_set("question_words")) or (
        bool(tokens) and tokens[0] in _word_set("question_starters")
    )


def is_vague(message: str) -> bool:
    """A help request, greeting or thanks: never a general question."""
    return bool(set(_tokens(message)) & _word_set("vague_terms"))


def _follows_up(message: str) -> bool:
    """A message that starts like a follow-up ("and the max?") depends on the last answer."""
    first = normalize(message).strip().split(" ")
    return any(first[: len(op.split())] == op.split() for op in followup_openers())


def has_bike_entity(message: str) -> bool:
    return has_word(normalize(message), bike_terms())


def is_general(
    message: str,
    tool_names: set[str],
    locale: i18n.Locale = "en",
    knowledge_miss: bool = False,
) -> bool:
    """True for a question that needs no bike data, catalog or library hit.

    `knowledge_miss`: the question reached `search_knowledge` and no hit passed the relevance
    floor, so a knowledge route no longer counts against it."""
    if len(message.split()) < MIN_WORDS:
        return False
    if guard.refuses(message) or memorycmd.parse(message) is not None:
        return False
    if (
        SESSION_ID_FIND.search(message)
        or DATE_FIND.search(message)
        or FAULT_ID_FIND.search(message)
    ):
        return False
    if has_bike_entity(message) or _follows_up(message):
        return False
    if is_vague(message) or not has_question_form(message):
        return False  # "help me please", greetings, bare statements: the local path
    planned = route(message, tool_names, None, locale)
    return planned is None or (knowledge_miss and planned.tool == "search_knowledge")
