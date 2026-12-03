"""Bike/data/safety or general knowledge (D-149 items 1-2): deterministic, no LLM call.

A question is **general** only when nothing ties it to the bike or the rider's data:

- the guard does not refuse it and it is not a memory command;
- the router has no rule for it (`router.route` is None, or it only reached the knowledge
  library), and it holds no session id, date or fault id;
- it holds no bike, data or safety word (`general.bike_terms` of the locale files, en + tr,
  folded, stems unless the word ends in `$`) and has at least `MIN_WORDS` words.

Every doubt resolves to bike, i.e. the unchanged local path: a wrong "general" would send a
question to the cloud, a wrong "bike" only keeps it on the user's own server.
"""

from __future__ import annotations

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
    planned = route(message, tool_names, None, locale)
    return planned is None or (knowledge_miss and planned.tool == "search_knowledge")
