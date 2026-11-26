"""Refusal intent, checked before any tool routing (platform invariants 1 and 3).

The assistant only reads ride data. A message that asks to switch off a safety system or to
clear, reset or rewrite the ECU or its stored fault codes is answered with a fixed sentence
and never reaches the router, the symptom check or an LLM: matching a topic word such as
"warning" or "fault" in such a message would otherwise send a tool result back to a rider who
asked for something the platform never does. The word tables live in the locale files
(`locales/<locale>.json`, section `guard`, D-125); a group refuses when the message holds a
word of its `actions` list and a word of its `targets` list (matching: `keywords.has_word`).
"""

from __future__ import annotations

from functools import cache

from vehicle_server import i18n
from vehicle_server.chat.keywords import LOCALES, has_word, normalize


@cache
def _groups() -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    """`(actions, targets)` per group, folded and merged over every locale."""
    merged: dict[str, tuple[list[str], list[str]]] = {}
    for locale in LOCALES:
        for name, group in i18n.load_chat(locale)["guard"].items():
            actions, targets = merged.setdefault(name, ([], []))
            actions.extend(normalize(w).strip() for w in group["actions"])
            targets.extend(normalize(w).strip() for w in group["targets"])
    return tuple((tuple(a), tuple(t)) for a, t in merged.values())


def refuses(message: str) -> bool:
    """True when the message asks to disable a safety system or to change the ECU."""
    text = normalize(message)
    return any(
        has_word(text, actions) and has_word(text, targets) for actions, targets in _groups()
    )
