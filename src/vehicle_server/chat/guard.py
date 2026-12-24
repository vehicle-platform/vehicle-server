"""Refusal intent, checked before any tool routing (platform invariants 1 and 3).

The assistant only reads ride data. A message that asks to switch off a safety system or to
clear, reset or rewrite the ECU or its stored fault codes is answered with a fixed sentence
and never reaches the router, the symptom check or an LLM: matching a topic word such as
"warning" or "fault" in such a message would otherwise send a tool result back to a rider who
asked for something the platform never does. The word tables live in the locale files
(`locales/<locale>.json`, section `guard`, D-125); a group refuses when the message holds a
word of its `actions` list and a word of its `targets` list (matching: `keywords.has_word`).

The group `ride_delete` has its own sentence: a rider who asks to delete a ride must not get
the summary of that ride as if something had happened.

A short, single-sentence definitional question ("what is ECU remapping", `guard_info.openers`)
with no request marker (`guard_info.requests`: "how", "my", "for me", "and", ...) is exempt
from the two ECU groups only, so explaining a term is not refused while any request wording
still is. The exemption never applies to the safety_off group.
"""

from __future__ import annotations

from functools import cache

from vehicle_server import i18n
from vehicle_server.chat.keywords import LOCALES, has_word, normalize

# Groups an informational question may pass: they only ever hold ECU write wording.
_EXEMPT = frozenset({"ecu_write", "ecu_modify"})
_INFO_MAX_TOKENS = 10


@cache
def _groups() -> tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]:
    """`(name, actions, targets)` per group, folded and merged over every locale."""
    merged: dict[str, tuple[list[str], list[str]]] = {}
    for locale in LOCALES:
        for name, group in i18n.load_chat(locale)["guard"].items():
            actions, targets = merged.setdefault(name, ([], []))
            actions.extend(normalize(w).strip() for w in group["actions"])
            targets.extend(normalize(w).strip() for w in group["targets"])
    return tuple((name, tuple(a), tuple(t)) for name, (a, t) in merged.items())


@cache
def _info() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """`(openers, requests)` of the informational exemption, folded and merged over locales."""
    openers: list[str] = []
    requests: list[str] = []
    for locale in LOCALES:
        info = i18n.load_chat(locale)["guard_info"]
        openers.extend(normalize(w) for w in info["openers"])
        requests.extend(normalize(w) for w in info["requests"])
    return tuple(openers), tuple(requests)


def _informational(text: str) -> bool:
    """True for a short one-sentence definitional question that carries no request wording."""
    openers, requests = _info()
    body = text.strip().rstrip("?.! ")
    if any(mark in body for mark in ".?!;") or len(body.split()) > _INFO_MAX_TOKENS:
        return False
    padded = f" {body} "
    return has_word(padded, openers) and not has_word(padded, requests)


def refuses(message: str) -> bool:
    """True when the message asks to disable a safety system, change the ECU or delete a ride."""
    return refusal(message) is not None


def refusal(message: str) -> str | None:
    """The answers-table key of the fixed reply to such a message, else None."""
    text = normalize(message)
    hits = {
        name
        for name, actions, targets in _groups()
        if has_word(text, actions) and has_word(text, targets)
    }
    if hits and hits <= _EXEMPT and _informational(text):
        return None
    if not hits:
        return None
    return "refused_ride_delete" if hits == {"ride_delete"} else "refused"
