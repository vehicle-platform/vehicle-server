"""Keyword fallback for the tool choice, used when the LLM cannot choose.

The keyword lists live in locale resource files (`locales/<locale>.json`, D-125); this module
holds only the language-independent rules (which tool, which arguments). Matching is
ASCII-folded and case-insensitive, over the union of every locale's keywords.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import Any

from vehicle_server import i18n
from vehicle_server.defs import vehicle_catalog

LOCALES = i18n.LOCALES


def normalize(text: str) -> str:
    """Lower-case ASCII fold shared with the number words (`i18n.fold`)."""
    return i18n.fold(text)


WHOLE_WORD = "$"  # keyword suffix: the keyword must be a whole token, not the stem of a longer word


@cache
def _word_pattern(word: str) -> re.Pattern[str]:
    whole = word.endswith(WHOLE_WORD)
    stem = word.removesuffix(WHOLE_WORD).strip()
    return re.compile(r"\b" + re.escape(stem) + (r"\b" if whole else ""))


def has_word(text: str, words: tuple[str, ...]) -> bool:
    """True when a folded keyword starts at a word boundary of the folded text.

    Turkish attaches suffixes, so a keyword is a stem by default (`hiz` finds `hizim`); a
    keyword ending in `$` is a whole token (`top$` finds `top` but not `toplam`). A keyword
    never matches in the middle of a word.
    """
    return any(_word_pattern(word).search(text) for word in words)


def drop_words(text: str, words: tuple[str, ...]) -> str:
    """The folded text without the given keywords (same matching as `has_word`)."""
    for word in words:
        text = _word_pattern(word).sub(" ", text)
    return text


def load_locale(locale: i18n.Locale) -> dict[str, tuple[str, ...]]:
    """`{rule id: folded keywords}` of one locale resource file."""
    data = i18n.load_chat(locale)
    return {
        rule: tuple(normalize(word) for word in words) for rule, words in data["keywords"].items()
    }


def _series(did_name: str) -> str:
    """`/series` name of a catalog DID; fails at import when the defs lack it (invariant 2)."""
    if did_name not in vehicle_catalog.SIGNALS:
        raise KeyError(f"{did_name} is not in the pinned vehicle-defs catalog")
    return f"did.{did_name}"


@dataclass(frozen=True)
class KeywordRule:
    keywords: tuple[str, ...]
    tool: str
    arguments: dict[str, Any]


# (rule id in the locale files, tool, arguments). Order matters: the first rule with a keyword
# in the message wins. Summary questions map to the stored ride summary (compute_signal_stats
# needs a signal name that only the LLM can pick, except the overheating check, which is
# always the coolant temperature). A missing session_id is filled in by the service.
_RULE_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("faults", "list_fault_catalog", {}),
    ("overheat", "compute_signal_stats", {"signal": _series("COOLANT_TEMP")}),
    ("summary", "get_ride_summary", {}),
    ("sessions", "list_sessions", {"limit": 5}),
)


def build_rules(locales: tuple[i18n.Locale, ...] = LOCALES) -> tuple[KeywordRule, ...]:
    loaded = [load_locale(locale) for locale in locales]
    return tuple(
        KeywordRule(tuple(word for words in loaded for word in words.get(rule_id, ())), tool, args)
        for rule_id, tool, args in _RULE_SPECS
    )


RULES: tuple[KeywordRule, ...] = build_rules()


def match_keywords(message: str, tool_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    text = normalize(message)
    for rule in RULES:
        if rule.tool in tool_names and has_word(text, rule.keywords):
            return rule.tool, dict(rule.arguments)
    return None
