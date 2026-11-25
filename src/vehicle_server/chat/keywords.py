"""Keyword fallback for the tool choice, used when the LLM cannot choose.

The keyword lists live in locale resource files (`locales/<locale>.json`, D-125); this module
holds only the language-independent rules (which tool, which arguments). Matching is
ASCII-folded and case-insensitive, over the union of every locale's keywords.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from importlib import resources
from typing import Any

from vehicle_server.defs import vehicle_catalog

# Turkish letters that NFKD does not split into base + accent.
_FOLD = str.maketrans({"\u0131": "i", "\u0130": "i", "I": "i"})
LOCALES = ("tr", "en")


def normalize(text: str) -> str:
    """Lower-case ASCII fold: dotless i becomes i and diacritics are dropped."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_FOLD).lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def load_locale(locale: str) -> dict[str, tuple[str, ...]]:
    """`{rule id: folded keywords}` of one locale resource file."""
    raw = resources.files("vehicle_server.chat").joinpath("locales", f"{locale}.json")
    data = json.loads(raw.read_text(encoding="utf-8"))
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


def build_rules(locales: tuple[str, ...] = LOCALES) -> tuple[KeywordRule, ...]:
    loaded = [load_locale(locale) for locale in locales]
    return tuple(
        KeywordRule(tuple(word for words in loaded for word in words.get(rule_id, ())), tool, args)
        for rule_id, tool, args in _RULE_SPECS
    )


RULES: tuple[KeywordRule, ...] = build_rules()


def match_keywords(message: str, tool_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    text = normalize(message)
    for rule in RULES:
        if rule.tool in tool_names and any(word in text for word in rule.keywords):
            return rule.tool, dict(rule.arguments)
    return None
