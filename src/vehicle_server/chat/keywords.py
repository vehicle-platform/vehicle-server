"""Keyword fallback for the tool choice (Turkish + English), used when the LLM cannot choose."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

# Turkish letters that NFKD does not split into base + accent.
_FOLD = str.maketrans({"ı": "i", "İ": "i", "I": "i"})


def normalize(text: str) -> str:
    """Lower-case ASCII fold: "Arıza" -> "ariza", "Sürüş" -> "surus"."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_FOLD).lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


@dataclass(frozen=True)
class KeywordRule:
    keywords: tuple[str, ...]
    tool: str
    arguments: dict[str, Any]


# Order matters: the first rule with a keyword in the message wins. Stats and summary
# questions map to the stored ride summary (compute_signal_stats needs a signal name that
# only the LLM can pick). A missing session_id is filled in by the service.
RULES: tuple[KeywordRule, ...] = (
    KeywordRule(
        ("ariza", "fault", "hata kodu", "dtc", "check engine", "motor lambasi"),
        "list_fault_catalog",
        {},
    ),
    KeywordRule(
        (
            "son surus",
            "son yolculuk",
            "last ride",
            "latest ride",
            "ozet",
            "summary",
            "istatistik",
            "statistic",
            "stats",
        ),
        "get_ride_summary",
        {},
    ),
    KeywordRule(
        ("oturum", "session", "surus listesi", "gecmis", "history", "kac surus", "how many rides"),
        "list_sessions",
        {"limit": 5},
    ),
)


def match_keywords(message: str, tool_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    text = normalize(message)
    for rule in RULES:
        if rule.tool in tool_names and any(word in text for word in rule.keywords):
            return rule.tool, dict(rule.arguments)
    return None
