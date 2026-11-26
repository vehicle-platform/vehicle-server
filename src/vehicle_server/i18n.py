"""Locale resource loader for server-side texts (D-125).

Every user-facing string lives in a `locales/<locale>.json` resource file packaged with the
wheel; English (`en`) is the default locale and the per-key fallback. This module is the one
place that reads such files, so the main texts (`vehicle_server/locales`), the chat tables
(`vehicle_server.chat`) and the eval questions (`vehicle_server.chat.eval`) share one loader.

Locale rule: an HTTP query parameter is typed `Locale` (an unknown code gets `422`), the
`/chat` body field follows the same rule, and internal code takes an already validated
`Locale`. `resolve_locale` exists only for the loader's last line of defence.
"""

from __future__ import annotations

import json
import unicodedata
from functools import cache
from importlib import resources
from typing import Any, Literal

Locale = Literal["en", "tr"]
LOCALES: tuple[Locale, ...] = ("en", "tr")
DEFAULT_LOCALE: Locale = "en"
MAIN_PACKAGE = "vehicle_server"
CHAT_PACKAGE = "vehicle_server.chat"


def resolve_locale(locale: str | None) -> Locale:
    """Normalizes a locale string to a supported code, defaulting to English."""
    if locale == "tr":
        return "tr"
    return DEFAULT_LOCALE


def _read(package: str, code: str) -> dict[str, Any]:
    raw = resources.files(package).joinpath("locales", f"{code}.json")
    data: dict[str, Any] = json.loads(raw.read_text(encoding="utf-8"))
    return data


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """`over` on top of `base`, key by key (nested dicts merge, other values replace)."""
    out = dict(base)
    for key, value in over.items():
        current = out.get(key)
        out[key] = (
            _merge(current, value)
            if isinstance(current, dict) and isinstance(value, dict)
            else value
        )
    return out


@cache
def load_resource(
    package: str, locale: str = DEFAULT_LOCALE, fallback: bool = True
) -> dict[str, Any]:
    """Loads `<package>/locales/<locale>.json` (`en` for an unknown code).

    With `fallback` (the default) a key the locale lacks is taken from `en`, so a missing
    translation shows English instead of raising. Eval question sets pass `fallback=False`:
    a missing question there is an error, not something to paper over.
    """
    code = resolve_locale(locale)
    data = _read(package, code)
    if fallback and code != DEFAULT_LOCALE:
        return _merge(_read(package, DEFAULT_LOCALE), data)
    return data


def load(locale: str = DEFAULT_LOCALE) -> dict[str, Any]:
    """The main resource file (rider texts, notifications, alerts, templates, assistant)."""
    return load_resource(MAIN_PACKAGE, locale)


def load_chat(locale: str = DEFAULT_LOCALE) -> dict[str, Any]:
    """The chat resource file (system prompt, keywords, routes, answers, number words, ...)."""
    return load_resource(CHAT_PACKAGE, locale)


def get(path: str, locale: str = DEFAULT_LOCALE, package: str = MAIN_PACKAGE) -> Any:
    """The value at a dotted `path` with the per-key `en` fallback; `KeyError` if `en` lacks it."""
    node: Any = load_resource(package, locale)
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(path)
        node = node[part]
    return node


def format_decimal(value: float, decimals: int, locale: str, strip: bool = False) -> str:
    """The one number formatter: fixed decimals, optional trailing-zero strip, locale separator."""
    text = f"{value:.{decimals}f}"
    if strip and "." in text:
        text = text.rstrip("0").rstrip(".")
    sep = str(get("rider.decimal", locale))
    return text.replace(".", sep) if sep != "." else text


@cache
def _fold_table() -> dict[int, str]:
    """Letters that NFKD does not split into base + accent, from the chat `fold` tables."""
    table: dict[int, str] = {}
    for locale in LOCALES:
        for pair in load_chat(locale).get("fold", []):
            table[ord(pair[0])] = str(pair[1])
    return table


def fold(text: str) -> str:
    """Lower-case ASCII fold shared by keyword matching and number words."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_fold_table()).lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))
