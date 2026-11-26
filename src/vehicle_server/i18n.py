"""Locale resource loader for server-side rider texts (D-125).

Every user-facing string lives in `src/vehicle_server/locales/<locale>.json` (packaged with
the wheel); English (`en`) is the default locale. Unknown locales fall back to `en`.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from typing import Any, Literal

Locale = Literal["en", "tr"]
LOCALES: tuple[str, ...] = ("en", "tr")
DEFAULT_LOCALE: Locale = "en"


def resolve_locale(locale: str | None) -> str:
    """Normalizes a locale string to a supported code, defaulting to English."""
    if locale in LOCALES:
        return locale
    return DEFAULT_LOCALE


@cache
def load(locale: str = DEFAULT_LOCALE) -> dict[str, Any]:
    """Loads one locale resource file (`en` fallback for unknown codes)."""
    code = resolve_locale(locale)
    raw = resources.files("vehicle_server").joinpath("locales", f"{code}.json")
    data: dict[str, Any] = json.loads(raw.read_text(encoding="utf-8"))
    return data
