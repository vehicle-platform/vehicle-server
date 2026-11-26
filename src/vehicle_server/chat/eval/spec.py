"""The question set: language-independent expectations plus one locale file of questions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from vehicle_server import i18n

LOCALES = i18n.LOCALES


@dataclass(frozen=True)
class Expectation:
    """One acceptable tool choice. `tool` None means: answer without any tool."""

    tool: str | None
    args: dict[str, re.Pattern[str]] = field(default_factory=dict)
    # argument name -> rank of the ride it must name, by ride start (0 = newest); follow-ups
    ranks: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Item:
    id: str
    topic: str
    question: str
    expect: tuple[Expectation, ...]
    facts: tuple[tuple[str, ...], ...]  # each fact = alternative result names; any one counts
    forbid: tuple[tuple[str, re.Pattern[str]], ...]  # (group, pattern) of the locale
    # ids of earlier questions asked first in the same conversation (multi-turn follow-ups)
    setup: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuestionSet:
    locale: i18n.Locale
    items: tuple[Item, ...]


def _read(*parts: str) -> dict[str, Any]:
    raw = resources.files("vehicle_server.chat.eval").joinpath(*parts)
    data = json.loads(raw.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{'/'.join(parts)} must hold a JSON object")
    return data


def _expectation(raw: dict[str, Any]) -> Expectation:
    args = {key: re.compile(pattern) for key, pattern in raw.get("args", {}).items()}
    return Expectation(raw["tool"], args, dict(raw.get("ranks", {})))


def load(locale: str) -> QuestionSet:
    """Join spec.json with the locale's questions; every spec id needs a question."""
    code = next((known for known in LOCALES if known == locale), None)
    if code is None:
        raise ValueError(f"locale must be one of {LOCALES}")
    spec = _read("spec.json")
    texts = i18n.load_resource("vehicle_server.chat.eval", code, fallback=False)
    questions: dict[str, str] = texts["questions"]
    groups: dict[str, list[str]] = texts["forbidden"]
    items = []
    for raw in spec["items"]:
        if raw["id"] not in questions:
            raise ValueError(f"locale {locale} has no question for {raw['id']}")
        patterns = tuple(
            (group, re.compile(pattern, re.IGNORECASE))
            for group in raw.get("forbid", [])
            for pattern in groups[group]
        )
        items.append(
            Item(
                id=raw["id"],
                topic=raw["topic"],
                question=questions[raw["id"]],
                expect=tuple(_expectation(e) for e in raw["expect"]),
                facts=tuple(tuple(f) for f in raw.get("facts", [])),
                forbid=patterns,
                setup=tuple(raw.get("setup", [])),
            )
        )
    known = {raw["id"] for raw in spec["items"]}
    for raw in spec["items"]:
        if not set(raw.get("setup", [])) <= known:
            raise ValueError(f"{raw['id']} has an unknown setup question")
    extra = set(questions) - {raw["id"] for raw in spec["items"]}
    if extra:
        raise ValueError(f"locale {locale} has questions without a spec: {sorted(extra)}")
    return QuestionSet(code, tuple(items))
