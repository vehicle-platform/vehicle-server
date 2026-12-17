"""The question set: language-independent expectations plus one locale file of questions."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from vehicle_server import i18n

log = logging.getLogger(__name__)

LOCALES = i18n.LOCALES

_KNOWN_SPEC_KEYS = frozenset({"items"})
_KNOWN_ITEM_KEYS = frozenset(
    {"id", "topic", "expect", "facts", "forbid", "setup", "conversation", "turn", "cite"}
)
_KNOWN_EXPECT_KEYS = frozenset({"tool", "args", "ranks"})
_KNOWN_LOCALE_KEYS = frozenset({"locale", "questions", "forbidden"})

# A `cite` target names an acceptable cited source of a knowledge answer (T84): a fault id
# (`ENG-001`, exact) or `#<section>` (the source id ends with that section, any document). An
# empty `cite` list asks for no source at all (an out-of-library question). Absent: not scored.
CITE_SECTION_PREFIX = "#"

# A `facts` alternative `label:<name>` asks for a fixed locale sentence instead of a number.
LABEL_PREFIX = "label:"
LABEL_FACTS = frozenset({"stop"})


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
    # scored multi-turn conversation id and 1-based turn index (mutually exclusive with `setup`)
    conversation: str | None = None
    turn: int | None = None
    # acceptable cited sources (any one counts); () = no source expected; None = not scored
    cite: tuple[str, ...] | None = None


@dataclass(frozen=True)
class QuestionSet:
    locale: i18n.Locale
    items: tuple[Item, ...]
    suite: str = "dev"


def _read(*parts: str) -> dict[str, Any]:
    raw = resources.files("vehicle_server.chat.eval").joinpath(*parts)
    data = json.loads(raw.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{'/'.join(parts)} must hold a JSON object")
    return data


def _read_path(path: Path) -> dict[str, Any]:
    """An external JSON file; a missing, unreadable or malformed file is a ValueError."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read external eval file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return data


def _warn_unknown(obj: dict[str, Any], known: frozenset[str], context: str) -> None:
    extra = sorted(set(obj) - known)
    if extra:
        log.warning("ignoring unknown field(s) in %s: %s", context, ", ".join(extra))


def _resolve_code(locale: str) -> i18n.Locale:
    code = next((known for known in LOCALES if known == locale), None)
    if code is None:
        raise ValueError(f"locale must be one of {LOCALES}")
    return code


def _expectation(
    raw: dict[str, Any], *, warn_unknown: bool = False, context: str = ""
) -> Expectation:
    if warn_unknown:
        _warn_unknown(raw, _KNOWN_EXPECT_KEYS, context)
    args = {key: re.compile(pattern) for key, pattern in raw.get("args", {}).items()}
    return Expectation(raw["tool"], args, dict(raw.get("ranks", {})))


def _forbid_patterns(
    raw: dict[str, Any],
    groups: dict[str, list[str]],
    *,
    allow_missing_group: bool,
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for group in raw.get("forbid", []):
        if group not in groups:
            if allow_missing_group:
                log.warning("ignoring unknown forbid group %r in item %s", group, raw["id"])
                continue
            raise KeyError(group)
        for pattern in groups[group]:
            patterns.append((group, re.compile(pattern, re.IGNORECASE)))
    return tuple(patterns)


def _parse_conversation(raw: dict[str, Any], item_id: str) -> tuple[str | None, int | None]:
    raw_conv = raw.get("conversation")
    raw_turn = raw.get("turn")
    if (raw_conv is None) != (raw_turn is None):
        raise ValueError(f"{item_id} must set both `conversation` and `turn` or neither")
    if raw_conv is None:
        return None, None
    if not isinstance(raw_conv, str) or not raw_conv.strip():
        raise ValueError(f"{item_id} has an invalid `conversation` id")
    if isinstance(raw_turn, bool) or not isinstance(raw_turn, int) or raw_turn < 1:
        raise ValueError(f"{item_id} has an invalid `turn` (must be int >= 1)")
    if raw.get("setup"):
        raise ValueError(f"{item_id} cannot combine `conversation` with `setup`")
    return raw_conv.strip(), raw_turn


def _parse_cite(raw: dict[str, Any], item_id: str) -> tuple[str, ...] | None:
    if "cite" not in raw:
        return None
    targets = raw["cite"]
    if not isinstance(targets, list) or not all(
        isinstance(t, str) and t.strip() and t.strip() != CITE_SECTION_PREFIX for t in targets
    ):
        raise ValueError(f"{item_id} has an invalid `cite` (a list of non-empty source ids)")
    return tuple(t.strip() for t in targets)


def _validate_conversations(items: list[Item]) -> None:
    conv_turns: dict[str, list[int]] = {}
    for item in items:
        if item.conversation is not None and item.turn is not None:
            conv_turns.setdefault(item.conversation, []).append(item.turn)
    for conv_id, turns in conv_turns.items():
        if sorted(turns) != list(range(1, len(turns) + 1)):
            raise ValueError(
                f"conversation {conv_id!r} must have contiguous 1-based turns, got {turns}"
            )


def _build_question_set(
    code: i18n.Locale,
    spec: dict[str, Any],
    texts: dict[str, Any],
    *,
    suite: str,
    warn_unknown: bool,
) -> QuestionSet:
    if warn_unknown:
        _warn_unknown(spec, _KNOWN_SPEC_KEYS, f"{suite} spec")
        _warn_unknown(texts, _KNOWN_LOCALE_KEYS, f"{suite} locale {code}")
    questions: dict[str, str] = texts["questions"]
    groups: dict[str, list[str]] = texts.get("forbidden", {})
    raw_items: list[dict[str, Any]] = spec["items"]
    items = []
    for raw in raw_items:
        item_id = str(raw["id"])
        if warn_unknown:
            _warn_unknown(raw, _KNOWN_ITEM_KEYS, f"{suite} item {item_id}")
        if item_id not in questions:
            raise ValueError(f"locale {code} has no question for {item_id}")
        patterns = _forbid_patterns(raw, groups, allow_missing_group=warn_unknown)
        expects = tuple(
            _expectation(e, warn_unknown=warn_unknown, context=f"{suite} item {item_id} expect")
            for e in raw["expect"]
        )
        conv, turn = _parse_conversation(raw, item_id)
        for alternatives in raw.get("facts", []):
            for name in alternatives:
                if name.startswith(LABEL_PREFIX) and name[len(LABEL_PREFIX) :] not in LABEL_FACTS:
                    raise ValueError(f"{item_id} has an unknown label fact {name!r}")
        items.append(
            Item(
                id=item_id,
                topic=str(raw["topic"]),
                question=questions[item_id],
                expect=expects,
                facts=tuple(tuple(f) for f in raw.get("facts", [])),
                forbid=patterns,
                setup=tuple(raw.get("setup", [])),
                conversation=conv,
                turn=turn,
                cite=_parse_cite(raw, item_id),
            )
        )
    known = {str(raw["id"]) for raw in raw_items}
    for raw in raw_items:
        if not set(raw.get("setup", [])) <= known:
            raise ValueError(f"{raw['id']} has an unknown setup question")
    _validate_conversations(items)
    extra = set(questions) - known
    if extra:
        raise ValueError(f"locale {code} has questions without a spec: {sorted(extra)}")
    return QuestionSet(code, tuple(items), suite=suite)


def load(locale: str) -> QuestionSet:
    """Join built-in dev spec.json with the locale's questions; every spec id needs a question."""
    code = _resolve_code(locale)
    spec = _read("spec.json")
    texts = i18n.load_resource("vehicle_server.chat.eval", code, fallback=False)
    return _build_question_set(code, spec, texts, suite="dev", warn_unknown=False)


def load_external(
    locale: str,
    spec_path: Path,
    locales_dir: Path,
    *,
    suite: str = "heldout",
) -> QuestionSet:
    """Load an external eval spec + locale file at runtime; unknown fields warn and are ignored.

    A missing or invalid spec path, an empty item list or a broken item raises ValueError
    (never an empty suite).
    """
    code = _resolve_code(locale)
    spec = _read_path(spec_path)
    texts = _read_path(locales_dir / f"{code}.json")
    if not isinstance(spec.get("items"), list) or not spec["items"]:
        raise ValueError(f"{spec_path} must hold a non-empty `items` list")
    if not isinstance(texts.get("questions"), dict):
        raise ValueError(f"{locales_dir / f'{code}.json'} must hold a `questions` object")
    try:
        return _build_question_set(code, spec, texts, suite=suite, warn_unknown=True)
    except (KeyError, TypeError, re.error) as exc:
        raise ValueError(f"invalid external eval spec {spec_path}: {exc!r}") from exc
