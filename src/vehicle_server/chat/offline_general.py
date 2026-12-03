"""Guard for a best-effort offline answer to a general question (D-149 item 2, amended).

When the cloud is unavailable (user switch off, no key, no network, provider error) the LOCAL
model may still answer a general-knowledge question, but only through this guard: a short system
prompt (`answers.general_offline_system`: say "I don't know" if unsure, no numbers/dates/names
the question does not hold) plus a deterministic post-check. The check cannot tell a true
answer from a false one; it only removes the answer shapes a small model gets wrong most often
(invented figures, dates and names) and the obvious defects. An accepted answer carries the
localised note `answers.general_offline_note`. Anything else falls back to the fixed
"not available offline" sentence.

Known limits (by design, documented): a capitalised proper noun that opens a sentence is not
checked (no dictionary to tell it from a common word); number words ("three") are not checked;
a fluent, plausible, wrong common-noun answer passes. The local model's correctness is
measured by hand (`vehicle-server general-eval`), never assumed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

from vehicle_server import i18n
from vehicle_server.chat import answers
from vehicle_server.chat.keywords import normalize

DEFAULT_MAX_CHARS = 400
MAX_TOKENS = 160  # generation cap of the local call
CHECKS = ("numbers", "names")  # the configurable checks; the rest always apply

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W\d_][\w'’-]*")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
_OPENER_TAIL = re.compile(r"(?:^|[.!?…:\n]\s*|[\"“(\[*•-]\s*)$")


@dataclass(frozen=True)
class GuardConfig:
    """`checks` is a subset of `CHECKS`; length, the output filter and the contradiction check
    are not optional."""

    max_chars: int = DEFAULT_MAX_CHARS
    checks: frozenset[str] = frozenset(CHECKS)

    @classmethod
    def parse(cls, max_chars: int, checks: str) -> GuardConfig:
        names = frozenset(c.strip() for c in checks.split(",") if c.strip())
        unknown = names - set(CHECKS)
        if unknown:
            raise ValueError(f"unknown offline-general check: {sorted(unknown)}; one of {CHECKS}")
        return cls(max_chars=max_chars, checks=names)


@cache
def _words(key: str) -> frozenset[str]:
    out: set[str] = set()
    for locale in i18n.LOCALES:
        out.update(normalize(w).strip() for w in i18n.load_chat(locale)["general"][key])
    return frozenset(out)


def _number_set(text: str) -> set[str]:
    return {n.replace(",", ".") for n in _NUMBER.findall(text)}


def _base(token: str) -> str:
    """`Paris'in` -> `paris`: the stem before a Turkish apostrophe suffix, folded."""
    return normalize(re.split(r"['’]", token, maxsplit=1)[0])


def _same_word(a: str, b: str) -> bool:
    if a == b:
        return True
    shared = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        shared += 1
    return shared >= 4 and shared >= min(len(a), len(b)) - 1


def _novel_numbers_or_dates(answer: str, question: str) -> bool:
    if _number_set(answer) - _number_set(question):
        return True
    asked = {_base(w) for w in _WORD.findall(question)}
    dates = _words("date_words")
    return any(
        _base(w) in dates and not any(_same_word(_base(w), q) for q in asked)
        for w in _WORD.findall(answer)
    )


def _novel_names(answer: str, question: str) -> bool:
    asked = [_base(w) for w in _WORD.findall(question)]
    for found in _WORD.finditer(answer):
        token = found.group(0)
        stem = token.split("'")[0].split("’")[0]
        acronym = len(stem) >= 2 and stem.isupper()
        capital = stem[:1].isupper() and stem != "I"
        opens_sentence = _OPENER_TAIL.search(answer[: found.start()]) is not None
        if not (acronym or (capital and not opens_sentence)):
            continue
        base = _base(token)
        if base in _words("date_words"):
            continue  # judged by the date check
        if not any(_same_word(base, q) for q in asked):
            return True
    return False


def _sentences(answer: str) -> list[list[str]]:
    out = []
    for part in _SENTENCE_END.split(answer):
        text = normalize(part).replace("n't", " not")
        words = re.findall(r"[a-z0-9]+", text)
        if words:
            out.append(words)
    return out


def _contradicts(answer: str) -> bool:
    """Trivial self-contradiction: "Yes ..." with "No ...", or one sentence and the same
    sentence with its negation added or removed."""
    sentences = _sentences(answer)
    firsts = {s[0] for s in sentences}
    if firsts & _words("yes_words") and firsts & _words("no_words"):
        return True
    negations = _words("negations")
    for i, a in enumerate(sentences):
        core_a = [w for w in a if w not in negations]
        for b in sentences[i + 1 :]:
            core_b = [w for w in b if w not in negations]
            neg_a = len(a) != len(core_a)
            neg_b = len(b) != len(core_b)
            if core_a and core_a == core_b and neg_a != neg_b:
                return True
    return False


def check(answer: str, question: str, locale: i18n.Locale, config: GuardConfig) -> str | None:
    """None when the answer may be shown; else the first rejection reason:
    `empty`, `length`, `filter`, `numbers`, `names`, `contradiction`."""
    text = answer.strip()
    if not text:
        return "empty"
    if len(text) > config.max_chars:
        return "length"
    if not answers.general_ok(text, locale):
        return "filter"
    if "numbers" in config.checks and _novel_numbers_or_dates(text, question):
        return "numbers"
    if "names" in config.checks and _novel_names(text, question):
        return "names"
    if _contradicts(text):
        return "contradiction"
    return None


def with_note(answer: str, locale: i18n.Locale) -> str:
    return f"{answer.strip()}\n\n{answers.fixed('general_offline_note', locale)}"


def messages(question: str, locale: i18n.Locale) -> list[dict[str, str]]:
    """The whole prompt of the local call: system prompt and the question, nothing else."""
    return [
        {"role": "system", "content": answers.fixed("general_offline_system", locale)},
        {"role": "user", "content": question},
    ]
