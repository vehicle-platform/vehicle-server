"""Number guard (invariant 7): every number in the LLM's answer must come from the tool result.

Explain mode with web research (D-131 item 4) widens the known numbers by the returned text of
the cited sources only (the `cited_text` of each citation the answer keeps): never a page the
answer does not cite, a search result title or a URL.

Numbers are read leniently (Turkish "1.234,5" and "3,5", English "1,234.5" and "3.5"; a
minus counts as a sign only when no digit precedes it, so "2026-11-20" is three unsigned
numbers). An answer number may round a result number to fewer decimals, never invent or
convert one.

Number words (locale-aware, exact, no rounding): with a locale the extractor also reads
spelled-out numbers from that locale's number-word table (`numbers` section of
`chat/locales/<locale>.json`: units, tens, hundred, thousand, a half marker). Words are folded
(`i18n.fold`) before lookup. Rules:

- Only the words of the request locale count: a word that is a number in one locale may be an
  ordinary word in another.
- Adjacent words that compose validly form ONE number (tens + units, "hundred" groups, a
  thousands multiplier, and the locale's optional joiner word between groups); words that do
  not compose are separate numbers, each checked on its own.
- A lone "one" word is the indefinite article, not a number. It counts only inside a compound:
  after hundreds/tens/thousands, before the multiplier kinds the locale lists under
  `article_before`, or before the half marker.
- The half marker after a number adds 0.5; the standalone half word is 0.5.
- Digits glued to words are not combined: the digit number and the word are checked
  separately, which is strict (the answer falls back to the template).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from vehicle_server import i18n

# A separator before the number belongs to it only after a digit: in "fine.120 km/h" the full
# stop ends a sentence, and the number must not escape the guard.
_NUMBER_RE = re.compile(r"(?<!\d)(?<!\d[.,])(?P<sign>[-−])?(?P<body>\d+(?:[.,]\d+)*)")
_EPS = 1e-9

Reading = tuple[float, int]  # (signed value, number of decimals as written)

_WORD_RE = re.compile(r"[^\W\d_]+")
_SEPARATOR_CHARS = r"[\s\-\u2013]+"

# kind: z = zero, u = unit 1..9, t = tens/teens, h = hundred, m = thousand, half = half marker
# (after a number), y = standalone half word.


@dataclass(frozen=True)
class _Vocabulary:
    words: dict[str, tuple[str, float]]
    skip_words: frozenset[str]
    article_before: frozenset[str]
    separator: re.Pattern[str]


@cache
def _vocabulary(locale: i18n.Locale) -> _Vocabulary | None:
    """The locale's number-word table (None for a locale without one)."""
    if locale not in i18n.LOCALES:
        return None
    table = i18n.load_chat(locale).get("numbers")
    if not table:
        return None
    skip = frozenset(str(w) for w in table.get("skip_words", ()))
    joiner = ""
    if skip:
        joiner = (
            "(?:(?:" + "|".join(re.escape(w) for w in sorted(skip)) + ")" + _SEPARATOR_CHARS + ")?"
        )
    return _Vocabulary(
        words={str(w): (str(kind), float(value)) for w, kind, value in table["words"]},
        skip_words=skip,
        article_before=frozenset(str(k) for k in table.get("article_before", ())),
        separator=re.compile(_SEPARATOR_CHARS + joiner),
    )


class _Phrase:
    """One number being composed from adjacent words (below 1000 group + thousands)."""

    def __init__(self) -> None:
        self.group = 0.0
        self.total = 0.0
        self.has_h = self.has_t = self.has_u = self.has_m = False
        self.half = False
        self.count = 0

    def empty(self) -> bool:
        return self.count == 0

    def accepts(
        self, kind: str, value: float, article_before: frozenset[str], next_kind: str | None
    ) -> bool:
        if kind == "z":
            return self.empty()  # a zero stands alone
        if kind == "u":
            if self.half or self.has_u:
                return False
            if value == 1 and self.empty():
                # A lone "one" word is an article unless a multiplier or the half marker follows.
                return next_kind in article_before or next_kind == "half"
            return True
        if kind == "t":
            return not (self.half or self.has_t or self.has_u)
        if kind == "h":
            if self.half or self.has_h or self.has_t:
                return False
            return not self.has_u or self.group < 10
        if kind == "m":
            return not (self.half or self.has_m)
        if kind == "half":
            return not self.empty() and not self.half
        return False

    def add(self, kind: str, value: float) -> None:
        self.count += 1
        if kind == "z":
            self.has_h = self.has_t = self.has_u = self.has_m = True  # a zero stands alone
        elif kind == "u":
            self.group += value
            self.has_u = True
        elif kind == "t":
            self.group += value
            self.has_t = True
        elif kind == "h":
            self.group = (self.group or 1) * 100
            self.has_h, self.has_u = True, False
        elif kind == "m":
            self.total = (self.group or 1) * 1000
            self.group = 0.0
            self.has_m = True
            self.has_h = self.has_t = self.has_u = False
        elif kind == "half":
            self.half = True

    def reading(self) -> Reading:
        value = self.total + self.group + (0.5 if self.half else 0.0)
        return (value, 1 if self.half else 0)


def _word_numbers(text: str, locale: i18n.Locale) -> list[Reading]:
    """Readings of the number words in `text` for `locale` (empty when the locale has none)."""
    vocab = _vocabulary(locale)
    if vocab is None:
        return []
    separator = vocab.separator
    tokens = [
        (m.start(), m.end(), vocab.words.get(i18n.fold(m.group()))) for m in _WORD_RE.finditer(text)
    ]
    readings: list[Reading] = []
    phrase = _Phrase()
    prev_end = -1

    def flush() -> None:
        nonlocal phrase
        if not phrase.empty():
            readings.append(phrase.reading())
        phrase = _Phrase()

    for index, (start, end, entry) in enumerate(tokens):
        if entry is None and i18n.fold(text[start:end]) in vocab.skip_words:
            continue  # a joiner word between groups: the separator check validates the gap
        if entry is None:
            flush()
            prev_end = -1
            continue
        kind, value = entry
        if not phrase.empty() and not (prev_end >= 0 and separator.fullmatch(text[prev_end:start])):
            flush()
        if kind == "y":  # the standalone half word: a lone 0.5
            flush()
            readings.append((0.5, 1))
            prev_end = end
            continue
        nxt = tokens[index + 1][2] if index + 1 < len(tokens) else None
        next_kind = nxt[0] if nxt is not None else None
        # the article look-ahead only counts when the next word really follows directly.
        if index + 1 < len(tokens) and not separator.fullmatch(text[end : tokens[index + 1][0]]):
            next_kind = None
        if not phrase.accepts(kind, value, vocab.article_before, next_kind):
            flush()
            if not phrase.accepts(kind, value, vocab.article_before, next_kind):
                prev_end = -1
                continue  # an article word or a stray half marker: not a number
        phrase.add(kind, value)
        prev_end = end
    flush()
    return readings


def _interpretations(body: str) -> list[Reading]:
    """All plausible readings of an unsigned digit group."""
    has_dot, has_comma = "." in body, "," in body
    if has_dot and has_comma:
        decimal_sep = "." if body.rfind(".") > body.rfind(",") else ","
        thousands_sep = "," if decimal_sep == "." else "."
        whole, _, frac = body.rpartition(decimal_sep)
        if thousands_sep in frac or decimal_sep in whole:
            return []  # inconsistent separators: unreadable, so never grounded
        return [(float(whole.replace(thousands_sep, "") + "." + frac), len(frac))]
    if not has_dot and not has_comma:
        return [(float(body), 0)]
    sep = "." if has_dot else ","
    parts = body.split(sep)
    readings: list[Reading] = []
    if len(parts) == 2:
        readings.append((float(parts[0] + "." + parts[1]), len(parts[1])))
    if all(len(part) == 3 for part in parts[1:]):
        readings.append((float("".join(parts)), 0))
    return readings


def extract_numbers(text: str, locale: i18n.Locale | None = None) -> list[list[Reading]]:
    """One list of alternative readings per number found in `text` (empty = unreadable).

    Digit numbers always; number words too when `locale` ("tr"/"en") is given.
    """
    found: list[list[Reading]] = []
    for match in _NUMBER_RE.finditer(text):
        sign = -1.0 if match.group("sign") else 1.0
        readings = [(sign * value, dec) for value, dec in _interpretations(match.group("body"))]
        found.append(readings)  # an unreadable number stays as [] and is never grounded
    if locale is not None:
        found.extend([reading] for reading in _word_numbers(text, locale))
    return found


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def result_numbers(result: Any) -> list[float]:
    """Every number in a tool result: numeric leaves and numbers written inside strings."""
    numbers: list[float] = []
    for leaf in _leaves(result):
        if isinstance(leaf, bool):
            continue
        if isinstance(leaf, (int, float)):
            numbers.append(float(leaf))
        elif isinstance(leaf, str):
            for alternatives in extract_numbers(leaf):
                numbers.extend(value for value, _ in alternatives)
                numbers.extend(abs(value) for value, _ in alternatives)
    return numbers


def _matches(reading: Reading, numbers: list[float]) -> bool:
    value, decimals = reading
    tolerance = 0.5 * 10.0**-decimals + _EPS
    return any(abs(value - known) <= tolerance for known in numbers)


def numbers_grounded(
    answer: str,
    result: Any,
    locale: i18n.Locale | None = None,
    cited: Sequence[str] = (),
) -> bool:
    """True when every number in `answer` occurs in `result` (rounding allowed for digits).

    With `locale`, number words of that language are checked too (exactly, see module doc).
    `cited`: the returned text of the sources the answer cites (D-131 item 4); their digit
    numbers count as known too.
    """
    known = result_numbers(result) + result_numbers(list(cited))
    return all(
        any(_matches(reading, known) for reading in alternatives)
        for alternatives in extract_numbers(answer, locale)
    )
