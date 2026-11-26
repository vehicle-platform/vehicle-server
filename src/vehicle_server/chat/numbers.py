"""Number guard (invariant 7): every number in the LLM's answer must come from the tool result.

Numbers are read leniently (Turkish "1.234,5" and "3,5", English "1,234.5" and "3.5"; a
minus counts as a sign only when no digit precedes it, so "2026-11-20" is three unsigned
numbers). An answer number may round a result number to fewer decimals, never invent or
convert one.

Number words (locale-aware, exact, no rounding): with a locale the extractor also reads
Turkish ("tr": sifir..dokuz, on..doksan, yuz, bin, composed like "yuz yirmi uc", "iki bin")
or English ("en": zero..twenty, thirty..ninety, hundred, thousand) words. Words are folded
(lowercase, diacritics removed) before lookup. Rules:

- Only the words of the request locale count ("on the road" is not 10 in "en"; "on" is 10 only
  in "tr").
- Adjacent words that compose validly form ONE number ("yuz yirmi uc" = 123, "iki bin" = 2000,
  "twenty-one" = 21, "one hundred and five" = 105); words that do not compose ("uc bes")
  are separate numbers, each checked on its own.
- A lone "bir"/"one" is the indefinite article ("bir sorun", "one of the stops"), not a number.
  It counts only inside a compound: after hundreds/tens/thousands ("yuz bir", "on bir",
  "twenty-one"), before "hundred"/"thousand" in English ("one hundred"), and in "bir bucuk"
  = 1.5. Turkish "bir yuz"/"bir bin" is not idiomatic: "bir" is dropped, "yuz"/"bin" stand.
- "bucuk" after a number adds 0.5 ("iki bucuk" = 2.5); "yarim" alone is 0.5.
- "a hundred" / "a thousand" are 100 / 1000 ("a" itself is never a number).
- Digits glued to words ("3 bin") are not combined: "3" and "bin" are checked separately,
  which is strict (the answer falls back to the template).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

_NUMBER_RE = re.compile(r"(?<![\d.,])(?P<sign>[-−])?(?P<body>\d+(?:[.,]\d+)*)")
_EPS = 1e-9

Reading = tuple[float, int]  # (signed value, number of decimals as written)

_WORD_RE = re.compile(r"[^\W\d_]+")
_FOLD = str.maketrans("\u0131\u00f6\u00fc\u015f\u00e7\u011f\u00e2\u00ee\u00fb", "iousc" + "gaiu")
_SEPARATOR = {"tr": re.compile(r"[\s\-–]+"), "en": re.compile(r"[\s\-–]+(?:and[\s\-–]+)?")}

# kind: u = unit 1..9, t = tens/teens, h = hundred, m = thousand, half = bucuk, y = yarim
_TR_WORDS: dict[str, tuple[str, float]] = {
    "sifir": ("z", 0),
    "bir": ("u", 1),
    "iki": ("u", 2),
    "uc": ("u", 3),
    "dort": ("u", 4),
    "bes": ("u", 5),
    "alti": ("u", 6),
    "yedi": ("u", 7),
    "sekiz": ("u", 8),
    "dokuz": ("u", 9),
    "on": ("t", 10),
    "yirmi": ("t", 20),
    "otuz": ("t", 30),
    "kirk": ("t", 40),
    "elli": ("t", 50),
    "altmis": ("t", 60),
    "yetmis": ("t", 70),
    "seksen": ("t", 80),
    "doksan": ("t", 90),
    "yuz": ("h", 100),
    "bin": ("m", 1000),
    "bucuk": ("half", 0.5),
    "yarim": ("y", 0.5),
}
_EN_WORDS: dict[str, tuple[str, float]] = {
    "zero": ("z", 0),
    "one": ("u", 1),
    "two": ("u", 2),
    "three": ("u", 3),
    "four": ("u", 4),
    "five": ("u", 5),
    "six": ("u", 6),
    "seven": ("u", 7),
    "eight": ("u", 8),
    "nine": ("u", 9),
    "ten": ("t", 10),
    "eleven": ("t", 11),
    "twelve": ("t", 12),
    "thirteen": ("t", 13),
    "fourteen": ("t", 14),
    "fifteen": ("t", 15),
    "sixteen": ("t", 16),
    "seventeen": ("t", 17),
    "eighteen": ("t", 18),
    "nineteen": ("t", 19),
    "twenty": ("t", 20),
    "thirty": ("t", 30),
    "forty": ("t", 40),
    "fifty": ("t", 50),
    "sixty": ("t", 60),
    "seventy": ("t", 70),
    "eighty": ("t", 80),
    "ninety": ("t", 90),
    "hundred": ("h", 100),
    "thousand": ("m", 1000),
}
_WORDS = {"tr": _TR_WORDS, "en": _EN_WORDS}


def _fold(word: str) -> str:
    return word.replace("\u0130", "i").replace("I", "\u0131").lower().translate(_FOLD)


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

    def accepts(self, kind: str, value: float, locale: str, next_kind: str | None) -> bool:
        if kind == "z":
            return self.empty()  # a zero stands alone
        if kind == "u":
            if self.half or self.has_u:
                return False
            if value == 1 and self.empty():
                # A lone "bir"/"one" is an article; "one hundred/thousand" and "bir bucuk" count.
                return (locale == "en" and next_kind in ("h", "m")) or next_kind == "half"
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


def _word_numbers(text: str, locale: str) -> list[Reading]:
    """Readings of the number words in `text` for `locale` (empty when the locale has none)."""
    vocab = _WORDS.get(locale)
    if vocab is None:
        return []
    tokens = [(m.start(), m.end(), vocab.get(_fold(m.group()))) for m in _WORD_RE.finditer(text)]
    readings: list[Reading] = []
    phrase = _Phrase()
    prev_end = -1

    def flush() -> None:
        nonlocal phrase
        if not phrase.empty():
            readings.append(phrase.reading())
        phrase = _Phrase()

    for index, (start, end, entry) in enumerate(tokens):
        if entry is None and locale == "en" and text[start:end].lower() == "and":
            continue  # "one hundred and five": the separator check validates the gap
        if entry is None:
            flush()
            prev_end = -1
            continue
        kind, value = entry
        if not phrase.empty() and not (
            prev_end >= 0 and _SEPARATOR[locale].fullmatch(text[prev_end:start])
        ):
            flush()
        if kind == "y":  # "yarim": a lone 0.5
            flush()
            readings.append((0.5, 1))
            prev_end = end
            continue
        nxt = tokens[index + 1][2] if index + 1 < len(tokens) else None
        next_kind = nxt[0] if nxt is not None else None
        # "bir"/"one" look-ahead only counts when the next word really follows directly.
        if index + 1 < len(tokens) and not _SEPARATOR[locale].fullmatch(
            text[end : tokens[index + 1][0]]
        ):
            next_kind = None
        if not phrase.accepts(kind, value, locale, next_kind):
            flush()
            if not phrase.accepts(kind, value, locale, next_kind):
                prev_end = -1
                continue  # an article "bir"/"one" or a stray "bucuk": not a number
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


def extract_numbers(text: str, locale: str | None = None) -> list[list[Reading]]:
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


def numbers_grounded(answer: str, result: Any, locale: str | None = None) -> bool:
    """True when every number in `answer` occurs in `result` (rounding allowed for digits).

    With `locale`, number words of that language are checked too (exactly, see module doc).
    """
    known = result_numbers(result)
    return all(
        any(_matches(reading, known) for reading in alternatives)
        for alternatives in extract_numbers(answer, locale)
    )
