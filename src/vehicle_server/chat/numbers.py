"""Number guard (invariant 7): every number in the LLM's answer must come from the tool result.

Numbers are read leniently (Turkish "1.234,5" and "3,5", English "1,234.5" and "3.5"; a
minus counts as a sign only when no digit precedes it, so "2026-11-20" is three unsigned
numbers). An answer number may round a result number to fewer decimals, never invent or
convert one.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

_NUMBER_RE = re.compile(r"(?<![\d.,])(?P<sign>[-−])?(?P<body>\d+(?:[.,]\d+)*)")
_EPS = 1e-9

Reading = tuple[float, int]  # (signed value, number of decimals as written)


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


def extract_numbers(text: str) -> list[list[Reading]]:
    """One list of alternative readings per number found in `text` (empty = unreadable)."""
    found: list[list[Reading]] = []
    for match in _NUMBER_RE.finditer(text):
        sign = -1.0 if match.group("sign") else 1.0
        readings = [(sign * value, dec) for value, dec in _interpretations(match.group("body"))]
        found.append(readings)  # an unreadable number stays as [] and is never grounded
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


def numbers_grounded(answer: str, result: Any) -> bool:
    """True when every number in `answer` occurs in `result` (rounding allowed)."""
    known = result_numbers(result)
    return all(
        any(_matches(reading, known) for reading in alternatives)
        for alternatives in extract_numbers(answer)
    )
