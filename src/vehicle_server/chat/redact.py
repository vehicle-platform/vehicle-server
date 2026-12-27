"""Redaction of everything that leaves the server for a cloud LLM (D-149 item 3, D-076).

Pure: standard library plus the position-name rule of the defs (`vehicle_server.position`).
`RedactingProvider` (providers/redacting.py) runs `redact_text` over every outbound string of
every cloud provider (tool choice, phrasing, explain mode, web research), so a new call site
cannot forget it. Two layers:

1. `scrub_result`: a tool result loses every position-named field (the defs rule, never a name
   list of ours), trace-like fields (tracks, polylines), address and place fields and identifier
   fields before it can reach a cloud prompt. The values it dropped are remembered for this
   request (`REMEMBER`), so the same number or place name is also removed when it appears again
   in free text (the rider's question, a memory fact, a model-written line).
2. `redact_text`: pattern redaction of coordinates (decimal, labelled, DMS, NMEA, geo URIs, map
   links, plus codes), addresses, VIN, e-mail, phone numbers, ride/session ids and key-like
   tokens, plus the remembered literals.

The patterns lean to over-redaction: a lone decimal with four or more places inside the
coordinate range is removed even when it is not a position. A leak costs more than a lost digit.
What was removed is counted by kind and logged without content (`log_removed`).
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable
from contextvars import ContextVar
from typing import Any

from vehicle_server.position import is_position_name

log = logging.getLogger(__name__)

# Literals (position values, place names) and identifiers (user name, device id) known for the
# current request; set by the chat service / API, read by `redact_text`.
REMEMBER: ContextVar[set[str] | None] = ContextVar("redact_remember", default=None)
IDENTIFIERS: ContextVar[frozenset[str]] = ContextVar("redact_identifiers", default=frozenset())

# D-149 follow-up: the per-user "full numbers" option turns off ONLY the lone-decimal heuristic
# (`_SINGLE`); every position, place, id and trace rule stays on. Set around the general-question
# cloud call by the chat service.
FULL_NUMBERS: ContextVar[bool] = ContextVar("redact_full_numbers", default=False)

PLACEHOLDER = "[removed]"

# Result keys, matched on lowercase tokens split at non-alphanumerics (and camelCase).
PLACE_TOKENS = frozenset(
    {
        "address",
        "street",
        "road",
        "city",
        "town",
        "district",
        "neighbourhood",
        "neighborhood",
        "suburb",
        "postcode",
        "zip",
        "place",
        "poi",
        "country",
        "region",
        "county",
        "province",
        "locality",
        "geocode",
        "waypoint",
        "waypoints",
        "destination",
        "origin",
    }
)
TRACE_TOKENS = frozenset(
    {
        "track",
        "trace",
        "polyline",
        "route",
        "path",
        "breadcrumb",
        "breadcrumbs",
        "trajectory",
        "gps",
        "gnss",
        "fixes",
        "nmea",
        "geometry",
        "coordinates",
        "coordinate",
    }
)
IDENTIFIER_TOKENS = frozenset(
    {
        "vin",
        "user",
        "username",
        "account",
        "owner",
        "email",
        "phone",
        "msisdn",
        "device",
        "serial",
        "imei",
        "password",
        "token",
        "secret",
    }
)
_KEY_SPLIT = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[^A-Za-z0-9]+")


def _key_tokens(name: str) -> set[str]:
    return {t.lower() for t in _KEY_SPLIT.split(name) if t}


def _key_kind(name: str) -> str | None:
    """Why a result field must not reach a cloud prompt (None: it may)."""
    if is_position_name(name):
        return "position"
    tokens = _key_tokens(name)
    if tokens & TRACE_TOKENS:
        return "trace"
    if tokens & PLACE_TOKENS:
        return "place"
    if tokens & IDENTIFIER_TOKENS:
        return "identifier"
    return None


# ---------------------------------------------------------------- text patterns

# A number starts here: not inside a longer one. Letters and punctuation may touch it
# ("N10.1234", "stopped.10.1234"), since a glued coordinate is still a coordinate.
_START = r"(?<!\d)(?<!\d[.,])"
_NUM = r"[-+]?\d+(?:[.,]\d+)?"
_DEG = "[°º˚]"
_LABELS = (
    r"lat(?:itude)?|lon(?:g|gitude)?|lng|enlem|boylam|altitude|alt|height|elevation|"
    r"rak[ıi]m|y[üu]kseklik|hmsl|ecef(?:_?[xyz])?"
)
_GEO_URL = re.compile(
    r"(?:geo:|(?:https?://)?(?:[\w-]+\.)*"
    r"(?:google\.[a-z.]+/maps|maps\.google\.[a-z.]+|maps\.app\.goo\.gl|goo\.gl/maps|"
    r"openstreetmap\.org|osm\.org|maps\.apple\.com|bing\.com/maps|waze\.com|"
    r"yandex\.[a-z]+/maps|what3words\.com|here\.com/map|wego\.here\.com)"
    r")[^\s<>\"']*",
    re.IGNORECASE,
)
_PLUS_CODE = re.compile(
    r"(?<![\w+])(?:[23456789CFGHJMPQRVWX]{8}\+[23456789CFGHJMPQRVWX]{2,}"
    r"|[23456789CFGHJMPQRVWX]{4,6}\+[23456789CFGHJMPQRVWX]{2,3})(?![\w+])"
)
# Degrees, with decimals or minutes and seconds. A temperature (degree sign, then C or F) stays:
# "is 105 °C normal?" is a question about the bike.
_TEMPERATURE = r"(?!\s*(?:C|F|Celsius|Fahrenheit)\b)"
_DMS = re.compile(
    rf"(?:(?<![^\W\d_])[NSEW]\s*)?[-+]?\d{{1,3}}(?:[.,]\d+)?\s*{_DEG}{_TEMPERATURE}\s*"
    r"(?:\d{1,2}(?:[.,]\d+)?\s*['′’]\s*)?"
    rf"(?:\d{{1,2}}(?:[.,]\d+)?\s*(?:\"|″|”|''|’’)\s*)?(?:[NSEW]\b)?"
    r"|\b\d{1,3}\s*d(?:eg)?\s*\d{1,2}\s*m(?:in)?\s*(?:\d{1,2}(?:[.,]\d+)?\s*s(?:ec)?\s*)?[NSEW]\b",
    re.IGNORECASE,
)
_NMEA = re.compile(r"\b\d{4,5}\.\d+\s*,\s*[NS]\s*,\s*\d{5,6}\.\d+\s*,\s*[EW]\b")
_LABELLED = re.compile(
    rf"(?<![^\W_])(?:{_LABELS})[\"']?\s*(?:[:=]\s*|\s+)(?:[NSEW]\s*)?{_NUM}"
    rf"(?:\s*(?:{_DEG}|deg(?:rees)?|m(?:eters?|etres?)?\b|ft\b|feet\b))?",
    re.IGNORECASE,
)
_PAIR = re.compile(
    _START + r"[-+]?\d{1,3}[.,]\d{3,}\s*[°º]?\s*[NSEW]?\s*(?:[;,/_]|\s)\s*(?:[NSEW]\s*)?"
    r"[-+]?\d{1,3}[.,]\d{3,}(?:\s*[°º])?(?:\s*[NSEW]\b)?(?!\d|[.,]\d)"
)
_HEMI = re.compile(_START + r"\d{1,3}[.,]\d{2,}\s*[°º]?\s*[NSEW]\b")
_SINGLE = re.compile(_START + r"[-+]?\d{1,3}[.,]\d{4,}")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(
    _START + r"\+\d[\d\s().-]{7,}\d(?!\d)"
    rf"|{_START}" + r"\(?0\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\d)"
    rf"|{_START}" + r"\(?\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
    rf"|{_START}" + r"\d{3}[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
_VIN = re.compile(
    r"\b(?=[A-HJ-NPR-Z0-9]*\d)(?=[A-HJ-NPR-Z0-9]*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{17}\b",
    re.IGNORECASE,
)
_SESSION = re.compile(r"\b\d{8}-\d{6}-[0-9a-f]{4}\b", re.IGNORECASE)
_UUID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
_PRINCIPAL = re.compile(r"\b(?:user|device|vehicle):[\w.-]+", re.IGNORECASE)
_ID_FIELD = re.compile(
    r"\b(?:device|user|account|vehicle|session|ride)[ _-]?(?:id|name)\s*[:=]\s*[\"']?[\w.@-]+",
    re.IGNORECASE,
)
_SECRET = re.compile(r"(?<![\w-])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{32,}(?![\w-])")
_NAME = r"[^\W\d_][\w'’.-]*"
_ADDRESS = re.compile(
    rf"\b\d{{1,5}}[A-Za-z]?\s+(?:{_NAME}\s+){{0,3}}"
    r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|way|court|ct|square|sq)\b\.?"
    rf"|\b(?:{_NAME}\s+){{1,3}}(?:Street|Avenue|Road|Boulevard|Lane|Drive|Square)\b"
    rf"|\b{_NAME}\s+(?:mahallesi|mahalle|mah\.?|sokağı|sokak|sk\.?|caddesi|cadde|cd\.?|"
    r"bulvarı|bulvar|blv\.?)(?:\s+no\s*[:.]?\s*\d+(?:/\d+)?)?"
    r"|\bno\s*[:.]?\s*\d+\s*/\s*\d+\b",
    re.IGNORECASE,
)

# (kind, pattern); the order matters: links and coordinates before bare numbers.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("position", _GEO_URL),
    ("position", _PLUS_CODE),
    ("position", _NMEA),
    ("position", _DMS),
    ("position", _LABELLED),
    ("position", _PAIR),
    ("position", _HEMI),
    ("position", _SINGLE),
    ("id", _EMAIL),
    ("id", _PHONE),
    ("id", _VIN),
    ("id", _SESSION),
    ("id", _UUID),
    ("id", _PRINCIPAL),
    ("id", _ID_FIELD),
    ("id", _SECRET),
    ("place", _ADDRESS),
)


def _in_range(match: re.Match[str]) -> str:
    """Keep a decimal outside the coordinate range, remove the others."""
    raw = match.group(0)
    numbers = re.findall(r"\d{1,3}[.,]\d+", raw)
    values = [float(n.replace(",", ".")) for n in numbers]
    return raw if values and any(abs(v) > 180 for v in values) else PLACEHOLDER


def _literal_pattern(literal: str) -> re.Pattern[str]:
    escaped = re.escape(literal.strip())
    if re.fullmatch(r"[-+]?[\d.,]+", literal.strip()):  # a number: not inside a longer one
        return re.compile(rf"{_START}{escaped}(?![\d])")
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


def _literals(extra: Iterable[str]) -> list[str]:
    seen = REMEMBER.get() or set()
    items = {*seen, *IDENTIFIERS.get(), *extra}
    return sorted((i.strip() for i in items if len(i.strip()) >= 3), key=len, reverse=True)


def redact_text(text: str, extra: Iterable[str] = ()) -> tuple[str, Counter[str]]:
    """`text` without position, place, trace and identifier content, and what was removed."""
    counts: Counter[str] = Counter()
    for literal in _literals(extra):
        text, n = _literal_pattern(literal).subn(PLACEHOLDER, text)
        counts["known"] += n
    full_numbers = FULL_NUMBERS.get()
    for kind, pattern in _PATTERNS:
        if full_numbers and pattern is _SINGLE:
            continue
        hits = 0

        def swap(m: re.Match[str], checked: bool = pattern in (_PAIR, _SINGLE, _HEMI)) -> str:
            nonlocal hits
            out = _in_range(m) if checked else PLACEHOLDER
            hits += out == PLACEHOLDER
            return out

        text = pattern.sub(swap, text)
        counts[kind] += hits
    # one removed-marker per run, so repeated hits do not grow the prompt
    text = re.sub(rf"(?:{re.escape(PLACEHOLDER)}[\s;,/]*){{2,}}", PLACEHOLDER + " ", text)
    return text, +counts


# ---------------------------------------------------------------- tool results


def _forms(value: Any) -> set[str]:
    """The ways a dropped position/place value could be written again."""
    if isinstance(value, bool) or value is None:
        return set()
    if isinstance(value, float):
        out = {repr(value), f"{value:.6f}".rstrip("0").rstrip(".")}
        for places in (2, 3, 4, 5, 6, 7):
            rounded = f"{value:.{places}f}"
            out.add(rounded)
            out.add(rounded.replace(".", ","))
        out |= {s.replace(".", ",") for s in list(out)}
        return {s for s in out if "." in s or "," in s}
    if isinstance(value, str):
        return {value} if value.strip() else set()
    return set()


def _walk_learn(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _walk_learn(item, out)
    elif isinstance(value, list):
        for item in value:
            _walk_learn(item, out)
    else:
        out |= _forms(value)


def scrub_result(result: Any, learned: set[str] | None = None) -> Any:
    """`result` without position, trace, place and identifier fields, free text redacted.

    Values of dropped position, place and trace fields go into `learned` (and `REMEMBER`), so
    the same literal is also removed from any text of this request.
    """
    sink: set[str] = learned if learned is not None else set()
    cleaned = _scrub(result, sink)
    remembered = REMEMBER.get()
    if remembered is None:
        remembered = set()
        REMEMBER.set(remembered)
    remembered |= sink
    return cleaned


def _scrub(node: Any, learned: set[str]) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            kind = _key_kind(str(key))
            if kind is None:
                out[key] = _scrub(value, learned)
            elif kind in ("position", "place", "trace"):
                _walk_learn(value, learned)
            # identifier fields: dropped, not learned (a user name is added by the caller)
        return out
    if isinstance(node, list):
        return [_scrub(item, learned) for item in node]
    if isinstance(node, str):
        return redact_text(node, learned)[0]
    return node


def log_removed(counts: Counter[str], where: str) -> None:
    """One line per request that lost something; kinds and counts only, never content."""
    if counts:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        log.info("cloud redaction (%s) removed: %s", where, detail)
