"""Cited web research for explain mode (D-131 item 4).

One bounded request to the caller's own Anthropic provider with the server-side web search tool.
What leaves the server is built here from an allow-list and nothing else: the rider's question
(session-id-like tokens and coordinate pairs removed) and the reading line of the
`explain_context` result (label, values, unit). Never a position, ride/session or device id,
user name, memory fact, rider note or any other part of the tool result.

The answer keeps only text the search backs: a text block counts when it carries a citation whose
URL is one of the search's own result blocks (never a URL the model typed), the text holds no URL
of its own, passes the number guard (result numbers or the cited sources' returned text) and the
never-reassure filter. Sources shown: title + URL, at most `MAX_SOURCES`, from the result blocks.
Any failure or empty outcome returns None, and the caller keeps the plain explain answer.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any

from vehicle_server import i18n
from vehicle_server.chat import answers, explain, guard
from vehicle_server.chat.providers.base import ProviderError, WebResearcher

log = logging.getLogger(__name__)

MAX_USES = 2  # the tool's `max_uses`: at most two searches per answer
MAX_SOURCES = 3
MAX_TOKENS = 600
TIMEOUT_S = 30.0
MAX_QUESTION_CHARS = 300
MAX_TEXT_CHARS = 700

_SESSION_ID = re.compile(r"\b\d{8}-\d{6}-[0-9a-f]{4}\b", re.IGNORECASE)
_COORDINATES = re.compile(r"[-+]?\d{1,3}[.,]\d{3,}\s*[;,/ ]\s*[-+]?\d{1,3}[.,]\d{3,}")
_URL = re.compile(r"https?://|www\.", re.IGNORECASE)
_SAFE_URL = re.compile(r"https?://[^\s<>()\"']+", re.IGNORECASE)


@dataclass(frozen=True)
class Web:
    """Cited web background: the sentence(s), the sources and the cited text (for the number
    guard)."""

    text: str
    sources: list[tuple[str, str]]  # (title, url)
    cited: list[str]

    def render(self, locale: i18n.Locale) -> str:
        texts = answers.texts(locale)
        lines = [
            str(texts["research_label"]).format(text=self.text),
            str(texts["research_sources"]),
        ]
        lines += [f"- {title}: {url}" for title, url in self.sources]
        return "\n".join(lines)


def clean_question(message: str) -> str:
    """The rider's question without session-id-like or coordinate-like tokens, capped."""
    text = _COORDINATES.sub(" ", _SESSION_ID.sub(" ", message))
    return " ".join(text.split())[:MAX_QUESTION_CHARS]


def build_messages(
    question: str, result: dict[str, Any], locale: i18n.Locale
) -> list[dict[str, str]] | None:
    """The only text that reaches the search: question + reading line (None: nothing to ask)."""
    reading = explain.reading_text(result, locale)
    clean = clean_question(question)
    if reading is None or not clean:
        return None
    texts = answers.texts(locale)
    return [
        {"role": "system", "content": str(texts["research_system"])},
        {
            "role": "user",
            "content": str(texts["research_query"]).format(question=clean, reading=reading),
        },
    ]


def _get(node: Any, name: str) -> Any:
    return node.get(name) if isinstance(node, dict) else getattr(node, name, None)


def _result_sources(blocks: list[Any]) -> tuple[dict[str, str], str | None]:
    """url -> title of every search result block, and the error code of a failed search."""
    found: dict[str, str] = {}
    error: str | None = None
    for block in blocks:
        if _get(block, "type") != "web_search_tool_result":
            continue
        content = _get(block, "content")
        if isinstance(content, list):
            for item in content:
                url, title = _get(item, "url"), _get(item, "title")
                if isinstance(url, str) and isinstance(title, str) and _SAFE_URL.fullmatch(url):
                    found.setdefault(url, title)
        else:
            code = _get(content, "error_code")
            error = code if isinstance(code, str) else "error"
    return found, error


def extract(
    blocks: list[Any], result: dict[str, Any], locale: i18n.Locale
) -> tuple[Web | None, str]:
    """The cited web part of a reply, or (None, reason) with a reason that holds no secret."""
    results, error = _result_sources(blocks)
    if not results:
        return None, f"search error: {error}" if error else "no search results"
    kept: list[str] = []
    cited: list[str] = []
    order: list[str] = []
    for block in blocks:
        if _get(block, "type") != "text":
            continue
        citations = [
            c
            for c in _get(block, "citations") or []
            if _get(c, "type") == "web_search_result_location" and _get(c, "url") in results
        ]
        text = str(_get(block, "text") or "").strip()
        if not citations or not text:
            continue  # no citation = no web claim
        kept.append(text)
        for citation in citations:
            quote = _get(citation, "cited_text")
            if isinstance(quote, str):
                cited.append(quote)
            if _get(citation, "url") not in order:
                order.append(_get(citation, "url"))
    text = " ".join(kept)
    if not text:
        return None, "no cited text"
    if len(text) > MAX_TEXT_CHARS or _URL.search(text):
        return None, "text too long or holds a URL"
    if not answers.output_ok(text, result, locale, cited) or explain.reassures(text, locale):
        return None, "rejected by the output filter"
    sources: list[tuple[str, str]] = []
    for url in order:
        title = answers.one_line(results[url])
        if title is not None:
            sources.append((title, url))
        if len(sources) == MAX_SOURCES:
            break
    if not sources:
        return None, "no usable source title"
    return Web(text, sources, cited), ""


async def web_background(
    researcher: WebResearcher, message: str, result: dict[str, Any], locale: i18n.Locale
) -> Web | None:
    """The cited web background for an explain answer, None for any reason not to add one."""
    if guard.refuses(message):  # ECU write/clear/reset/reprogram wording never reaches search
        return None
    messages = build_messages(message, result, locale)
    if messages is None:
        return None
    try:
        blocks = await asyncio.wait_for(
            researcher.research(messages, MAX_TOKENS, MAX_USES), timeout=TIMEOUT_S
        )
    except ProviderError as exc:
        log.info("web research failed (%s); plain explain answer", exc.kind)
        return None
    except TimeoutError:
        log.info("web research timed out; plain explain answer")
        return None
    except Exception as exc:  # noqa: BLE001 - any failure keeps the plain answer; type only
        log.info("web research failed (%s); plain explain answer", type(exc).__name__)
        return None
    web, reason = extract(blocks, result, locale)
    if web is None:
        log.info("web research not used: %s", reason)
    return web
