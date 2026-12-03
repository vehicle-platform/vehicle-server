"""Cited answers from the knowledge library (`search_knowledge` of vehicle-mcp, D-132 item 2c).

The deterministic router sends a knowledge or explanatory question here instead of to a
live-data tool. This module trims the tool result before anything phrases it: only hits whose
fused retrieval score reaches `MIN_SCORE` survive, at most `MAX_SOURCES` of them, each with a
short snippet. What survives is both the context the phraser may use and the `sources` list of
the `/chat` response. No surviving hit means a fixed "nothing in the library" answer: the model
is never asked, so nothing is guessed. Numbers in a passage stay data of that passage; the
output filter still refuses any number the result does not carry.
"""

from __future__ import annotations

from typing import Any

from vehicle_server.chat.models import KnowledgeSource

# Reciprocal-rank-fusion score of a hit (`1 / (60 + rank)` per list, summed over the BM25 and
# the vector list). One list alone tops out at 1/61 = 0.0164, so a floor above that asks for
# evidence from both lists. Checked on the vehicle-mcp `tune` split (2026-12-02): 0 of 10
# out-of-domain queries per locale reach it; 73 of 76 English and 49 of 76 Turkish answerable
# queries do (README "Knowledge answers with citations").
MIN_SCORE = 0.02
MAX_SOURCES = 3
MAX_SNIPPET_CHARS = 200
MAX_ID_CHARS = 120
# Chunk kinds that are citable text. `data_only` hits carry measured signals of unconfirmed
# catalog entries and never an id, cause or wording (D-127 addendum), so they are not sources.
CITABLE_KINDS = frozenset({"fault", "complaint", "doc", "manual"})


def _text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("untrusted_text")
    return " ".join(value.split()) if isinstance(value, str) else ""


def _short(text: str) -> str:
    if len(text) <= MAX_SNIPPET_CHARS:
        return text
    cut = text[: MAX_SNIPPET_CHARS - 3]
    return (cut.rsplit(" ", 1)[0] if " " in cut else cut) + "..."


def _source(hit: dict[str, Any]) -> KnowledgeSource | None:
    score = hit.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or score < MIN_SCORE:
        return None
    if hit.get("kind") not in CITABLE_KINDS:
        return None
    raw = hit.get("citation")
    cit = raw if isinstance(raw, dict) else {}
    snippet = _short(_text(hit.get("snippet")))
    if not snippet:
        return None
    title = str(cit.get("title") or "").strip()
    section = str(cit.get("section") or "").strip()
    ref = hit.get("fault_id")
    origin = str(cit.get("source") or "")
    ident = str(ref) if isinstance(ref, str) and ref else f"{origin}#{section}".strip("#")
    return KnowledgeSource(
        id=ident[:MAX_ID_CHARS] or title[:MAX_ID_CHARS],
        title=(section or title)[:MAX_ID_CHARS],
        snippet=snippet,
        score=round(float(score), 5),
    )


def select(result: dict[str, Any]) -> tuple[dict[str, Any], list[KnowledgeSource]]:
    """The result trimmed to the citable top hits, and those hits as response sources.

    An unavailable library (`available` false) is passed through unchanged with no sources.
    """
    if result.get("available") is False:
        return result, []
    hits = result.get("hits")
    sources: list[KnowledgeSource] = []
    kept: list[dict[str, Any]] = []
    for hit in hits if isinstance(hits, list) else []:
        source = _source(hit) if isinstance(hit, dict) else None
        if source is None:
            continue
        sources.append(source)
        kept.append({**hit, "snippet": source.snippet})
        if len(sources) >= MAX_SOURCES:
            break
    trimmed = {**result, "hits": kept}
    if not kept:
        trimmed["reason"] = "no passage reached the relevance floor"
    return trimmed, sources
