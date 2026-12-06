"""Knowledge-graph answers (`get_related` of vehicle-mcp, T61, D-132 stage 3).

The result lists the neighbours of one defs node. This module trims it before anything phrases
it and builds the response `sources`: an item of an unconfirmed fault is dropped here again (the
server already hides them, D-127 addendum) and only counted in `data_only`, so a leak upstream
never reaches the rider. The source references (`faults/catalog.yaml#BRK-001`, ...) stay out of
the spoken text; they travel as `sources` like the knowledge-library citations (D-149).
"""

from __future__ import annotations

from typing import Any

from vehicle_server.chat.models import KnowledgeSource

MAX_SOURCES = 3
MAX_ID_CHARS = 120
# Fault edges carry the catalog status; an item reached over an `unconfirmed` edge is never shown.
HIDDEN_STATUS = "unconfirmed"


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _source(item: dict[str, Any]) -> KnowledgeSource | None:
    ref = item.get("source")
    if not isinstance(ref, str) or not ref.strip():
        return None
    file, _, entry = ref.partition("#")
    snippet = f"{item.get('kind')} {item.get('id')} ({item.get('edge')}, {item.get('direction')})"
    return KnowledgeSource(
        id=ref[:MAX_ID_CHARS],
        title=(entry or file)[:MAX_ID_CHARS],
        snippet=snippet[:200],
        score=1.0,  # an exact relation stated in defs, not a retrieval score
    )


def select(result: dict[str, Any]) -> tuple[dict[str, Any], list[KnowledgeSource]]:
    """The result without unconfirmed items (counted in `data_only`) and its citations.

    An unavailable graph (`available` false) is passed through unchanged with no sources.
    """
    if result.get("available") is False:
        return result, []
    rows = result.get("neighbours")
    kept: list[dict[str, Any]] = []
    dropped = 0
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        if row.get("status") == HIDDEN_STATUS:
            dropped += 1
            continue
        kept.append(row)
    sources: list[KnowledgeSource] = []
    seen: set[str] = set()
    for row in kept:
        source = _source(row)
        if source is None or source.id in seen:
            continue
        seen.add(source.id)
        sources.append(source)
        if len(sources) >= MAX_SOURCES:
            break
    trimmed = {
        **result,
        "neighbours": kept,
        "count": len(kept),
        "data_only": _count(result.get("data_only")) + dropped,
    }
    return trimmed, sources
