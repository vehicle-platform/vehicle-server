"""Embedding intent stage (T53): a multilingual embedding model picks the router rule for a
question no keyword matched, before any LLM is asked.

Order in `planner.choose_tool`: router keyword rules -> symptom step -> **this stage** -> LLM
providers -> legacy keywords. Opt-in (`VEHICLE_CHAT_INTENT_ENABLED=1`, default off); with it
off nothing here runs and the path is unchanged.

- Each intent (`router.INTENTS`) has short example questions per locale (`locales/<locale>.json`,
  section `intents`, D-125). Their embeddings are averaged into one unit-length centroid per
  intent, en and tr together, computed once on first use.
- A question is embedded by llama-server's `/embedding` endpoint (`--embedding`), compared with
  every centroid by cosine similarity, and routed only when the best intent clears
  `threshold` and leads the runner-up by at least `margin`. The intent `none` (greetings,
  general chatter) routes nowhere: it is an anchor that keeps such questions away from a tool.
- The plan comes from `router.intent_plan`, the same argument rules as the keyword router
  (signal names from the defs, invariant 2). Any failure (server down, timeout, bad reply)
  falls through to the unchanged path; it never fails the request.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import httpx

from vehicle_server import i18n
from vehicle_server.chat.keywords import LOCALES
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import INTENT_NONE, INTENTS, intent_plan
from vehicle_server.config import IntentConfig

log = logging.getLogger(__name__)

Vector = tuple[float, ...]
# One batch call embeds every example once (about 170 texts, 2.5 s on a 4-core x86 host for
# embeddinggemma-300M Q8_0): it gets its own deadline, longer than a question's.
CENTROID_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class Match:
    """The outcome of one question: best intent, its similarity and lead, and the timing."""

    intent: str | None  # None when nothing cleared the threshold and margin (or on failure)
    best: str | None
    score: float
    lead: float
    embed_ms: float
    total_ms: float


@cache
def examples() -> dict[str, tuple[str, ...]]:
    """`{intent: example questions}` merged over every locale's `intents` section."""
    merged: dict[str, list[str]] = {intent: [] for intent in INTENTS}
    for locale in LOCALES:
        for intent, texts in i18n.load_chat(locale)["intents"].items():
            if intent not in merged:
                raise KeyError(f"intents.{intent} in locale {locale} is not a router intent")
            merged[intent].extend(texts)
    empty = [intent for intent, texts in merged.items() if not texts]
    if empty:
        raise KeyError(f"router intents without examples: {empty}")
    return {intent: tuple(texts) for intent, texts in merged.items()}


def unit(vector: Sequence[float]) -> Vector:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        raise ValueError("zero embedding")
    return tuple(x / norm for x in vector)


def centroid(vectors: Sequence[Vector]) -> Vector:
    """Unit-length mean of unit vectors."""
    size = len(vectors[0])
    return unit([sum(v[i] for v in vectors) / len(vectors) for i in range(size)])


def cosine(a: Vector, b: Vector) -> float:
    """Dot product of two unit vectors."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def parse_embeddings(body: Any, count: int) -> list[Vector]:
    """Unit vectors from a llama-server `/embedding` reply: `[{index, embedding}]` (pooled:
    one vector, or a one-row list) or the older `{embedding: [...]}` for a single text."""
    rows = body if isinstance(body, list) else [body]
    if len(rows) != count:
        raise ValueError(f"expected {count} embeddings, got {len(rows)}")
    ordered = sorted(rows, key=lambda r: int(r.get("index", 0))) if count > 1 else rows
    vectors: list[Vector] = []
    for row in ordered:
        emb = row["embedding"]
        if emb and isinstance(emb[0], list):
            if len(emb) != 1:
                raise ValueError("token-level embeddings: start llama-server with --pooling")
            emb = emb[0]
        vectors.append(unit([float(x) for x in emb]))
    return vectors


class IntentRouter:
    """Routes a question to a router rule by embedding similarity (T53)."""

    def __init__(self, config: IntentConfig, client: httpx.AsyncClient | None = None) -> None:
        self._config = config
        self._client = client or httpx.AsyncClient(timeout=config.timeout_s)
        self._owns_client = client is None
        self._centroids: dict[str, Vector] | None = None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _embed(self, texts: list[str], timeout_s: float | None = None) -> list[Vector]:
        content = [self._config.prefix + t for t in texts]
        response = await self._client.post(
            self._config.url.rstrip("/") + "/embedding",
            json={"content": content if len(content) > 1 else content[0]},
            timeout=timeout_s or self._config.timeout_s,
        )
        response.raise_for_status()
        return parse_embeddings(response.json(), len(texts))

    async def centroids(self) -> dict[str, Vector]:
        """One centroid per intent, embedded once (an embedding failure is retried next time)."""
        if self._centroids is None:
            table = examples()
            flat = [(intent, text) for intent, texts in table.items() for text in texts]
            vectors = await self._embed([text for _, text in flat], CENTROID_TIMEOUT_S)
            grouped: dict[str, list[Vector]] = {}
            for (intent, _), vector in zip(flat, vectors, strict=True):
                grouped.setdefault(intent, []).append(vector)
            self._centroids = {intent: centroid(vs) for intent, vs in grouped.items()}
        return self._centroids

    def decide(self, question: Vector, centroids: dict[str, Vector]) -> tuple[str, float, float]:
        """(best intent, its similarity, its lead over the runner-up)."""
        ranked = sorted(((cosine(question, c), i) for i, c in centroids.items()), reverse=True)
        (best_score, best), (second_score, _) = ranked[0], ranked[1]
        return best, best_score, best_score - second_score

    async def match(self, message: str) -> Match:
        """The intent for `message`, or `intent=None` when it is not confident (or on failure)."""
        started = time.perf_counter()
        try:
            centroids = await self.centroids()
            before = time.perf_counter()
            (question,) = await self._embed([message])
            embed_ms = (time.perf_counter() - before) * 1000.0
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            log.warning("intent embedding failed (%s); falling through", type(exc).__name__)
            elapsed = (time.perf_counter() - started) * 1000.0
            return Match(None, None, 0.0, 0.0, 0.0, elapsed)
        best, score, lead = self.decide(question, centroids)
        confident = score >= self._config.threshold and lead >= self._config.margin
        total_ms = (time.perf_counter() - started) * 1000.0
        return Match(best if confident else None, best, score, lead, embed_ms, total_ms)

    async def plan(
        self,
        message: str,
        tool_names: set[str],
        session_id: str | None = None,
        locale: i18n.Locale = "en",
    ) -> Plan | None:
        """The plan of the confident intent; None for `none`, low confidence or failure."""
        found = await self.match(message)
        if found.intent is None or found.intent == INTENT_NONE:
            return None
        return intent_plan(found.intent, message, tool_names, session_id, locale)
