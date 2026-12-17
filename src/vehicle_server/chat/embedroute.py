"""Multilingual embedding intent router (T53), between the keyword rules and the LLM.

A small multilingual embedding model (llama-server `--embeddings`, OpenAI-compatible
`/v1/embeddings`; recommended: embeddinggemma-300M, see the README) embeds the question; it is
compared by cosine similarity with one centroid per intent, built from the en + tr example
sentences of the locale files (`embed_examples`, D-125; the class `defer` holds what the LLM
must keep: why-questions, comparisons, write requests, chit-chat; `symptom` routes a described
complaint to `check_symptom`). The stage routes only when the best intent is not `defer`, its
similarity clears `threshold` and it leads the runner-up by `margin`; anything else, and every
failure (server down, timeout, bad reply), falls through unchanged to the LLM. It never fails a
request.

Opt-in (`VEHICLE_CHAT_EMBED_ROUTER=1`, default off). The centroids are computed lazily on the
first question and cached in memory; after a failed build the next attempt waits `retry_after_s`.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from vehicle_server import i18n
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.router import EMBED_INTENTS, plan_for_intent

log = logging.getLogger(__name__)

DEFER = "defer"
BATCH = 16  # texts per embedding request (small: keeps a tiny llama-server batch happy)


class EmbeddingError(Exception):
    """The embedding server did not give usable vectors."""


class EmbeddingClient(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def aclose(self) -> None: ...


class HttpEmbeddingClient:
    """`POST {base_url}/embeddings` (OpenAI-compatible) with an optional text prefix (the E5
    family wants `query: `)."""

    def __init__(
        self,
        base_url: str,
        model: str = "embed",
        prefix: str = "query: ",
        timeout_s: float = 2.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model = model
        self._prefix = prefix
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        body = {"model": self._model, "input": [self._prefix + t for t in texts]}
        try:
            response = await self._http.post("/embeddings", json=body)
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda r: r["index"])
            vectors = [[float(x) for x in row["embedding"]] for row in rows]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"embedding request failed: {type(exc).__name__}") from exc
        if len(vectors) != len(texts) or not all(vectors):
            raise EmbeddingError("embedding reply does not match the request")
        return vectors

    async def aclose(self) -> None:
        await self._http.aclose()


def _unit(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0 or not math.isfinite(norm):
        raise EmbeddingError("zero or non-finite embedding")
    return [x / norm for x in vector]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def load_examples() -> dict[str, list[str]]:
    """`{intent: sentences}` merged over every locale's `embed_examples` section."""
    merged: dict[str, list[str]] = {}
    for locale in i18n.LOCALES:
        for intent, sentences in i18n.load_chat(locale).get("embed_examples", {}).items():
            merged.setdefault(intent, []).extend(sentences)
    return merged


@dataclass(frozen=True)
class Match:
    intent: str
    score: float  # cosine similarity to the intent centroid
    margin: float  # lead over the runner-up intent
    latency_ms: float  # embedding call + similarity


class EmbedRouter:
    def __init__(
        self,
        client: EmbeddingClient,
        threshold: float,
        margin: float,
        examples: dict[str, list[str]] | None = None,
        retry_after_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self.threshold = threshold
        self.margin = margin
        self._examples = examples if examples is not None else load_examples()
        self._retry_after_s = retry_after_s
        self._clock = clock
        self._centroids: dict[str, list[float]] | None = None
        self._mean: list[float] = []
        self._failed_at: float | None = None
        self._lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _build(self) -> dict[str, list[float]]:
        names = [n for n in self._examples if n == DEFER or n in EMBED_INTENTS]
        texts = [(n, s) for n in names for s in self._examples[n]]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            chunk = [s for _, s in texts[start : start + BATCH]]
            vectors.extend(_unit(v) for v in await self._client.embed(chunk))
        # Sentence embeddings share a large common component (every cosine is 0.9+); removing the
        # mean of the example vectors spreads the intents apart so a threshold means something.
        dim = len(vectors[0])
        self._mean = [sum(v[i] for v in vectors) / len(vectors) for i in range(dim)]
        sums: dict[str, list[float]] = {}
        for (name, _), vec in zip(texts, vectors, strict=True):
            acc = sums.setdefault(name, [0.0] * dim)
            for i, x in enumerate(self._center(vec)):
                acc[i] += x
        return {n: _unit(v) for n, v in sums.items()}

    def _center(self, unit_vector: Sequence[float]) -> list[float]:
        return _unit([x - m for x, m in zip(unit_vector, self._mean, strict=True)])

    async def _ready(self) -> dict[str, list[float]] | None:
        if self._centroids is not None:
            return self._centroids
        async with self._lock:
            if self._centroids is not None:
                return self._centroids
            if (
                self._failed_at is not None
                and self._clock() - self._failed_at < self._retry_after_s
            ):
                return None
            try:
                self._centroids = await self._build()
            except (EmbeddingError, ValueError) as exc:
                self._failed_at = self._clock()
                log.warning("embedding router: centroid build failed (%s); falling through", exc)
                return None
            return self._centroids

    async def classify(self, message: str) -> Match | None:
        """The best intent and its scores; None when the server is unavailable (never raises)."""
        centroids = await self._ready()
        if centroids is None:
            return None
        started = time.perf_counter()
        try:
            (vector,) = await self._client.embed([message])
            query = self._center(_unit(vector))
            scored = sorted(((_dot(query, c), n) for n, c in centroids.items()), reverse=True)
        except (EmbeddingError, ValueError) as exc:
            log.warning("embedding router: question embedding failed (%s); falling through", exc)
            return None
        if len(scored) < 2:
            return None
        elapsed = (time.perf_counter() - started) * 1000.0
        return Match(scored[0][1], scored[0][0], scored[0][0] - scored[1][0], elapsed)

    def accepts(self, match: Match) -> bool:
        return (
            match.intent != DEFER and match.score >= self.threshold and match.margin >= self.margin
        )

    async def route(
        self,
        message: str,
        tool_names: set[str],
        session_id: str | None = None,
        locale: i18n.Locale = "en",
    ) -> Plan | None:
        """The plan of a confident match, None to fall through to the LLM."""
        match = await self.classify(message)
        if match is None or not self.accepts(match):
            return None
        return plan_for_intent(match.intent, message, tool_names, session_id, locale)
