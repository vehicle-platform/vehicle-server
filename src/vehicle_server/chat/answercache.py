"""Per-user cache of LLM-phrased answers (T81), stored in `chat.sqlite` (table `answer_cache`).

Only the LLM phrasing is skipped on a hit: the tool still runs every time, and a cached text
must pass the output filter against that *current* result. Templates are never cached (already
cheap and deterministic), nor an answer the filter replaced, a fallback provider produced, or
an explanation (free prose with its own stop rule and optional web background).

The key hashes everything the text depends on: the normalised question (locale-aware casefold),
the locale, the provider and model of the first provider in the chain, the tool, its arguments
and a fingerprint of the result it returned (the data snapshot: a recomputed ride or a new
upload changes it), the carried conversation context (state, facts, recent turns: a follow-up
never hits an entry built without that context) and the prompt version. Entries are per user,
bounded per user (least recently used evicted) and expire: finished-ride answers live long,
answers on changing data (listings, live values) only briefly. A result that carries a stale
live value (see `live_status`) is neither cached nor served from the cache.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vehicle_server.chat.models import ModelUsed
from vehicle_server.chat.store import ChatStore
from vehicle_server.chat.toolcache import cacheable
from vehicle_server.config import AnswerCacheConfig

log = logging.getLogger(__name__)

CACHE_VERSION = 1  # bump when the key layout or the post-processing of a cached text changes

# A result that carries these keys holds live values (none of the stored-ride tools do today).
LIVE_AGE_KEYS = ("age_ms", "age_s")
LIVE_STALE_KEY = "stale"
LIVE_TOOL_PREFIXES = ("get_live", "live_")


def normalize_question(text: str, locale: str) -> str:
    """Casefold with the Turkish dotted/dotless rules, punctuation removed, whitespace collapsed.

    Diacritics stay (`hız` and `hiz` are different words); a `.` or `,` between digits stays
    (`12.5` is not `125`).
    """
    text = unicodedata.normalize("NFKC", text)
    if locale == "tr":
        text = text.replace("İ", "i").replace("I", "ı")
    text = text.casefold().replace("̇", "")  # English casefold of İ leaves a combining dot
    out: list[str] = []
    for i, ch in enumerate(text):
        if unicodedata.category(ch)[0] in "PSZC":
            between_digits = (
                ch in ".,"
                and 0 < i < len(text) - 1
                and text[i - 1].isdigit()
                and text[i + 1].isdigit()
            )
            out.append(ch if between_digits else " ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def _digest(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def live_status(tool: str, result: Any, stale_s: float) -> str:
    """`none` (no live values), `fresh` or `stale` (a live value older than `stale_s`)."""
    found = tool.startswith(LIVE_TOOL_PREFIXES)
    stack = [result]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get(LIVE_STALE_KEY) is True:
                return "stale"
            for key in LIVE_AGE_KEYS:
                age = node.get(key)
                if isinstance(age, (int, float)) and not isinstance(age, bool):
                    found = True
                    if age / (1000.0 if key == "age_ms" else 1.0) > stale_s:
                        return "stale"
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return "fresh" if found else "none"


@dataclass(frozen=True)
class Slot:
    """One cache position: where a text for the current question and data would be stored."""

    user: str
    key: str
    ttl_s: float
    conversation_id: str | None


class AnswerCache:
    def __init__(
        self,
        store: ChatStore,
        config: AnswerCacheConfig | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._config = config or AnswerCacheConfig()
        self._clock = clock
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def slot(
        self,
        *,
        user: str,
        question: str,
        locale: str,
        model_id: str,
        tool: str,
        arguments: dict[str, Any],
        result: Any,
        context: Any,
        prompt_version: str,
        conversation_id: str | None,
    ) -> Slot | None:
        """The slot for this question, or None when the data must not be cached (a stale live
        value, or the cache is off)."""
        if not self._config.enabled:
            return None
        live = live_status(tool, result, self._config.live_stale_s)
        if live == "stale":
            return None
        long_lived = live == "none" and cacheable(tool, arguments)
        key = _digest(
            CACHE_VERSION,
            prompt_version,
            normalize_question(question, locale),
            locale,
            model_id,
            tool,
            arguments,
            _digest(result),
            _digest(context),
        )
        ttl = self._config.ride_ttl_s if long_lived else self._config.live_ttl_s
        return Slot(user, key, ttl, conversation_id)

    async def get(self, slot: Slot) -> tuple[str, ModelUsed | None] | None:
        """The cached text and the model that phrased it; a storage failure is a miss."""
        try:
            row = await asyncio.to_thread(
                self._store.answer_get, slot.user, slot.key, self._clock()
            )
        except Exception:  # noqa: BLE001 - the cache must never break an answer
            log.exception("answer cache read failed")
            row = None
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        text, model = row
        return text, ModelUsed(**model) if model else None

    async def put(self, slot: Slot, text: str, used: ModelUsed | None) -> None:
        try:
            await asyncio.to_thread(
                self._store.answer_put,
                slot.user,
                slot.key,
                text,
                used.model_dump() if used else None,
                now=self._clock(),
                ttl_s=slot.ttl_s,
                max_entries=self._config.max_entries,
                conversation_id=slot.conversation_id,
            )
        except Exception:  # noqa: BLE001
            log.exception("answer cache write failed")
