"""In-memory sliding-window rate limit, one window per bearer token."""

from __future__ import annotations

import hashlib
import time
from collections import deque
from collections.abc import Callable

_PRUNE_AT = 4096  # keys; bounds memory when an attacker rotates keys (usernames, addresses)


class SlidingWindowLimiter:
    def __init__(
        self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self._window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def check(self, token: str) -> float | None:
        """Records a hit. Returns None when allowed, else seconds until a slot frees up."""
        key = hashlib.sha256(token.encode()).hexdigest()
        now = self._clock()
        if len(self._hits) > _PRUNE_AT:
            self._prune(now)
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= self._window_s:
            hits.popleft()
        if len(hits) >= self._limit:
            return max(self._window_s - (now - hits[0]), 0.0)
        hits.append(now)
        return None

    def _prune(self, now: float) -> None:
        for key in [k for k, h in self._hits.items() if not h or now - h[-1] >= self._window_s]:
            del self._hits[key]
