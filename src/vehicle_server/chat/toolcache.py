"""Per-ride tool result cache (T42): a stored session is immutable, so the same tool call on
the same session returns the same result; asking it twice should not spawn a computation.

Keyed by (scope, tool, canonical arguments); the scope is the caller's token hash, so one
user's entries are never served to another (a user's visible sessions differ). Bounded LRU
with a TTL (a `derive` recompute may change a stored ride's numbers).
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

SESSION_ARGS = ("session_id", "session_a", "session_b")
NEVER_CACHED = frozenset({"list_sessions", "query_ride_history", "get_ride_marks"})


def scope_of(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:16]


def cacheable(tool: str, arguments: dict[str, Any]) -> bool:
    """Only calls bound to concrete stored sessions; listings and date ranges change."""
    return tool not in NEVER_CACHED and any(isinstance(arguments.get(k), str) for k in SESSION_ARGS)


class ToolCache:
    def __init__(
        self,
        max_entries: int = 256,
        ttl_s: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max = max_entries
        self._ttl = ttl_s
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(scope: str, tool: str, arguments: dict[str, Any]) -> str:
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
        return f"{scope}|{tool}|{canonical}"

    def get(self, scope: str, tool: str, arguments: dict[str, Any]) -> Any | None:
        key = self._key(scope, tool, arguments)
        entry = self._items.get(key)
        if entry is None or self._clock() - entry[0] > self._ttl:
            self._items.pop(key, None)
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return copy.deepcopy(entry[1])

    def put(self, scope: str, tool: str, arguments: dict[str, Any], result: Any) -> None:
        key = self._key(scope, tool, arguments)
        self._items[key] = (self._clock(), copy.deepcopy(result))
        self._items.move_to_end(key)
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
