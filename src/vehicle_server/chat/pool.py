"""vehicle-mcp session pool (T42): one stdio process per user token, reused across requests.

Spawning vehicle-mcp costs ~0.4 s per request (process start, `initialize`, `tools/list`).
A pooled session lives in its own asyncio task (the MCP client's anyio scopes must be entered
and left in one task), is keyed by the token's hash, closes after `ttl_s` idle seconds, is
capped at `max_sessions` processes, and is dropped and respawned when its process or pipe
fails. The token never appears in a key, a log line or a process argument.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import time
from collections.abc import Callable
from typing import Any

from vehicle_server.chat.runner import ToolError, ToolRunner, ToolSpec, TransportError
from vehicle_server.chat.toolcache import ToolCache, cacheable, scope_of

log = logging.getLogger(__name__)


class SessionActor:
    """Owns one inner runner inside a dedicated task; requests are served in order."""

    def __init__(self, factory: Callable[[], ToolRunner]) -> None:
        self._factory = factory
        self._queue: asyncio.Queue[tuple[str, tuple[Any, ...], asyncio.Future[Any]] | None] = (
            asyncio.Queue()
        )
        self._task: asyncio.Task[None] | None = None
        self.broken = False
        self.served = 0

    async def call(self, op: str, *args: Any) -> Any:
        if self.broken:
            raise TransportError("vehicle-mcp session is closed")
        if self._task is None:
            self._task = asyncio.create_task(self._loop())
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._queue.put_nowait((op, args, future))
        return await future

    async def _loop(self) -> None:
        runner = self._factory()
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    break
                op, args, future = item
                try:
                    result = await getattr(runner, op)(*args)
                except TransportError as exc:
                    self.broken = True
                    self._fail(future, exc)
                    break
                except ToolError as exc:  # a tool-level failure keeps the process
                    self._fail(future, exc)
                except Exception as exc:  # noqa: BLE001 - a pipe that died raises anything
                    self.broken = True
                    self._fail(future, TransportError(f"vehicle-mcp failed: {type(exc).__name__}"))
                    break
                else:
                    self.served += 1
                    if not future.done():
                        future.set_result(result)
        finally:
            self.broken = True
            with contextlib.suppress(Exception):
                await runner.aclose()
            self._drain()

    @staticmethod
    def _fail(future: asyncio.Future[Any], exc: Exception) -> None:
        if not future.done():
            future.set_exception(exc)

    def _drain(self) -> None:
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if item is not None:
                self._fail(item[2], TransportError("vehicle-mcp session is closed"))

    async def close(self) -> None:
        self.broken = True
        if self._task is not None:
            self._queue.put_nowait(None)
            with contextlib.suppress(Exception):
                await self._task
            self._task = None


class _Entry:
    def __init__(self, actor: SessionActor, now: float) -> None:
        self.actor = actor
        self.last_used = now
        self.in_use = 0
        self.tools: list[ToolSpec] | None = None


class PooledRunner:
    """A lease on a pooled session; `aclose` returns it to the pool instead of ending it."""

    def __init__(self, pool: McpSessionPool, token: str) -> None:
        self._pool = pool
        self._token = token
        self._scope = scope_of(token)
        self._entry: _Entry | None = None
        self._ephemeral = False

    async def _acquire(self) -> _Entry:
        if self._entry is None or self._entry.actor.broken:
            if self._entry is not None:
                self._pool.release(self._entry, self._token, self._ephemeral)
            self._entry, self._ephemeral = await self._pool.acquire(self._token)
        return self._entry

    async def _run(self, op: str, *args: Any) -> Any:
        entry = await self._acquire()
        reused = entry.actor.served > 0
        try:
            return await entry.actor.call(op, *args)
        except TransportError:
            if not reused:
                raise
            log.info("pooled vehicle-mcp session died; respawning once")
            entry = await self._acquire()
            return await entry.actor.call(op, *args)

    async def list_tools(self) -> list[ToolSpec]:
        entry = await self._acquire()
        if entry.tools is not None:
            return list(entry.tools)
        tools: list[ToolSpec] = await self._run("list_tools")
        (self._entry or entry).tools = tools
        return list(tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        use_cache = self._pool.cache is not None and cacheable(name, arguments)
        if use_cache:
            assert self._pool.cache is not None
            hit = self._pool.cache.get(self._scope, name, arguments)
            if hit is not None:
                return hit
        result = await self._run("call_tool", name, arguments)
        if use_cache and result is not None:
            assert self._pool.cache is not None
            self._pool.cache.put(self._scope, name, arguments, result)
        return result

    async def aclose(self) -> None:
        if self._entry is not None:
            entry, self._entry = self._entry, None
            self._pool.release(entry, self._token, self._ephemeral)


class McpSessionPool:
    def __init__(
        self,
        actor_factory: Callable[[str], ToolRunner],
        ttl_s: float = 300.0,
        max_sessions: int = 8,
        cache: ToolCache | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._make = actor_factory
        self._ttl = ttl_s
        self._max = max_sessions
        self.cache = cache
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self._ephemeral: set[_Entry] = set()
        self._reaper: asyncio.Task[None] | None = None
        self._closed = False

    @staticmethod
    def _key(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def lease(self, token: str) -> PooledRunner:
        return PooledRunner(self, token)

    def __len__(self) -> int:
        return len(self._entries)

    async def acquire(self, token: str) -> tuple[_Entry, bool]:
        """(entry, ephemeral). Ephemeral = the pool was full of busy sessions: a one-shot one."""
        key = self._key(token)
        while True:
            if self._closed:
                raise ToolError("chat is shutting down")
            if self._reaper is None:
                self._reaper = asyncio.create_task(self._reap_loop())
            now = self._clock()
            entry = self._entries.get(key)
            if entry is not None and entry.actor.broken:
                del self._entries[key]
                entry = None
            if entry is None and len(self._entries) >= self._max:
                if await self._evict_one():
                    continue  # the pool may have changed meanwhile: look again
                one_shot = _Entry(SessionActor(lambda: self._make(token)), now)
                one_shot.in_use = 1
                self._ephemeral.add(one_shot)
                return one_shot, True
            if entry is None:
                entry = _Entry(SessionActor(lambda: self._make(token)), now)
                self._entries[key] = entry
            entry.in_use += 1
            entry.last_used = now
            return entry, False

    def release(self, entry: _Entry, token: str, ephemeral: bool) -> None:
        entry.in_use = max(0, entry.in_use - 1)
        entry.last_used = self._clock()
        if ephemeral:
            self._ephemeral.discard(entry)
            asyncio.get_running_loop().create_task(entry.actor.close())
        elif entry.actor.broken and self._entries.get(self._key(token)) is entry:
            del self._entries[self._key(token)]

    async def _evict_one(self) -> bool:
        idle = [(k, e) for k, e in self._entries.items() if e.in_use == 0]
        if not idle:
            return False
        key, entry = min(idle, key=lambda ke: ke[1].last_used)
        del self._entries[key]
        await entry.actor.close()
        return True

    async def reap(self) -> int:
        """Close sessions idle longer than the TTL; returns how many."""
        closed = 0
        for key, entry in list(self._entries.items()):
            # Checked again for each one: closing the one before took time.
            idle = entry.in_use == 0 and self._clock() - entry.last_used > self._ttl
            if idle and self._entries.get(key) is entry:
                del self._entries[key]
                await entry.actor.close()
                closed += 1
        return closed

    async def _reap_loop(self) -> None:
        while True:
            await asyncio.sleep(max(1.0, self._ttl / 4))
            await self.reap()

    async def aclose(self) -> None:
        self._closed = True
        if self._reaper is not None:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper
        entries = [*self._entries.values(), *self._ephemeral]
        self._entries.clear()
        self._ephemeral.clear()
        for entry in entries:
            await entry.actor.close()
