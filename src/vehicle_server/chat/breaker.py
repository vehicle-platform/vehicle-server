"""Circuit breaker around LLM providers (T82).

States: `closed` (calls go out) -> `open` (no call; the caller sees a `ProviderError` of kind
`circuit_open` and falls back to the keyword matcher and templates, exactly as for any failed
call) -> `half_open` (after the cooldown exactly one probe call is let through; success closes,
failure reopens, other calls stay short-circuited meanwhile).

It opens after `failures` consecutive failed calls, or when the failure share of the calls in the
last `window_s` seconds reaches `error_rate` (with at least `min_calls` calls). A failure is a
timeout, a network error or an upstream error. Auth, rate-limit, refusal and bad-response
errors are about the key or the model's output, not about availability, and do not count.
Every call also has a hard deadline (`call_timeout_s`, a whole stream included).

One breaker per endpoint (`local`, a preset id, each "custom" base URL), shared by all users; the
clock is injectable.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import TYPE_CHECKING, Any, TypeVar

from vehicle_server.chat.providers.base import ModelInfo, Provider, ProviderError, stream_phrase
from vehicle_server.config import BreakerConfig

if TYPE_CHECKING:
    from vehicle_server.chat.planner import Plan
    from vehicle_server.chat.runner import ToolSpec

log = logging.getLogger(__name__)

CIRCUIT_OPEN = "circuit_open"
T = TypeVar("T")
COUNTED_KINDS = frozenset({"timeout", "network", "upstream"})


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        config: BreakerConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self._cfg = config
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "closed"
        self._consecutive = 0
        self._window: deque[tuple[float, bool]] = deque()  # (time, failed)
        self._opened_at = 0.0
        self._probing = False

    @property
    def state(self) -> str:
        """`closed`, `open` or `half_open` (an elapsed cooldown reads as `half_open`)."""
        with self._lock:
            if self._state == "open" and self._clock() - self._opened_at >= self._cfg.cooldown_s:
                return "half_open"
            return self._state

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            failed = sum(1 for _, f in self._window if f)
            return {
                "name": self.name,
                "state": self._state,
                "consecutive_failures": self._consecutive,
                "window_calls": len(self._window),
                "window_failures": failed,
            }

    def acquire(self) -> bool:
        """True when a call may go out; False = short-circuit. Pair a True with `record`
        (or `release` when the call ended without a verdict)."""
        with self._lock:
            if self._state == "closed":
                return True
            if self._state == "open":
                if self._clock() - self._opened_at < self._cfg.cooldown_s:
                    return False
                self._state = "half_open"
                log.info("LLM breaker %s half-open: probing", self.name)
            if self._probing:
                return False
            self._probing = True
            return True

    def release(self) -> None:
        """A call ended without a verdict (the consumer stopped early): free the probe slot."""
        with self._lock:
            self._probing = False

    def record(self, failed: bool) -> None:
        with self._lock:
            now = self._clock()
            if self._state == "half_open":
                self._probing = False
                if failed:
                    self._open(now, "probe failed")
                else:
                    self._state = "closed"
                    self._consecutive = 0
                    self._window.clear()
                    log.info("LLM breaker %s closed: probe succeeded", self.name)
                return
            if self._state == "open":  # a call that started before the breaker opened
                return
            self._window.append((now, failed))
            while self._window and now - self._window[0][0] > self._cfg.window_s:
                self._window.popleft()
            self._consecutive = self._consecutive + 1 if failed else 0
            if not failed:
                return
            if self._consecutive >= self._cfg.failures:
                self._open(now, f"{self._consecutive} consecutive failures")
                return
            calls = len(self._window)
            failures = sum(1 for _, f in self._window if f)
            if (
                self._cfg.error_rate > 0
                and calls >= self._cfg.min_calls
                and failures / calls >= self._cfg.error_rate
            ):
                self._open(now, f"{failures}/{calls} calls failed in the window")

    def _open(self, now: float, why: str) -> None:
        self._state = "open"
        self._opened_at = now
        self._probing = False
        self._consecutive = 0
        self._window.clear()
        log.warning("LLM breaker %s open: %s", self.name, why)

    async def call(self, factory: Callable[[], Awaitable[T]]) -> T:
        """Await `factory()` under the breaker and the per-call deadline."""
        if not self.acquire():
            raise ProviderError("LLM circuit open", CIRCUIT_OPEN)
        try:
            async with asyncio.timeout(self._cfg.call_timeout_s):
                result = await factory()
        except TimeoutError:
            self.record(True)
            raise ProviderError("LLM call timed out", "timeout") from None
        except ProviderError as exc:
            self._record_error(exc)
            raise
        except BaseException:
            self.release()
            raise
        self.record(False)
        return result

    async def stream(
        self, factory: Callable[[], AsyncGenerator[str, None]]
    ) -> AsyncGenerator[str, None]:
        """Deltas of `factory()` under the breaker; the deadline covers the whole stream. A
        consumer that stops early gives no verdict."""
        if not self.acquire():
            raise ProviderError("LLM circuit open", CIRCUIT_OPEN)
        verdict: bool | None = None
        try:
            async with asyncio.timeout(self._cfg.call_timeout_s):
                async with contextlib.aclosing(factory()) as deltas:
                    async for delta in deltas:
                        yield delta
            verdict = False
        except TimeoutError:
            verdict = True
            raise ProviderError("LLM call timed out", "timeout") from None
        except ProviderError as exc:
            verdict = exc.kind in COUNTED_KINDS
            raise
        finally:
            if verdict is not None:
                self.record(verdict)
            else:
                self.release()

    def _record_error(self, exc: ProviderError) -> None:
        if exc.kind in COUNTED_KINDS:
            self.record(True)
        else:  # a reply arrived, so the endpoint is up
            self.record(False)


class BreakerProvider:
    """A `Provider` whose model calls go through a `CircuitBreaker` (`list_models` and
    `aclose` are not model calls and pass through)."""

    def __init__(self, inner: Provider, breaker: CircuitBreaker) -> None:
        self._inner = inner
        self.breaker = breaker

    async def choose_tool(
        self, tools: list[ToolSpec], question: str, session_id: str | None, context: str = ""
    ) -> Plan | None:
        if context:
            return await self.breaker.call(
                lambda: self._inner.choose_tool(tools, question, session_id, context=context)
            )
        return await self.breaker.call(lambda: self._inner.choose_tool(tools, question, session_id))

    async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> str:
        return await self.breaker.call(lambda: self._inner.phrase(messages, max_tokens))

    def phrase_stream(
        self, messages: list[dict[str, str]], max_tokens: int = 1024
    ) -> AsyncGenerator[str, None]:
        return self.breaker.stream(lambda: stream_phrase(self._inner, messages, max_tokens))

    async def list_models(self) -> list[ModelInfo]:
        return await self._inner.list_models()

    async def aclose(self) -> None:
        await self._inner.aclose()

    def __getattr__(self, name: str) -> Any:
        # Optional capabilities of the inner provider (e.g. `is_llama_server`) stay visible.
        if name in ("_inner", "breaker") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class BreakerResearchProvider(BreakerProvider):
    """Same, for a provider with its own web research (`WebResearcher`): that call is guarded."""

    async def research(
        self, messages: list[dict[str, str]], max_tokens: int, max_uses: int
    ) -> list[Any]:
        return await self.breaker.call(
            lambda: self._inner.research(messages, max_tokens, max_uses)  # type: ignore[attr-defined]
        )


_REGISTRY: dict[str, CircuitBreaker] = {}
_REGISTRY_LOCK = threading.Lock()


def breaker_for(name: str, config: BreakerConfig) -> CircuitBreaker:
    """The shared breaker of provider `name` (created on first use with `config`)."""
    with _REGISTRY_LOCK:
        found = _REGISTRY.get(name)
        if found is None:
            found = _REGISTRY[name] = CircuitBreaker(name, config)
        return found


def reset_breakers() -> None:
    """Forget every breaker (tests)."""
    with _REGISTRY_LOCK:
        _REGISTRY.clear()


def breaker_states() -> dict[str, str]:
    with _REGISTRY_LOCK:
        return {name: b.state for name, b in sorted(_REGISTRY.items())}


def guard(provider: Provider, name: str, config: BreakerConfig) -> Provider:
    """`provider` behind the shared breaker `name`; unchanged when the breaker is disabled."""
    from vehicle_server.chat.providers.base import WebResearcher

    if not config.enabled:
        return provider
    cls = BreakerResearchProvider if isinstance(provider, WebResearcher) else BreakerProvider
    return cls(provider, breaker_for(name, config))
