"""State of one streamed chat answer (T80): the sentences already emitted and what is left.

`ChatService.answer(on_sentence=...)` sets `STREAM` for its task; `_phrase` emits each filtered
sentence through it and `answer` turns it into a `StreamOutcome` on the final response.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field

SentenceCallback = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class StreamOutcome:
    """What the client speaks after the emitted sentences.

    `replaced`: something was emitted but the final answer does not start with it (the client
    drops what it queued and speaks `rest`, the whole final answer). Otherwise
    `final_answer == emitted_prefix + rest`.
    """

    replaced: bool
    rest: str
    first_sentence_ms: int | None


@dataclass
class StreamState:
    on_sentence: SentenceCallback
    started: float = field(default_factory=time.monotonic)
    emitted: list[str] = field(default_factory=list)
    first_ms: int | None = None

    @property
    def prefix(self) -> str:
        return "".join(self.emitted)

    async def emit(self, sentence: str) -> None:
        if self.first_ms is None:
            self.first_ms = int((time.monotonic() - self.started) * 1000)
        self.emitted.append(sentence)
        await self.on_sentence(sentence)

    def outcome(self, final_answer: str) -> StreamOutcome:
        prefix = self.prefix
        if not prefix:
            return StreamOutcome(False, final_answer, None)
        if final_answer.startswith(prefix):
            return StreamOutcome(False, final_answer[len(prefix) :], self.first_ms)
        return StreamOutcome(True, final_answer, self.first_ms)


STREAM: ContextVar[StreamState | None] = ContextVar("chat_stream", default=None)
