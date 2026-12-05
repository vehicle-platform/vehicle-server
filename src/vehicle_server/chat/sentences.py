"""Incremental sentence splitter for streamed LLM text (T80, pure: no I/O).

Feed text deltas, get completed sentences. A sentence ends at `.`, `?`, `!` or `…` (with any
closing quotes or brackets) that is followed by whitespace, or at a newline. A boundary character
at the very end of the buffer is not a boundary until more text arrives or `flush()` is called,
and a boundary character inside a number (12.5, 12,5) is never one, because no whitespace follows.

Slices are exact: the whitespace between two sentences stays at the start of the next one, so
`"".join(all sentences) + flush()` equals the text fed (a caller strips the stream start itself).
"""

from __future__ import annotations

_ENDERS = frozenset(".?!…")
_CLOSERS = frozenset("\"')]}”’»")


class SentenceSplitter:
    def __init__(self) -> None:
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        """The sentences completed by `delta`, in order (possibly none)."""
        self._buf += delta
        out: list[str] = []
        while (end := self._boundary()) is not None:
            out.append(self._buf[:end])
            self._buf = self._buf[end:]
        return out

    def flush(self) -> str:
        """The unfinished remainder (may be empty); the splitter is empty afterwards."""
        rest, self._buf = self._buf, ""
        return rest

    def _boundary(self) -> int | None:
        buf = self._buf
        n = len(buf)
        i = 0
        while i < n:
            ch = buf[i]
            if ch == "\n" and buf[:i].strip():
                return len(buf[:i].rstrip())  # trailing blanks open the next slice
            if ch in _ENDERS:
                j = i + 1
                while j < n and (buf[j] in _ENDERS or buf[j] in _CLOSERS):
                    j += 1
                if j >= n:
                    return None  # the run may continue: wait for more text
                if buf[j].isspace():
                    return j
                i = j
                continue
            i += 1
        return None
