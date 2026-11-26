"""Conversation state (D-128 item 2b): a small record carried per chat and filled by code.

It holds the last ride (session id and ride date), signal, metric parts, topic, tool, its
arguments and time range. Follow-ups are resolved against it (`followup.py`) before any tool
choice. The record is derived only from what the tools returned; the LLM never writes it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from vehicle_server.ingest import SESSION_ID_RE

SESSION_ARGS = ("session_id", "session_a", "session_b")
RANGE_ARGS = ("start_date", "end_date", "from", "to")


@dataclass(frozen=True)
class ConvState:
    session_id: str | None = None
    ride_date: str | None = None  # ISO date of the ride start (from the tool's `ride_date`)
    signal: str | None = None
    metric: str | None = None  # statistic parts asked for, comma-separated
    topic: str | None = None  # router focus: coolant, summary, ...
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    time_range: str | None = None

    @property
    def empty(self) -> bool:
        return self.session_id is None and self.tool is None

    def to_row(self) -> dict[str, Any]:
        return {
            "last_session_id": self.session_id,
            "last_ride_date": self.ride_date,
            "last_signal": self.signal,
            "last_metric": self.metric,
            "last_topic": self.topic,
            "last_tool": self.tool,
            "last_arguments": json.dumps(self.arguments) if self.arguments else None,
            "last_range": self.time_range,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> ConvState:
        if not row:
            return cls()
        raw = row.get("last_arguments")
        try:
            args = json.loads(raw) if raw else {}
        except ValueError:
            args = {}
        sid = row.get("last_session_id")
        return cls(
            session_id=sid if isinstance(sid, str) and SESSION_ID_RE.match(sid) else None,
            ride_date=row.get("last_ride_date"),
            signal=row.get("last_signal"),
            metric=row.get("last_metric"),
            topic=row.get("last_topic"),
            tool=row.get("last_tool"),
            arguments=args if isinstance(args, dict) else {},
            time_range=row.get("last_range"),
        )


def date_of_session(session_id: str | None) -> str | None:
    """`YYYY-MM-DD` read from a session id (a fallback when the tool gave no ride date)."""
    if session_id and re.match(r"\d{8}-", session_id):
        return f"{session_id[:4]}-{session_id[4:6]}-{session_id[6:8]}"
    return None


def update(
    old: ConvState,
    tool: str | None,
    arguments: dict[str, Any] | None,
    focus: str | None,
    parts: tuple[str, ...],
    result: Any,
    ride_dates: dict[str, str] | None = None,
) -> ConvState:
    """The state after an answered tool call; unchanged when no tool ran."""
    if tool is None or arguments is None:
        return old
    # compare_sessions is anchored on its first (newer) ride for later follow-ups
    sid = arguments.get("session_id") or arguments.get("session_a")
    if not (isinstance(sid, str) and SESSION_ID_RE.match(sid)) and isinstance(result, dict):
        found = result.get("session_id")
        sid = found if isinstance(found, str) and SESSION_ID_RE.match(found) else None
    if not isinstance(sid, str):
        sid = old.session_id if tool in ("list_sessions", "list_fault_catalog") else None
    date = (ride_dates or {}).get(sid or "")
    if date is None and isinstance(result, dict) and result.get("session_id") == sid:
        stamp = result.get("ride_date")
        date = stamp[:10] if isinstance(stamp, str) else None
    signal = arguments.get("signal")
    ranged = [str(arguments[k]) for k in RANGE_ARGS if k in arguments]
    return ConvState(
        session_id=sid,
        ride_date=date or date_of_session(sid),
        signal=signal if isinstance(signal, str) else old.signal,
        metric=",".join(parts) if parts else None,
        topic=focus if focus is not None else old.topic,
        tool=tool,
        arguments={k: v for k, v in arguments.items() if k != "complaint"},
        time_range="..".join(ranged) or None,
    )


def describe(st: ConvState) -> str:
    """One line for the LLM prompt (tier "state", D-128 item 3)."""
    if st.empty:
        return ""
    bits = []
    if st.session_id:
        bits.append(f"last ride {st.session_id}" + (f" ({st.ride_date})" if st.ride_date else ""))
    if st.signal:
        bits.append(f"signal {st.signal}")
    if st.topic:
        bits.append(f"topic {st.topic}")
    if st.metric:
        bits.append(f"statistics {st.metric}")
    if st.tool:
        bits.append(f"tool {st.tool}")
    if st.time_range:
        bits.append(f"range {st.time_range}")
    return "; ".join(bits)
