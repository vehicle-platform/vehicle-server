"""Ride event marks storage and ride time-window matching (G4-4, T68, proposed data model).

A mark is `{id, t_utc (ms), kind, note?}` with NO position (D-076): the UTC timestamp links the
mark to the ride whose `[start_ms, end_ms]` window contains `t_utc`. Marks live in the existing
`index.sqlite` storage layer (migrated additively by `index.connect`) and are isolated per caller
principal (`owner`).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vehicle_server import index, ride_summary

MARK_KINDS = (
    "misfire",
    "noise",
    "vibration",
    "warning_light",
    "rough_road",
    "traffic",
    "other",
)
MAX_NOTE_CHARS = 200
MAX_T_UTC_MS = 4_102_444_800_000  # 2100-01-01T00:00:00Z
MARK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class MarkConflictError(Exception):
    """A mark with the same `(owner, id)` already exists with different payload fields."""


@dataclass(frozen=True)
class RideMark:
    id: str
    t_utc: int
    kind: str
    note: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> RideMark:
        return cls(
            id=str(row["id"]),
            t_utc=int(row["t_utc"]),
            kind=str(row["kind"]),
            note=row["note"],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "t_utc": self.t_utc,
            "kind": self.kind,
            "note": self.note,
        }


def _now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_mark(
    db_path: Path,
    owner: str,
    *,
    t_utc: int,
    kind: str,
    note: str | None = None,
    mark_id: str | None = None,
) -> tuple[RideMark, bool]:
    """Insert a mark owned by `owner`.

    Returns `(mark, created)`:
    - `(mark, True)` on fresh insert;
    - `(existing, False)` on idempotent retry with identical `(t_utc, kind, note)`;
    - raises `MarkConflictError` if `(owner, id)` already exists with different content.
    """
    assigned_id = mark_id or uuid.uuid4().hex
    with index.connect(db_path) as conn:
        # `INSERT OR IGNORE` + re-read keeps the retry rule race-free: two concurrent posts of
        # the same `(owner, id)` yield one row, one 201 and one 200 (never an IntegrityError).
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO ride_marks (id, owner, t_utc, kind, note, created_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (assigned_id, owner, t_utc, kind, note, _now_utc()),
        )
        if cur.rowcount == 1:
            return RideMark(id=assigned_id, t_utc=t_utc, kind=kind, note=note), True
        existing_row = conn.execute(
            "SELECT id, t_utc, kind, note FROM ride_marks WHERE owner = ? AND id = ?",
            (owner, assigned_id),
        ).fetchone()
    existing = RideMark.from_row(existing_row)
    if existing.t_utc == t_utc and existing.kind == kind and existing.note == note:
        return existing, False
    raise MarkConflictError(f"mark {assigned_id} already exists with different content")


def list_marks_in_window(db_path: Path, owner: str, start_ms: int, end_ms: int) -> list[RideMark]:
    """Return `owner`'s marks with `start_ms <= t_utc <= end_ms`, ordered chronologically."""
    with index.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, t_utc, kind, note
            FROM ride_marks
            WHERE owner = ? AND t_utc >= ? AND t_utc <= ?
            ORDER BY t_utc ASC, id ASC
            """,
            (owner, start_ms, end_ms),
        ).fetchall()
    return [RideMark.from_row(row) for row in rows]


def delete_mark(db_path: Path, owner: str, mark_id: str) -> bool:
    """Delete `(owner, mark_id)`. Returns True if a row was deleted, False otherwise."""
    with index.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM ride_marks WHERE owner = ? AND id = ?",
            (owner, mark_id),
        )
        return cur.rowcount > 0


def parse_iso_utc_ms(raw: str | None) -> int | None:
    """UTC epoch ms of an ISO 8601 timestamp (naive = UTC), or None when missing or invalid."""
    if not raw or not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(round(parsed.timestamp() * 1000))


def _duration_ms_from_report(session_dir: Path) -> int:
    report_path = session_dir / "report.json"
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(data, dict):
        return 0
    summary_json = data.get("summary_json")
    if isinstance(summary_json, dict):
        dur = summary_json.get("duration_ms")
        if (
            isinstance(dur, (int, float))
            and not isinstance(dur, bool)
            and math.isfinite(float(dur))
            and dur >= 0
        ):
            return int(round(float(dur)))
    derived = data.get("derived_summary")
    if isinstance(derived, dict):
        scalars = ride_summary.computed_scalars(derived)
        ride_time_s = scalars.get("ride_time")
        if ride_time_s is not None and ride_time_s >= 0:
            return int(round(ride_time_s * 1000))
    return 0


def ride_window_ms(session_dir: Path, created_utc: str | None) -> tuple[int, int] | None:
    """Compute inclusive `[start_ms, end_ms]` UTC window for a stored session, or None."""
    start_ms = parse_iso_utc_ms(created_utc)
    if start_ms is None:
        meta_path = session_dir / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            start_ms = parse_iso_utc_ms(meta.get("created_utc") if isinstance(meta, dict) else None)
        except (OSError, json.JSONDecodeError):
            start_ms = None
    if start_ms is None:
        return None
    duration_ms = _duration_ms_from_report(session_dir)
    return start_ms, start_ms + max(duration_ms, 0)
