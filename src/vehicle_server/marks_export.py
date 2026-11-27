"""Offline JSONL export of ride event marks for training (G6-3, D-133 item 4, T65, proposed).

Exports one JSON line per mark whose `t_utc` falls inside a stored session's inclusive
`[start_ms, end_ms]` window, reusing `marks.ride_window_ms` (the exact window rule of
`GET /rides/{ride_id}/marks`) and `ride_summary.parse_utc_bound` for `--from`/`--to` filters.

Output schema per line (proposed):
    {"session_id", "mark_id", "offset_s", "kind", "has_note", "note"?}

`note` is omitted unless `--include-notes` is explicitly requested (notes may hold personal text).
No GPS position and no `owner` token ever appear in the output (D-076).
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vehicle_server import index, marks, ride_summary
from vehicle_server.config import Settings


class MarksExportError(Exception):
    """Raised when marks export cannot read the store, parse bounds, or write the output."""


@dataclass(frozen=True)
class ExportSummary:
    exported: int
    outside_window: int
    sessions_scanned: int
    multi_window: int = 0  # marks inside more than one (overlapping) session window
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _StoredMark:
    id: str
    t_utc: int
    kind: str
    note: str | None


def _parse_bound_ms(raw: str | None, *, end: bool) -> int | None:
    if raw is None:
        return None
    try:
        dt_bound = ride_summary.parse_utc_bound(raw, end=end)
    except ride_summary.BadRideQuery as exc:
        raise MarksExportError(str(exc)) from None
    # Truncate microseconds to ms so `23:59:59.999999` stays `23:59:59.999` (inclusive UTC day).
    return int(dt_bound.timestamp() * 1000)


def _check_readable_dir(data_dir: Path) -> None:
    if not data_dir.exists() or not data_dir.is_dir():
        raise MarksExportError(f"data directory does not exist or is not a directory: {data_dir}")
    if not os.access(data_dir, os.R_OK | os.X_OK):
        raise MarksExportError(f"data directory is not readable: {data_dir}")
    try:
        os.listdir(data_dir)
    except OSError as exc:
        raise MarksExportError(f"data directory is not readable: {data_dir}: {exc}") from None


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    if not os.access(db_path, os.R_OK):
        raise MarksExportError(f"index database is not readable: {db_path}")
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise MarksExportError(f"failed to open index database: {exc}") from None
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def _has_marks_table(db_path: Path) -> bool:
    conn = _open_readonly(db_path)
    try:
        return _table_exists(conn, "ride_marks")
    except sqlite3.Error as exc:
        raise MarksExportError(f"failed to read index database: {exc}") from None
    finally:
        conn.close()


def _load_sessions_and_marks(
    db_path: Path,
    *,
    owner: str | None,
    from_ms: int | None,
    to_ms: int | None,
) -> tuple[list[index.SessionIndexRow], list[_StoredMark]]:
    if not db_path.exists():
        return [], []
    conn = _open_readonly(db_path)
    try:
        sessions: list[index.SessionIndexRow] = []
        if _table_exists(conn, "sessions"):
            rows = conn.execute("SELECT * FROM sessions ORDER BY session_id ASC").fetchall()
            sessions = [index.SessionIndexRow.from_row(r) for r in rows]

        stored_marks: list[_StoredMark] = []
        if _table_exists(conn, "ride_marks"):
            clauses: list[str] = []
            params: list[Any] = []
            if owner is not None:
                clauses.append("owner = ?")
                params.append(owner)
            if from_ms is not None:
                clauses.append("t_utc >= ?")
                params.append(from_ms)
            if to_ms is not None:
                clauses.append("t_utc <= ?")
                params.append(to_ms)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            sql = f"SELECT id, t_utc, kind, note FROM ride_marks {where} ORDER BY t_utc ASC, id ASC"
            for row in conn.execute(sql, params).fetchall():
                stored_marks.append(
                    _StoredMark(
                        id=str(row["id"]),
                        t_utc=int(row["t_utc"]),
                        kind=str(row["kind"]),
                        note=str(row["note"]) if row["note"] is not None else None,
                    )
                )
        return sessions, stored_marks
    except sqlite3.Error as exc:
        raise MarksExportError(f"failed to read index database: {exc}") from None
    finally:
        conn.close()


def _build_record(
    session_id: str,
    start_ms: int,
    mark: _StoredMark,
    *,
    include_notes: bool,
) -> dict[str, Any]:
    has_note = bool(mark.note and mark.note.strip())
    record: dict[str, Any] = {
        "session_id": session_id,
        "mark_id": mark.id,
        "offset_s": round((mark.t_utc - start_ms) / 1000.0, 3),
        "kind": mark.kind,
        "has_note": has_note,
    }
    if include_notes and has_note and mark.note is not None:
        record["note"] = mark.note
    return record


def _write_jsonl_atomic(out_path: Path, lines: list[str]) -> None:
    parent = out_path.parent
    if not parent.exists():
        raise MarksExportError(f"output directory does not exist: {parent}")
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".marks-export-", suffix=".tmp", dir=parent)
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(line)
                handle.write("\n")
        os.replace(tmp_path, out_path)
    except OSError as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise MarksExportError(f"failed to write output file {out_path}: {exc}") from None


def export_marks(
    settings: Settings,
    out_path: Path,
    *,
    owner: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    include_notes: bool = False,
) -> ExportSummary:
    """Export marks inside stored session windows to a JSONL file.

    Returns counts of exported rows, marks outside every stored session window, marks inside
    several windows, sessions scanned, and warnings for missing inputs (no index, no marks table,
    no owner filter). Raises `MarksExportError` on invalid dates, an unreadable data dir/DB,
    or write errors.
    """
    from_ms = _parse_bound_ms(from_date, end=False)
    to_ms = _parse_bound_ms(to_date, end=True)
    if from_ms is not None and to_ms is not None and from_ms > to_ms:
        raise MarksExportError("--from must not be after --to")

    _check_readable_dir(settings.data_dir)
    warnings: list[str] = []
    if not settings.index_db_path.exists():
        warnings.append(f"no index database in the data directory ({settings.index_db_path.name})")
    elif not _has_marks_table(settings.index_db_path):
        warnings.append("the index database has no ride_marks table (created before D-133)")
    sessions, stored_marks = _load_sessions_and_marks(
        settings.index_db_path,
        owner=owner,
        from_ms=from_ms,
        to_ms=to_ms,
    )

    windows: list[tuple[int, int, str]] = []
    for session in sessions:
        session_dir = settings.sessions_dir / session.session_id
        window = marks.ride_window_ms(session_dir, session.created_utc)
        if window is not None:
            start_ms, end_ms = window
            windows.append((start_ms, end_ms, session.session_id))
    windows.sort(key=lambda item: (item[0], item[2]))

    lines: list[str] = []
    outside_window = 0
    multi_window = 0
    for mark in stored_marks:
        hits = [(start, sid) for start, end, sid in windows if start <= mark.t_utc <= end]
        if not hits:
            outside_window += 1
        elif len(hits) > 1:
            multi_window += 1  # one line per window, as each ride's GET /marks lists it
        for start_ms, session_id in hits:
            rec = _build_record(session_id, start_ms, mark, include_notes=include_notes)
            lines.append(json.dumps(rec, ensure_ascii=False))
    if multi_window:
        warnings.append(f"{multi_window} mark(s) fall inside more than one session window")
    if owner is None:
        # Mark ids are unique per owner only; without --owner two owners may share a mark_id.
        warnings.append("no --owner given: marks of every principal are exported")

    _write_jsonl_atomic(out_path, lines)
    return ExportSummary(
        exported=len(lines),
        outside_window=outside_window,
        sessions_scanned=len(sessions),
        multi_window=multi_window,
        warnings=tuple(warnings),
    )
