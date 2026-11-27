"""Offline JSONL export of ride event marks for training (G6-3, G8-1, D-133 items 4-5, proposed).

Exports one JSON line per mark whose `t_utc` falls inside a stored session's inclusive
`[start_ms, end_ms]` window, reusing `marks.ride_window_ms` (the exact window rule of
`GET /rides/{ride_id}/marks`) and `ride_summary.parse_utc_bound` for `--from`/`--to` filters.

Per D-133 item 5, each mark is also mapped onto the session's raw `device_time_ms` axis using
the session's Parquet files (`parquet.py` writes both `rx_utc` and `device_time_ms`):

    device_time_ms = t_utc - median(rx_utc_ms - device_time_ms)

Kind selection mirrors `vehicle-ml/src/vehicle_ml/dataset.py` line 164 (most rows among the
default ML kinds `("telemetry", "imu")`, ties broken by `KINDS` order), falling back in the
fixed order `("telemetry", "imu", "gps", "signals")`. Sessions with fewer than
`MIN_TIME_AXIS_ROWS` valid rows, missing Parquet files, or a backwards `device_time_ms` jump
(uint32 wrap or MCU reset) receive no `device_time_ms`/`time_kind` and emit one warning.

Output schema per line (proposed):
    {"session_id", "mark_id", "offset_s", "kind", "has_note",
     "device_time_ms"?, "time_kind"?, "note"?}

`note` is omitted unless `--include-notes` is explicitly requested (notes may hold personal text).
No GPS position and no `owner` token ever appear in the output (D-076).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from vehicle_server import index, marks, ride_summary
from vehicle_server.config import Settings

# Minimum paired (rx_utc, device_time_ms) rows required to compute a median clock offset
# robust to a single BLE receive-delay outlier (D-133 item 5).
MIN_TIME_AXIS_ROWS = 3

# Default base kinds of `vehicle-ml/src/vehicle_ml/dataset.py` (line 217, base selection at
# line 164: max rows, ties broken by KINDS index).
TIME_AXIS_BASE_KINDS: tuple[str, ...] = ("telemetry", "imu")

# Fixed fallback order matching `vehicle-ml/src/vehicle_ml/data/store.py` KINDS (line 18)
# restricted to kinds whose Parquet carries both `rx_utc` and `device_time_ms` (`parquet.py`).
TIME_AXIS_FALLBACK_ORDER: tuple[str, ...] = ("telemetry", "imu", "gps", "signals")


class MarksExportError(Exception):
    """Raised when marks export cannot read the store, parse bounds, or write the output."""


@dataclass(frozen=True)
class ExportSummary:
    exported: int
    outside_window: int
    sessions_scanned: int
    multi_window: int = 0  # marks inside more than one (overlapping) session window
    unmapped_marks: int = 0  # exported marks without device_time_ms/time_kind
    unmapped_sessions: int = 0  # sessions with exported marks whose time axis could not be mapped
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _StoredMark:
    id: str
    t_utc: int
    kind: str
    note: str | None


@dataclass(frozen=True)
class _SessionTimeAxis:
    time_kind: str
    offset_ms: int  # median(rx_utc_ms - device_time_ms) rounded to integer ms


def _parse_rx_utc_ms(raw: Any) -> int | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt_val = ride_summary.parse_utc_bound(raw, end=False)
    except ride_summary.BadRideQuery:
        return None
    return int(round(dt_val.timestamp() * 1000))


def _as_int_ms(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and math.isfinite(raw):
        return int(round(raw))
    return None


def _candidate_kinds_for_session(parquet_dir: Path) -> list[tuple[str, Path]]:
    """Order existing Parquet kinds: `vehicle-ml` base kind first, then fixed fallback order."""
    existing: dict[str, Path] = {}
    for kind in TIME_AXIS_FALLBACK_ORDER:
        path = parquet_dir / f"{kind}.parquet"
        if path.is_file():
            existing[kind] = path
    if not existing:
        return []

    base_counts: dict[str, int] = {}
    for kind in TIME_AXIS_BASE_KINDS:
        base_path = existing.get(kind)
        if base_path is None:
            continue
        try:
            base_counts[kind] = pq.read_metadata(base_path).num_rows
        except (OSError, pa.ArrowException):
            base_counts[kind] = -1

    ordered: list[str] = []
    valid_bases = {k: n for k, n in base_counts.items() if n >= 0}
    if valid_bases:
        # Mirror `vehicle-ml/src/vehicle_ml/dataset.py` line 164:
        # most rows wins; ties go to the earlier kind in KINDS (`TIME_AXIS_FALLBACK_ORDER`).
        base_kind = max(
            valid_bases,
            key=lambda kind: (valid_bases[kind], -TIME_AXIS_FALLBACK_ORDER.index(kind)),
        )
        ordered.append(base_kind)

    for kind in TIME_AXIS_FALLBACK_ORDER:
        if kind in existing and kind not in ordered:
            ordered.append(kind)
    return [(kind, existing[kind]) for kind in ordered]


def _resolve_session_time_axis(session_dir: Path) -> tuple[_SessionTimeAxis | None, str | None]:
    """Compute `(time_kind, offset_ms)` for a session, or `(None, reason)` if unmappable."""
    parquet_dir = session_dir / "parquet"
    candidates = _candidate_kinds_for_session(parquet_dir)
    if not candidates:
        return None, "no Parquet file with rx_utc and device_time_ms"

    first_reason: str | None = None
    for kind, path in candidates:
        try:
            schema = pq.read_schema(path)
        except (OSError, pa.ArrowException) as exc:
            if first_reason is None:
                first_reason = f"failed to read {kind}.parquet ({exc})"
            continue
        if "rx_utc" not in schema.names or "device_time_ms" not in schema.names:
            if first_reason is None:
                first_reason = f"{kind}.parquet is missing rx_utc or device_time_ms"
            continue
        try:
            table = pq.read_table(path, columns=["rx_utc", "device_time_ms"])
        except (OSError, pa.ArrowException) as exc:
            if first_reason is None:
                first_reason = f"failed to read {kind}.parquet ({exc})"
            continue

        rx_values = table.column("rx_utc").to_pylist()
        dev_values = table.column("device_time_ms").to_pylist()

        prev_dev: int | None = None
        deltas: list[int] = []
        for rx_raw, dev_raw in zip(rx_values, dev_values, strict=True):
            dev_ms = _as_int_ms(dev_raw)
            if dev_ms is not None:
                if prev_dev is not None and dev_ms < prev_dev:
                    # MCU reset or uint32 wrap on the device clock: refuse to guess or fall back.
                    return (
                        None,
                        f"{kind}.parquet device_time_ms goes backwards ({prev_dev} -> {dev_ms})",
                    )
                prev_dev = dev_ms
            rx_ms = _parse_rx_utc_ms(rx_raw)
            if rx_ms is not None and dev_ms is not None:
                deltas.append(rx_ms - dev_ms)

        if len(deltas) >= MIN_TIME_AXIS_ROWS:
            offset_ms = int(round(statistics.median(deltas)))
            return _SessionTimeAxis(time_kind=kind, offset_ms=offset_ms), None

        if first_reason is None:
            first_reason = (
                f"{kind}.parquet has only {len(deltas)} valid rx_utc/device_time_ms row(s) "
                f"(minimum {MIN_TIME_AXIS_ROWS})"
            )

    return None, first_reason or "no usable Parquet time axis"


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
    time_axis: _SessionTimeAxis | None = None,
) -> dict[str, Any]:
    has_note = bool(mark.note and mark.note.strip())
    record: dict[str, Any] = {
        "session_id": session_id,
        "mark_id": mark.id,
        "offset_s": round((mark.t_utc - start_ms) / 1000.0, 3),
        "kind": mark.kind,
        "has_note": has_note,
    }
    if time_axis is not None:
        record["device_time_ms"] = mark.t_utc - time_axis.offset_ms
        record["time_kind"] = time_axis.time_kind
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
    unmapped_marks = 0
    unmapped_sessions = 0
    time_axes: dict[str, _SessionTimeAxis | None] = {}
    for mark in stored_marks:
        hits = [(start, sid) for start, end, sid in windows if start <= mark.t_utc <= end]
        if not hits:
            outside_window += 1
        elif len(hits) > 1:
            multi_window += 1  # one line per window, as each ride's GET /marks lists it
        for start_ms, session_id in hits:
            if session_id not in time_axes:
                axis, reason = _resolve_session_time_axis(settings.sessions_dir / session_id)
                time_axes[session_id] = axis
                if axis is None:
                    unmapped_sessions += 1
                    warnings.append(f"session {session_id}: no device_time_ms mapping ({reason})")
            axis = time_axes[session_id]
            if axis is None:
                unmapped_marks += 1
            rec = _build_record(
                session_id,
                start_ms,
                mark,
                include_notes=include_notes,
                time_axis=axis,
            )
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
        unmapped_marks=unmapped_marks,
        unmapped_sessions=unmapped_sessions,
        warnings=tuple(warnings),
    )
