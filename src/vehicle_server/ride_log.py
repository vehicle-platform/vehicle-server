"""Converts one binary ride log of rt-core (`.rlg`, D-154) to Parquet plus a JSON report.

The layout and the reader come from the pinned vehicle-defs (`vehicle_defs.ride_log`). The log has
no UTC time and no session id of the phone contract, so a converted file is not a stored session:
it is written where the caller says and never enters the index.

Parquet, long format, one row per DID sample, derived value, ride summary and ride boundary:
    log_session  session number on the card (not a server session id)
    time_ms      rt-core time since boot, with the u32 wrap (49.7 days) removed
    kind         did / derived / ride / epoch
    code         the DID, the index in the firmware's derived table, or the epoch counter
    signal, unit the defs name and unit; null if this defs version cannot name the code
    state        DID state, derived status, or open / closed for an epoch
    flag         why a derived value is invalid (null for a DID and an epoch)
    ride_closed  whether a ride summary belongs to a closed ride (null for the other kinds)
    value        physical value; null unless the state is `valid` and the value is finite
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from vehicle_server import signals
from vehicle_server.defs import defs_version, ride_log, vehicle_derived

_WRAP = 1 << 32
_VALID = "valid"

SCHEMA = pa.schema(
    [
        ("log_session", pa.int64()),
        ("time_ms", pa.int64()),
        ("kind", pa.string()),
        ("code", pa.int64()),
        ("signal", pa.string()),
        ("unit", pa.string()),
        ("state", pa.string()),
        ("flag", pa.string()),
        ("ride_closed", pa.bool_()),
        ("value", pa.float64()),
    ]
)


class RideLogError(ValueError):
    """The file holds no readable ride log, or an output already exists."""


def _unwrap(previous: int | None, stamp: int) -> int:
    """The u32 stamp on a running axis: the candidate nearest to the previous record, because
    records may be slightly out of order (a sample is stamped before it is logged)."""
    if previous is None:
        return stamp
    return previous + (stamp - previous + _WRAP // 2) % _WRAP - _WRAP // 2


def _name(record: Any, names_known: bool) -> tuple[int, str | None, str | None]:
    """(code, signal, unit) of a did, derived or ride record."""
    if record.name == "did":
        code = record.values["did"]
        found = signals.catalog_signal(code)
        return (code, found[0], found[1]["unit"]) if found else (code, None, None)
    code = record.values["index"]
    if not names_known or code >= len(ride_log.DERIVED_NAMES):
        return code, None, None
    name = ride_log.DERIVED_NAMES[code]
    return code, name, vehicle_derived.SIGNALS[name]["unit"]


def _row(record: Any, names_known: bool) -> dict[str, Any]:
    values = record.values
    if record.name == "epoch":
        return {"code": values["counter"], "state": "open" if values["open"] else "closed"}
    code, signal, unit = _name(record, names_known)
    state = values["state"] if record.name == "did" else values["status"]
    usable = state == _VALID and math.isfinite(values["value"])
    return {
        "code": code,
        "signal": signal,
        "unit": unit,
        "state": str(state),
        "flag": str(values["flag"]) if "flag" in values else None,
        "ride_closed": bool(values["closed"]) if "closed" in values else None,
        "value": values["value"] if usable else None,
    }


def build(data: bytes) -> tuple[pa.Table, dict[str, Any]]:
    """The table and the report of one log file."""
    log = ride_log.read_log(data)
    if log.session is None:
        raise RideLogError("no valid ride log block in the file")
    rows: list[dict[str, Any]] = []
    firmware: str | None = None
    first: int | None = None
    now: int | None = None
    for record in log.records:
        now = _unwrap(now, record.time_ms)
        first = now if first is None else min(first, now)
        if record.name == "meta":
            firmware = record.values["text"]
            continue
        rows.append(
            {
                "log_session": log.session,
                "time_ms": now,
                "kind": record.name,
                **_row(record, log.names_known),
            }
        )
    last = max((row["time_ms"] for row in rows), default=first)
    unnamed = {row["code"] for row in rows if row["kind"] != "epoch" and row["signal"] is None}
    report = {
        "log_session": log.session,
        "firmware_version": firmware,
        "defs_version": defs_version(),
        "table_id": log.table_id,
        "expected_table_id": ride_log.TABLE_ID,
        "derived_names_known": log.names_known,
        "closed": log.closed,
        "duration_ms": last - first if last is not None and first is not None else 0,
        "records": dict(Counter(row["kind"] for row in rows)),
        "unnamed_codes": len(unnamed),
        "blocks": log.blocks,
        "bad_blocks": log.bad_blocks,
        "missing_blocks": log.missing_blocks,
        "unused_blocks": log.unused_blocks,
        "cut_bytes": log.cut_bytes,
        "dropped_records": log.dropped,
        "unknown_records": log.unknown_records,
        "malformed_records": log.malformed_records,
    }
    return pa.Table.from_pylist(rows, schema=SCHEMA), report


def _write_atomically(path: Path, write: Callable[[Path], None]) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    staged = Path(name)
    try:
        write(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def convert(source: Path, out_dir: Path, *, force: bool = False) -> tuple[Path, dict[str, Any]]:
    """Write `<stem>.parquet` and `<stem>.report.json`; returns the Parquet path and the report."""
    parquet_path = out_dir / f"{source.stem}.parquet"
    report_path = out_dir / f"{source.stem}.report.json"
    existing = [p.name for p in (parquet_path, report_path) if p.exists()]
    if existing and not force:
        raise RideLogError(f"already exists in {out_dir}: {', '.join(existing)} (use --force)")
    table, report = build(source.read_bytes())
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomically(parquet_path, lambda path: pq.write_table(table, path))
    text = json.dumps(report, indent=2) + "\n"
    _write_atomically(report_path, lambda path: _write_text(path, text))
    return parquet_path, report
