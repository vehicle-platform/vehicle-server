"""Rider notifications (D-123, PROVISIONAL): computed on the server, pulled by the app.

After each ride ingest a fixed rule set writes rows into `notifications.sqlite`:
`ride_summary` (the stored class-B values), `data_quality` (the report status and the inputs a
ride summary lacked) and `outlook` (a pre-ride note from the device's last five rides). A
`fault` kind exists in the API but nothing writes it yet: the server holds only the static
fault catalog (`faults.py`, no per-session matching) and the stored reports carry no DTC or
fault data, so there is nothing to match against. All text comes from the fixed Turkish
templates below and every number from stored computed data (invariant 7); no LLM is involved.

Rows are keyed by `device_id` (the uploader); the vehicle and the readers are resolved at read
time from the accounts, so binding a device later or claiming a vehicle needs no rewrite.
Read state is per principal (`user:<name>`, `operator` or a device id).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from vehicle_server import index, ride_summary, rider_text
from vehicle_server.config import Settings

log = logging.getLogger(__name__)

KINDS = ("ride_summary", "fault", "data_quality", "outlook", "anomaly")
SEVERITIES = ("info", "warning", "critical")
MAX_LIMIT = 100
OUTLOOK_RIDES = 5
MAX_LABELS = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id TEXT,
    session_id TEXT,
    kind TEXT NOT NULL,
    fault_id TEXT,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    dedupe_key TEXT NOT NULL UNIQUE,
    rule_id TEXT
);
CREATE INDEX IF NOT EXISTS notifications_device ON notifications(device_id);
CREATE TABLE IF NOT EXISTS notification_reads (
    principal TEXT NOT NULL,
    notification_id INTEGER NOT NULL REFERENCES notifications(id) ON DELETE CASCADE,
    PRIMARY KEY (principal, notification_id)
);
"""


@dataclass(frozen=True)
class Draft:
    """A notification before it is stored."""

    kind: str
    severity: str
    title: str
    body: str
    session_id: str | None = None
    fault_id: str | None = None
    rule_id: str | None = None  # anomaly only: the defs alert rule (D-129) that fired


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _migrate(conn: sqlite3.Connection) -> None:
    """Adds columns that older databases lack (the schema above is `CREATE IF NOT EXISTS`)."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(notifications)")}
    if "rule_id" not in columns:
        try:
            conn.execute("ALTER TABLE notifications ADD COLUMN rule_id TEXT")
        except sqlite3.OperationalError:  # a concurrent opener added it first
            pass


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(_SCHEMA)
        _migrate(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- rules (pure)


def ride_summary_draft(session_id: str, values: dict[str, float]) -> Draft | None:
    sentence = rider_text.ride_sentence(values, "tr")
    if sentence is None:
        return None
    return Draft("ride_summary", "info", "Sürüş özeti", sentence, session_id=session_id)


def _root_labels(missing: list[str]) -> list[str]:
    """Human labels of the missing inputs, raw sensors first (derived ones follow from them)."""
    raw = [m for m in missing if not m.startswith("derived.")]
    chosen = raw or missing
    labels: dict[str, None] = {}
    for name in chosen:
        labels.setdefault(rider_text.input_label(name), None)
    return list(labels)


def data_quality_draft(
    session_id: str, report: dict[str, Any], block: dict[str, Any] | None
) -> Draft | None:
    status = report.get("status")
    missing = ride_summary.missing_inputs(block) if block else []
    bad = status in ("warn", "fail")
    if not bad and not missing:
        return None
    parts: list[str] = []
    if bad:
        loss = (report.get("loss") or {}).get("loss_percent")
        text = "Kayıt kalitesi düşük" if status == "fail" else "Kayıtta küçük sorunlar var"
        if isinstance(loss, (int, float)) and not isinstance(loss, bool):
            text += f": veri kaybı %{rider_text.format_value('loss', float(loss), None, 'tr')}"
        parts.append(text + ".")
    if missing:
        labels = _root_labels(missing)
        shown = ", ".join(labels[:MAX_LABELS])
        more = " ve diğerleri" if len(labels) > MAX_LABELS else ""
        parts.append(f"Bu sürüşte şu veriler eksik: {shown}{more}.")
    title = "Veri kalitesi sorunu" if bad else "Eksik veri"
    return Draft(
        "data_quality",
        "warning" if status == "fail" else "info",
        title,
        " ".join(parts),
        session_id=session_id,
    )


def outlook_draft(rides: list[tuple[dict[str, float], str | None]]) -> Draft | None:
    """Next-ride note from the last rides: (computed scalars, report status), newest first."""
    if not rides:
        return None
    warmups = [v["ride_warmup_time"] for v, _ in rides if "ride_warmup_time" in v]
    count = len(rides)
    parts = [f"Son {count} sürüşe göre bir sonraki sürüş için notlar."]
    if warmups:
        mean = sum(warmups) / len(warmups)
        parts.append(f"Motor genelde yaklaşık {rider_text.format_duration(mean)} içinde ısınıyor.")
    else:
        parts.append("Isınma süresi son sürüşlerde hesaplanamadı.")
    last_status = rides[0][1]
    if last_status in ("warn", "fail"):
        parts.append("Son sürüşün kaydında sorun vardı; bağlantıyı kontrol et.")
    else:
        parts.append("Son sürüşün kaydı sorunsuzdu.")
    return Draft("outlook", "info", "Bir sonraki sürüş", " ".join(parts))


# ---------------------------------------------------------------- storage


def _upsert(conn: sqlite3.Connection, device_id: str | None, draft: Draft) -> None:
    key = "|".join([device_id or "", draft.session_id or "", draft.kind, draft.fault_id or ""])
    row = conn.execute(
        "SELECT id, title, body, severity FROM notifications WHERE dedupe_key = ?", (key,)
    ).fetchone()
    if row is not None:
        if (row["title"], row["body"], row["severity"]) == (
            draft.title,
            draft.body,
            draft.severity,
        ):
            return  # unchanged: keep the id and everyone's read state
        if draft.kind == "outlook":
            conn.execute("DELETE FROM notifications WHERE id = ?", (row["id"],))  # new id: unread
        else:
            conn.execute(
                "UPDATE notifications SET title = ?, body = ?, severity = ? WHERE id = ?",
                (draft.title, draft.body, draft.severity, row["id"]),
            )
            return
    conn.execute(
        "INSERT INTO notifications (device_id, session_id, kind, fault_id, severity, title, "
        "body, created_utc, dedupe_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            device_id,
            draft.session_id,
            draft.kind,
            draft.fault_id,
            draft.severity,
            draft.title,
            draft.body,
            _now(),
            key,
        ),
    )


def _recent_rides(
    settings: Settings, device_id: str | None
) -> list[tuple[dict[str, float], str | None]]:
    rows = [r for r in index.list_sessions(settings.index_db_path) if r.device_id == device_id]
    rows.sort(key=lambda r: (r.created_utc or "", r.imported_utc), reverse=True)
    out: list[tuple[dict[str, float], str | None]] = []
    for row in rows[:OUTLOOK_RIDES]:
        block = ride_summary.read_summary_block(settings.sessions_dir / row.session_id)
        out.append((ride_summary.computed_scalars(block) if block else {}, row.status))
    return out


def generate_for_session(settings: Settings, session_id: str) -> int:
    """(Re)builds the notifications of one stored session; returns how many rows it keeps.

    Idempotent: rows are keyed by (device, session, kind), so a second call changes nothing.
    Raises on a missing session; the ingest wraps it so a failure never fails the upload.
    """
    row = index.get_session(settings.index_db_path, session_id)
    session_dir = settings.sessions_dir / session_id
    if row is None or not (session_dir / "report.json").is_file():
        raise FileNotFoundError(f"unknown session: {session_id}")
    report = json.loads((session_dir / "report.json").read_text())
    block = ride_summary.read_summary_block(session_dir)
    drafts: list[Draft] = []
    if block is not None:
        summary = ride_summary_draft(session_id, ride_summary.computed_scalars(block))
        if summary is not None:
            drafts.append(summary)
    quality = data_quality_draft(session_id, report, block)
    if quality is not None:
        drafts.append(quality)
    with _connect(settings.notifications_db_path) as conn:
        keep = {d.kind for d in drafts}
        stale = conn.execute(
            "SELECT id, kind FROM notifications WHERE session_id = ? AND device_id IS ? "
            "AND kind != 'anomaly'",  # anomaly rows belong to the alert replay (D-129)
            (session_id, row.device_id),
        ).fetchall()
        for old in stale:
            if old["kind"] not in keep:
                conn.execute("DELETE FROM notifications WHERE id = ?", (old["id"],))
        for draft in drafts:
            _upsert(conn, row.device_id, draft)
        outlook = outlook_draft(_recent_rides(settings, row.device_id))
        if outlook is not None:
            _upsert(conn, row.device_id, outlook)
    return len(drafts) + (outlook is not None)


def generate_safely(settings: Settings, session_id: str) -> str | None:
    """The ingest hook: never raises; returns the error text when the generator failed."""
    try:
        generate_for_session(settings, session_id)
    except Exception as exc:  # noqa: BLE001 - a notification must never fail an ingest
        log.warning("notification generation failed for %s: %s", session_id, type(exc).__name__)
        return f"{type(exc).__name__}: {exc}"[:200]
    return None


def add_anomaly(
    db_path: Path,
    device_id: str | None,
    draft: Draft,
    dedupe_suffix: str,
    created_utc: str | None = None,
) -> int | None:
    """Stores one in-ride anomaly (D-129); returns its id, None when the key already exists.

    Unlike the per-ride kinds an anomaly is an event: the key carries `dedupe_suffix` (the event
    time), so the same rule can notify again later while a replay of the same ride is idempotent.
    """
    key = "|".join(
        [device_id or "", draft.session_id or "", "anomaly", draft.rule_id or "", dedupe_suffix]
    )
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO notifications (device_id, session_id, kind, fault_id, severity, "
            "title, body, created_utc, dedupe_key, rule_id) VALUES (?, ?, 'anomaly', ?, ?, ?, ?, "
            "?, ?, ?)",
            (
                device_id,
                draft.session_id,
                draft.fault_id,
                draft.severity,
                draft.title,
                draft.body,
                created_utc or _now(),
                key,
                draft.rule_id,
            ),
        )
        return cur.lastrowid if cur.rowcount else None


def has_live_anomaly(
    db_path: Path, device_id: str | None, rule_id: str, around: datetime, window_s: float
) -> bool:
    """True when a live anomaly (no session) of the rule exists on the device near `around`."""
    if not db_path.is_file():
        return False
    low = (around - timedelta(seconds=window_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
    high = (around + timedelta(seconds=window_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM notifications WHERE kind = 'anomaly' AND session_id IS NULL "
            "AND device_id IS ? AND rule_id = ? AND created_utc BETWEEN ? AND ? LIMIT 1",
            (device_id, rule_id, low, high),
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------- reading


def _scope_clause(devices: frozenset[str] | None) -> tuple[str, list[str]]:
    if devices is None:
        return "1 = 1", []
    if not devices:
        return "0 = 1", []
    return f"device_id IN ({','.join('?' * len(devices))})", sorted(devices)


def list_notifications(
    db_path: Path,
    principal: str,
    devices: frozenset[str] | None,
    vehicle_of: dict[str, str],
    since_id: int,
    limit: int,
) -> dict[str, Any]:
    """Notifications of the scope with id > since_id, ascending; `devices` None = all."""
    if not db_path.is_file():
        return {"notifications": [], "latest_id": since_id}
    clause, params = _scope_clause(devices)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT n.*, (r.notification_id IS NOT NULL) AS is_read FROM notifications n "
            "LEFT JOIN notification_reads r ON r.notification_id = n.id AND r.principal = ? "
            f"WHERE n.id > ? AND {clause.replace('device_id', 'n.device_id')} "
            "ORDER BY n.id ASC LIMIT ?",
            (principal, since_id, *params, limit),
        ).fetchall()
    items = [
        {
            "id": r["id"],
            "vehicle_id": vehicle_of.get(r["device_id"]) if r["device_id"] else None,
            "kind": r["kind"],
            "severity": r["severity"],
            "title": r["title"],
            "body": r["body"],
            "session_id": r["session_id"],
            "fault_id": r["fault_id"],
            "rule_id": r["rule_id"],
            "created_utc": r["created_utc"],
            "read": bool(r["is_read"]),
        }
        for r in rows
    ]
    return {"notifications": items, "latest_id": items[-1]["id"] if items else since_id}


def mark_read(
    db_path: Path, principal: str, devices: frozenset[str] | None, notification_id: int
) -> bool:
    """False when the notification does not exist in the caller's scope."""
    if not db_path.is_file():
        return False
    clause, params = _scope_clause(devices)
    with _connect(db_path) as conn:
        row = conn.execute(
            f"SELECT id FROM notifications WHERE id = ? AND {clause}", (notification_id, *params)
        ).fetchone()
        if row is None:
            return False
        conn.execute(
            "INSERT OR IGNORE INTO notification_reads (principal, notification_id) VALUES (?, ?)",
            (principal, notification_id),
        )
    return True


def mark_all_read(db_path: Path, principal: str, devices: frozenset[str] | None) -> None:
    if not db_path.is_file():
        return
    clause, params = _scope_clause(devices)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO notification_reads (principal, notification_id) "
            f"SELECT ?, id FROM notifications WHERE {clause}",
            (principal, *params),
        )
