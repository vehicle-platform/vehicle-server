"""Rider notifications (D-123, D-125, PROVISIONAL): computed on the server, pulled by the app.

After each ride ingest a fixed rule set writes rows into `notifications.sqlite`:
`ride_summary` (the stored class-B values), `data_quality` (the report status and the inputs a
ride summary lacked) and `outlook` (a pre-ride note from the device's last five rides). A
`fault` kind exists in the API but nothing writes it yet: the server holds only the static
fault catalog (`faults.py`, no per-session matching) and the stored reports carry no DTC or
fault data, so there is nothing to match against.

Notifications are stored language-neutral (`template_key` + `template_params` with computed
numeric values only, invariant 7) and rendered at read time in the caller's locale from
`locales/<locale>.json`; no LLM is involved. Legacy rows without a `template_key` keep and
return their stored `title` and `body` text verbatim.

Rows are keyed by `device_id` (the uploader); the vehicle and the readers are resolved at read
time from the accounts, so binding a device later or claiming a vehicle needs no rewrite.
Read state is per principal (`user:<name>`, `operator` or a device id).
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from vehicle_server import i18n, index, ride_summary, rider_text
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
    rule_id TEXT,
    template_key TEXT,
    template_params TEXT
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
    template_key: str | None = None
    template_params: dict[str, Any] | None = None


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _migrate(conn: sqlite3.Connection) -> None:
    """Adds columns that older databases lack (the schema above is `CREATE IF NOT EXISTS`)."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(notifications)")}
    for col in ("rule_id", "template_key", "template_params"):
        if col not in columns:
            try:
                conn.execute(f"ALTER TABLE notifications ADD COLUMN {col} TEXT")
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


# ---------------------------------------------------------------- rendering (pure)


def render_alert_title(
    rule_id: str | None, stored: str, locale: i18n.Locale = i18n.DEFAULT_LOCALE
) -> str:
    """The defs text of an alert rule in `locale`. A text that is no longer the one of the rule
    (a row of an older defs version) has no translation and stays as stored."""
    if rule_id is None:
        return stored
    if i18n.load("en")["alerts"]["rule_text"].get(rule_id) != stored:
        return stored
    return str(i18n.load(locale)["alerts"]["rule_text"][rule_id])


def render_alert_body(
    template_key: str, params: dict[str, Any], locale: i18n.Locale = i18n.DEFAULT_LOCALE
) -> str:
    """Renders code-generated alert detail text in `locale` from stored numeric parameters."""
    texts = i18n.load(locale)["alerts"]
    if template_key == "anomaly_absent":
        sustain = float(params["sustain_s"])
        sustain_text = i18n.format_decimal(sustain, 2, locale, strip=True)
        return str(texts["absent"]).format(signal=params["signal"], sustain=sustain_text)
    val = i18n.format_decimal(float(params["value"]), 1, locale)
    unit = rider_text.display_unit(str(params.get("unit", "")))
    text = str(texts["measured"]).format(value=val, unit=unit)
    threshold = params.get("threshold")
    if isinstance(threshold, (int, float)) and not isinstance(threshold, bool):
        thr = i18n.format_decimal(float(threshold), 1, locale)
        text += str(texts["threshold_suffix"]).format(threshold=thr, unit=unit)
    return text + "."


def _render_data_quality(params: dict[str, Any], locale: i18n.Locale) -> tuple[str, str]:
    texts = i18n.load(locale)["notifications"]["data_quality"]
    status = params.get("status")
    bad = status in ("warn", "fail")
    parts: list[str] = []
    if bad:
        text = str(texts["status_fail"] if status == "fail" else texts["status_warn"])
        loss = params.get("loss_percent")
        if isinstance(loss, (int, float)) and not isinstance(loss, bool):
            formatted = rider_text.format_value("loss", float(loss), None, locale)
            text += str(texts["loss_suffix"]).format(loss=formatted)
        parts.append(text + ".")
    missing = params.get("missing") or []
    if missing:
        labels: dict[str, None] = {}
        for name in missing:
            labels.setdefault(rider_text.input_label(str(name), locale), None)
        label_list = list(labels)
        shown = ", ".join(label_list[:MAX_LABELS])
        more = str(texts["more"]) if len(label_list) > MAX_LABELS else ""
        parts.append(str(texts["missing_line"]).format(shown=shown, more=more))
    title = str(texts["title_bad"] if bad else texts["title_missing"])
    return title, " ".join(parts)


def _render_outlook(params: dict[str, Any], locale: i18n.Locale) -> tuple[str, str]:
    texts = i18n.load(locale)["notifications"]["outlook"]
    count = int(params["count"])
    header = str(texts["header_one"]) if count == 1 else str(texts["header"]).format(count=count)
    parts = [header]
    warmup = params.get("warmup_mean_s")
    if isinstance(warmup, (int, float)) and not isinstance(warmup, bool):
        dur = rider_text.format_duration(float(warmup), locale)
        parts.append(str(texts["warmup"]).format(duration=dur))
    else:
        parts.append(str(texts["warmup_none"]))
    parts.append(str(texts["last_bad"] if params.get("last_bad") else texts["last_ok"]))
    return str(texts["title"]), " ".join(parts)


def render_notification(
    template_key: str | None,
    params: dict[str, Any] | None,
    fallback_title: str,
    fallback_body: str,
    locale: i18n.Locale = i18n.DEFAULT_LOCALE,
    rule_id: str | None = None,
) -> tuple[str, str]:
    """Renders (title, body) in `locale`; legacy rows without a key keep their stored text."""
    if not template_key or params is None:
        return fallback_title, fallback_body
    if template_key == "ride_summary":
        title = str(i18n.load(locale)["notifications"]["ride_summary"]["title"])
        sentence = rider_text.ride_sentence(params, locale)
        return title, sentence if sentence is not None else fallback_body
    if template_key == "data_quality":
        return _render_data_quality(params, locale)
    if template_key == "outlook":
        return _render_outlook(params, locale)
    if template_key in ("anomaly_absent", "anomaly_measured"):
        title = render_alert_title(rule_id, fallback_title, locale)
        return title, render_alert_body(template_key, params, locale)
    return fallback_title, fallback_body


# ---------------------------------------------------------------- rules (pure)


def _usable_scalars(values: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in rider_text.SENTENCE_NAMES:
        val = values.get(name)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
            out[name] = float(val)
    return out


def ride_summary_draft(
    session_id: str, values: dict[str, float], locale: i18n.Locale = i18n.DEFAULT_LOCALE
) -> Draft | None:
    params = _usable_scalars(values)
    if not params:
        return None
    title, body = render_notification("ride_summary", params, "", "", locale)
    return Draft(
        "ride_summary",
        "info",
        title,
        body,
        session_id=session_id,
        template_key="ride_summary",
        template_params=params,
    )


def _root_inputs(missing: list[str]) -> list[str]:
    """Canonical missing input keys, raw sensors first (derived ones follow from them)."""
    raw = [m for m in missing if not m.startswith("derived.")]
    chosen = raw or missing
    return list(dict.fromkeys(chosen))


def data_quality_draft(
    session_id: str,
    report: dict[str, Any],
    block: dict[str, Any] | None,
    locale: i18n.Locale = i18n.DEFAULT_LOCALE,
) -> Draft | None:
    status = report.get("status")
    missing = ride_summary.missing_inputs(block) if block else []
    bad = status in ("warn", "fail")
    if not bad and not missing:
        return None
    loss_raw = (report.get("loss") or {}).get("loss_percent") if bad else None
    loss = (
        float(loss_raw)
        if isinstance(loss_raw, (int, float)) and not isinstance(loss_raw, bool)
        else None
    )
    params: dict[str, Any] = {
        "status": status,
        "loss_percent": loss,
        "missing": _root_inputs(missing) if missing else [],
    }
    title, body = render_notification("data_quality", params, "", "", locale)
    return Draft(
        "data_quality",
        "warning" if status == "fail" else "info",
        title,
        body,
        session_id=session_id,
        template_key="data_quality",
        template_params=params,
    )


def outlook_draft(
    rides: list[tuple[dict[str, float], str | None]], locale: i18n.Locale = i18n.DEFAULT_LOCALE
) -> Draft | None:
    """Next-ride note from the last rides: (computed scalars, report status), newest first."""
    if not rides:
        return None
    warmups = [v["ride_warmup_time"] for v, _ in rides if "ride_warmup_time" in v]
    params: dict[str, Any] = {
        "count": len(rides),
        "warmup_mean_s": (sum(warmups) / len(warmups)) if warmups else None,
        "last_bad": rides[0][1] in ("warn", "fail"),
    }
    title, body = render_notification("outlook", params, "", "", locale)
    return Draft(
        "outlook",
        "info",
        title,
        body,
        template_key="outlook",
        template_params=params,
    )


# ---------------------------------------------------------------- storage


def _encode_params(params: dict[str, Any] | None) -> str | None:
    if params is None:
        return None
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def _decode_params(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _upsert(conn: sqlite3.Connection, device_id: str | None, draft: Draft) -> None:
    key = "|".join([device_id or "", draft.session_id or "", draft.kind, draft.fault_id or ""])
    encoded = _encode_params(draft.template_params)
    row = conn.execute(
        "SELECT id, title, body, severity, template_key, template_params "
        "FROM notifications WHERE dedupe_key = ?",
        (key,),
    ).fetchone()
    if row is not None:
        if (
            row["title"],
            row["body"],
            row["severity"],
            row["template_key"],
            row["template_params"],
        ) == (
            draft.title,
            draft.body,
            draft.severity,
            draft.template_key,
            encoded,
        ):
            return  # unchanged: keep the id and everyone's read state
        if draft.kind == "outlook":
            conn.execute("DELETE FROM notifications WHERE id = ?", (row["id"],))  # new id: unread
        else:
            conn.execute(
                "UPDATE notifications SET title = ?, body = ?, severity = ?, "
                "template_key = ?, template_params = ? WHERE id = ?",
                (draft.title, draft.body, draft.severity, draft.template_key, encoded, row["id"]),
            )
            return
    conn.execute(
        "INSERT INTO notifications (device_id, session_id, kind, fault_id, severity, title, "
        "body, created_utc, dedupe_key, template_key, template_params) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
            draft.template_key,
            encoded,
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
    encoded = _encode_params(draft.template_params)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO notifications (device_id, session_id, kind, fault_id, severity, "
            "title, body, created_utc, dedupe_key, rule_id, template_key, template_params) "
            "VALUES (?, ?, 'anomaly', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                draft.template_key,
                encoded,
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
    locale: i18n.Locale = i18n.DEFAULT_LOCALE,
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
    items = []
    for r in rows:
        title, body = render_notification(
            r["template_key"],
            _decode_params(r["template_params"]),
            r["title"],
            r["body"],
            locale,
            r["rule_id"],
        )
        items.append(
            {
                "id": r["id"],
                "vehicle_id": vehicle_of.get(r["device_id"]) if r["device_id"] else None,
                "kind": r["kind"],
                "severity": r["severity"],
                "title": title,
                "body": body,
                "session_id": r["session_id"],
                "fault_id": r["fault_id"],
                "rule_id": r["rule_id"],
                "created_utc": r["created_utc"],
                "read": bool(r["is_read"]),
            }
        )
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
