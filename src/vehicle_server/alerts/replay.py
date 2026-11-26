"""Post-ride replay of the alert rules over a stored session (D-129 item 3).

The stored `did.*` series (the same `SessionInputs` the derived signals read, so only valid
samples) are merged into one time-ordered stream and fed to the very `AlertEngine` the live
path uses, so every live alert also exists in the ride record. The engine's clock is the
series axis (device_time_ms / 1000, relative to the first sample): a replay is deterministic.

Each fired alert becomes an `anomaly` notification of the session (`session_id` set; the key
holds the session and the offset, so re-running a replay changes nothing). An alert that was
already raised live on the same device (a notification without a session, same rule, within
LIVE_MATCH_S of the alert's wall-clock time, derived from the session's `created_utc` plus the
offset) is not stored a second time. Without a `created_utc` the live match is skipped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from vehicle_server import index, notifications
from vehicle_server.alerts import live
from vehicle_server.alerts.engine import AlertEngine, AlertEvent
from vehicle_server.config import Settings
from vehicle_server.derived.inputs import SessionInputs

log = logging.getLogger(__name__)

LIVE_MATCH_S = 120.0


@dataclass(frozen=True)
class ReplayResult:
    events: list[AlertEvent]  # alert and clear events, in time order, ts = seconds from start
    start_s: float  # series time of the first sample
    stored: int = 0
    skipped_live: int = 0

    @property
    def alerts(self) -> list[AlertEvent]:
        return [e for e in self.events if e.kind == "alert"]


def replay_inputs(inputs: SessionInputs, engine: AlertEngine | None = None) -> ReplayResult:
    """Runs the rules over the session's series; pure (no storage)."""
    engine = engine or AlertEngine()
    samples: list[tuple[int, str, float]] = []
    for name in sorted(engine.signals):
        if not name.startswith("did."):
            continue  # derived.* rule inputs have no stored series here
        series = inputs.series(name)
        if series is None:
            continue
        samples.extend((t, name, v) for t, v in zip(series.times, series.values, strict=True))
    if not samples:
        return ReplayResult([], 0.0)
    samples.sort()
    start_ms = samples[0][0]
    events: list[AlertEvent] = []
    i = 0
    while i < len(samples):
        t_ms = samples[i][0]
        group: dict[str, float] = {}
        while i < len(samples) and samples[i][0] == t_ms:
            group[samples[i][1]] = samples[i][2]
            i += 1
        events += engine.feed((t_ms - start_ms) / 1000.0, group)
    return ReplayResult(events, start_ms / 1000.0)


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def replay_session(settings: Settings, session_id: str, store: bool = True) -> ReplayResult:
    """Replays a stored session; with `store` the alerts become anomaly notifications."""
    row = index.get_session(settings.index_db_path, session_id)
    session_dir = settings.sessions_dir / session_id
    if row is None or not (session_dir / "report.json").is_file():
        raise FileNotFoundError(f"unknown session: {session_id}")
    result = replay_inputs(SessionInputs(session_dir))
    if not store or not result.alerts:
        return result
    started = _parse_utc(row.created_utc)
    rules = {r.id: r for r in AlertEngine().rules}
    stored = skipped = 0
    for event in result.alerts:
        rule = rules[event.rule_id]
        label = rule.signal.partition(".")[2].lower().replace("_", " ")
        template_key, template_params = live.body_template(event, label, rule.sustain_s)
        body = notifications.render_alert_body(template_key, template_params, "en")
        when = started + timedelta(seconds=event.ts) if started is not None else None
        if when is not None and notifications.has_live_anomaly(
            settings.notifications_db_path,
            row.device_id,
            event.rule_id,
            when,
            LIVE_MATCH_S,
        ):
            skipped += 1
            continue
        draft = live.notification_draft(event, body, template_key, template_params)
        draft = notifications.Draft(
            kind=draft.kind,
            severity=draft.severity,
            title=draft.title,
            body=draft.body,
            session_id=session_id,
            rule_id=draft.rule_id,
            template_key=draft.template_key,
            template_params=draft.template_params,
        )
        added = notifications.add_anomaly(
            settings.notifications_db_path,
            row.device_id,
            draft,
            dedupe_suffix=f"replay-{int(event.ts * 1000)}",
            created_utc=when.strftime("%Y-%m-%dT%H:%M:%SZ") if when is not None else None,
        )
        stored += 1 if added is not None else 0
    return ReplayResult(result.events, result.start_s, stored, skipped)


def replay_safely(settings: Settings, session_id: str) -> str | None:
    """The ingest hook: never raises; returns the error text when the replay failed."""
    try:
        replay_session(settings, session_id)
    except Exception as exc:  # noqa: BLE001 - an alert replay must never fail an ingest
        log.warning("alert replay failed for %s: %s", session_id, type(exc).__name__)
        return f"{type(exc).__name__}: {exc}"[:200]
    return None


def describe(event: AlertEvent) -> str:
    """One printable line for the CLI."""
    value = "-" if event.value is None else f"{event.value:.1f} {event.unit}"
    return f"{event.ts:9.1f} s  {event.kind:<5}  {event.rule_id}  {event.alert_class}  {value}"
