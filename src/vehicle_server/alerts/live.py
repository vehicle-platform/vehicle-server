"""Turns live stream batches into engine samples, and engine events into API payloads.

Live signal names reach the hub in two spellings: the mock feeds the CAN signal names of the
platform bus (`COOLANT_TEMP`), the MQTT path feeds VSS paths (D-109). Both are mapped to the
`did.<NAME>` names of the alert rules through the defs only: a VSS path maps via the `dbc2vss`
leaves of `gen/vss/vss_dbc.json`, and a CAN name is used when the rules reference `did.<name>`
(the DID and the platform-bus signal carry the same name and physical unit). Nothing is typed
by hand (invariant 2). A `<NAME>_VALID` companion (mock states, `Vehicle.Motorcycle.Validity.*`
over MQTT) that says "invalid" drops the sample of `<NAME>`; an unknown companion counts as valid.
Over MQTT every signal is a message of its own, so the caller keeps the flags between batches.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import cache
from typing import Any

from vehicle_server import i18n, notifications
from vehicle_server.alerts.engine import AlertEvent
from vehicle_server.defs import DEFS_ROOT
from vehicle_server.schemas.stream import StreamBatchDto


def _walk(node: dict[str, Any], path: str, out: dict[str, str]) -> None:
    if node.get("type") == "branch":
        for name, child in node.get("children", {}).items():
            _walk(child, f"{path}.{name}", out)
    else:
        mapping = node.get("dbc2vss")
        if isinstance(mapping, dict) and isinstance(mapping.get("signal"), str):
            out[path] = mapping["signal"]


@cache
def vss_to_can() -> dict[str, str]:
    """VSS path -> CAN signal name, from the defs-generated tree."""
    tree = json.loads((DEFS_ROOT / "gen" / "vss" / "vss_dbc.json").read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    _walk(tree["Vehicle"], "Vehicle", out)
    return out


def can_name(live_name: str) -> str:
    """The CAN signal name behind a live name (a VSS path or already a CAN name)."""
    return vss_to_can().get(live_name, live_name)


def _flag_says_invalid(value: float | int | str) -> bool:
    if isinstance(value, str):
        return value.upper() == "INVALID"
    return value == 0  # False over MQTT, 0 as a decoded enum


def extract_samples(
    batch: StreamBatchDto, wanted: frozenset[str], invalid: set[str] | None = None
) -> dict[str, float]:
    """The valid numeric samples of a batch, keyed by the rule signal names in `wanted`.

    `invalid` holds the rule signals whose companion last said "invalid"; it is updated in
    place, so the flag of an earlier batch still drops a value that arrives alone.
    """
    values: dict[str, float] = {}
    if invalid is None:
        invalid = set()
    for sig in batch.signals:
        name = can_name(sig.name)
        if name.endswith("_VALID"):
            flagged = f"did.{name[: -len('_VALID')]}"
            if flagged not in wanted:
                continue
            if _flag_says_invalid(sig.value):
                invalid.add(flagged)
            else:
                invalid.discard(flagged)
            continue
        key = f"did.{name}"
        if key not in wanted or not sig.is_valid:
            continue
        if isinstance(sig.value, bool) or not isinstance(sig.value, int | float):
            continue
        values[key] = float(sig.value)
    return {key: value for key, value in values.items() if key not in invalid}


def iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def body_template(
    event: AlertEvent, signal_label: str, sustain_s: float
) -> tuple[str, dict[str, Any]]:
    """Language-neutral template key and numeric parameters for an alert detail line."""
    if event.condition == "absent" or event.value is None:
        return "anomaly_absent", {"signal": signal_label, "sustain_s": sustain_s}
    return "anomaly_measured", {
        "value": event.value,
        "unit": event.unit,
        "threshold": event.threshold,
    }


def body_text(
    event: AlertEvent,
    signal_label: str,
    sustain_s: float,
    locale: i18n.Locale = i18n.DEFAULT_LOCALE,
) -> str:
    """Detail line with the value that fired the alert (numbers from the event only)."""
    key, params = body_template(event, signal_label, sustain_s)
    return notifications.render_alert_body(key, params, locale)


def event_payload(
    event: AlertEvent,
    device_id: str | None,
    alert_id: int | None,
    body: str,
    locale: i18n.Locale = i18n.DEFAULT_LOCALE,
) -> dict[str, Any]:
    """The JSON shape shared by `GET /alerts/stream` and the `/ws/live` `alert` message."""
    return {
        "event": event.kind,
        "id": alert_id,
        "rule_id": event.rule_id,
        "class": event.alert_class,
        "severity": event.severity,
        "text": notifications.render_alert_title(event.rule_id, event.text, locale),
        "detail": body,
        "value": None if event.value is None else round(event.value, 3),
        "unit": event.unit,
        "signal": event.signal or None,
        "device_id": device_id,
        "ts": iso_utc(event.ts),
        "speak": event.speak,
        "reason": event.reason,
    }


def notification_draft(
    event: AlertEvent,
    body: str,
    template_key: str | None = None,
    template_params: dict[str, Any] | None = None,
) -> notifications.Draft:
    return notifications.Draft(
        kind="anomaly",
        severity=event.severity,
        title=event.text,
        body=body,
        rule_id=event.rule_id,
        template_key=template_key,
        template_params=template_params,
    )
