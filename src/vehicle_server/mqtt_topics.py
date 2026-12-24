"""Topic and payload contract of the live MQTT transport (D-109, pure functions).

Topics (one tree per device, `<device_id>` = the id in VEHICLE_DEVICE_TOKENS_FILE):

    vehicle/<device_id>/live/<signal>   QoS 1, not retained  {"ts": <unix ms>, "value": ...}
    vehicle/<device_id>/health          QoS 1, not retained  the D-079 window summary dict
    vehicle/<device_id>/state           QoS 1, RETAINED      {"<vss_path>": <value>, ...}

`<signal>` is a VSS path verbatim, dots included (e.g. `Vehicle.Speed`), and only a path
that vehicle-defs maps from CAN (a leaf with `dbc2vss` in `gen/vss/vss_dbc.json`) is
accepted, never a hand-typed name. The full contract is in docs/mqtt-live.md.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import cache
from typing import Any

TOPIC_ROOT = "vehicle"
KIND_LIVE = "live"
KIND_HEALTH = "health"
KIND_STATE = "state"

# What the server subscribes to (QoS 1). Wildcards never appear in a published topic.
SUBSCRIPTIONS = (
    f"{TOPIC_ROOT}/+/{KIND_LIVE}/+",
    f"{TOPIC_ROOT}/+/{KIND_HEALTH}",
    f"{TOPIC_ROOT}/+/{KIND_STATE}",
)

MAX_PAYLOAD_BYTES = 16 * 1024
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")  # same rule as auth.py
_SIGNAL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]{0,127}$")


class TopicError(ValueError):
    """The topic is not part of the contract."""


class PayloadError(ValueError):
    """The payload does not match the contract."""


@dataclass(frozen=True)
class ParsedTopic:
    device_id: str
    kind: str  # KIND_LIVE | KIND_HEALTH | KIND_STATE
    signal: str | None = None  # only for KIND_LIVE


def live_topic(device_id: str, signal: str) -> str:
    return f"{TOPIC_ROOT}/{device_id}/{KIND_LIVE}/{signal}"


def health_topic(device_id: str) -> str:
    return f"{TOPIC_ROOT}/{device_id}/{KIND_HEALTH}"


def state_topic(device_id: str) -> str:
    return f"{TOPIC_ROOT}/{device_id}/{KIND_STATE}"


def _mapped_leaves(node: dict[str, Any], path: str) -> dict[str, dict[str, Any]]:
    """`{VSS path: leaf}` of the leaves below `node` that are mapped from CAN."""
    if node.get("type") == "branch":
        out: dict[str, dict[str, Any]] = {}
        for name, child in node.get("children", {}).items():
            out |= _mapped_leaves(child, f"{path}.{name}")
        return out
    return {path: node} if "dbc2vss" in node else {}


@cache
def _leaves() -> dict[str, dict[str, Any]]:
    from vehicle_server.defs import DEFS_ROOT

    tree = json.loads((DEFS_ROOT / "gen" / "vss" / "vss_dbc.json").read_text(encoding="utf-8"))
    return _mapped_leaves(tree["Vehicle"], "Vehicle")


@cache
def _can_names() -> dict[str, str]:
    return {path: str(leaf["dbc2vss"].get("signal")) for path, leaf in _leaves().items()}


def unit(signal: str) -> str:
    """The VSS unit of a mapped signal; empty when it has none."""
    return str(_leaves().get(signal, {}).get("unit") or "")


@cache
def known_signals() -> frozenset[str]:
    """VSS paths the defs map from CAN (dbc2vss leaves of gen/vss/vss_dbc.json)."""
    return frozenset(_can_names())


@cache
def validity_companions() -> dict[str, str]:
    """`{VSS path of <NAME>: VSS path of <NAME>_VALID}` for the signals that have such a flag."""
    paths = {can: path for path, can in _can_names().items()}
    return {
        path: paths[f"{can}_VALID"] for path, can in _can_names().items() if f"{can}_VALID" in paths
    }


def parse_topic(topic: str, signals: frozenset[str] | None = None) -> ParsedTopic:
    """Parses a published topic; raises TopicError for anything outside the contract.

    The signal name is checked against the defs-generated set (`signals`, default
    `known_signals()`), so an unknown or hand-typed name is refused.
    """
    parts = topic.split("/")
    if len(parts) < 3 or parts[0] != TOPIC_ROOT:
        raise TopicError("not a vehicle/<device_id>/... topic")
    device_id, kind = parts[1], parts[2]
    if not _DEVICE_ID_RE.match(device_id):
        raise TopicError("invalid device id")
    if kind == KIND_LIVE and len(parts) == 4:
        signal = parts[3]
        if not _SIGNAL_RE.match(signal) or signal not in (signals or known_signals()):
            raise TopicError("signal is not defined by vehicle-defs")
        return ParsedTopic(device_id, KIND_LIVE, signal)
    if kind in (KIND_HEALTH, KIND_STATE) and len(parts) == 3:
        return ParsedTopic(device_id, kind)
    raise TopicError("unknown topic")


def _load_object(payload: bytes) -> dict[str, Any]:
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise PayloadError("payload too large")
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError) as exc:  # RecursionError: deeply nested input
        raise PayloadError("payload is not JSON") from exc
    if not isinstance(data, dict):
        raise PayloadError("payload must be a JSON object")
    return data


def _check_ts(ts: object) -> int:
    if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
        raise PayloadError("ts must be a non-negative integer (unix ms)")
    return ts


def _check_value(value: object) -> float | int | bool | str:
    if isinstance(value, bool | str):
        return value
    if isinstance(value, int | float) and math.isfinite(value):
        return value
    raise PayloadError("value must be a finite number, bool or string")


def parse_live_payload(payload: bytes) -> tuple[int, float | int | bool | str]:
    """`{"ts": <unix ms>, "value": <number|bool|string>}` -> (ts_ms, value)."""
    data = _load_object(payload)
    if "ts" not in data or "value" not in data:
        raise PayloadError("ts and value are required")
    return _check_ts(data["ts"]), _check_value(data["value"])


def parse_health_payload(payload: bytes) -> dict[str, Any]:
    """The D-079 window summary dict, passed through (any JSON object, size-capped)."""
    return _load_object(payload)


def parse_state_payload(
    payload: bytes, signals: frozenset[str] | None = None
) -> dict[str, float | int | bool | str]:
    """`{"<vss_path>": value, ...}`; paths outside the defs mapping are refused."""
    data = _load_object(payload)
    allowed = signals or known_signals()
    values: dict[str, float | int | bool | str] = {}
    for name, value in data.items():
        if name not in allowed:
            raise PayloadError("signal is not defined by vehicle-defs")
        values[name] = _check_value(value)
    return values
