"""Runtime configuration, read from the environment (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from vehicle_server.auth import OPERATOR, load_device_entries


@dataclass(frozen=True)
class MqttEndpoint:
    host: str
    port: int
    tls: bool


def parse_mqtt_url(url: str) -> MqttEndpoint:
    """`mqtt://host[:1883]` (plain) or `mqtts://host[:8883]` (TLS)."""
    parts = urlsplit(url)
    if parts.scheme not in ("mqtt", "mqtts") or not parts.hostname:
        raise ValueError("VEHICLE_MQTT_URL must look like mqtt://host:1883 or mqtts://host:8883")
    tls = parts.scheme == "mqtts"
    return MqttEndpoint(parts.hostname, parts.port or (8883 if tls else 1883), tls)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    api_token: str | None
    max_upload_mb: int
    live_source: str = "none"
    cors_origins: tuple[str, ...] = ()
    # (device_id, token) pairs from VEHICLE_DEVICE_TOKENS_FILE, read once at startup (D-077).
    device_tokens: tuple[tuple[str, str], ...] = ()
    # Device ids with the `reader` role (read every device's data, never upload).
    reader_ids: frozenset[str] = frozenset()
    # D-109: live MQTT subscriber, off unless VEHICLE_MQTT_URL is set. The credential defaults
    # to the operator login (`operator` + VEHICLE_API_TOKEN) that mqtt-render puts in the ACL.
    mqtt_url: str | None = None
    mqtt_username: str | None = None
    mqtt_password: str | None = None

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def index_db_path(self) -> Path:
        return self.data_dir / "index.sqlite"


def load_settings() -> Settings:
    data_dir = Path(os.environ.get("VEHICLE_DATA_DIR", "./data")).resolve()
    api_token = os.environ.get("VEHICLE_API_TOKEN") or None
    max_upload_mb = int(os.environ.get("VEHICLE_MAX_UPLOAD_MB", "100"))
    live_source = os.environ.get("VEHICLE_LIVE_SOURCE", "none")
    cors_origins = tuple(
        o.strip() for o in os.environ.get("VEHICLE_CORS_ORIGINS", "").split(",") if o.strip()
    )
    tokens_file = os.environ.get("VEHICLE_DEVICE_TOKENS_FILE") or None
    device_tokens, reader_ids = (
        load_device_entries(Path(tokens_file)) if tokens_file else ((), frozenset())
    )
    mqtt_url = os.environ.get("VEHICLE_MQTT_URL") or None
    if mqtt_url is not None:
        parse_mqtt_url(mqtt_url)  # fail at startup on a malformed URL
    mqtt_username = os.environ.get("VEHICLE_MQTT_USERNAME") or (OPERATOR if mqtt_url else None)
    mqtt_password = os.environ.get("VEHICLE_MQTT_PASSWORD") or (api_token if mqtt_url else None)
    return Settings(
        data_dir=data_dir,
        api_token=api_token,
        max_upload_mb=max_upload_mb,
        live_source=live_source,
        cors_origins=cors_origins,
        device_tokens=device_tokens,
        reader_ids=reader_ids,
        mqtt_url=mqtt_url,
        mqtt_username=mqtt_username,
        mqtt_password=mqtt_password,
    )
