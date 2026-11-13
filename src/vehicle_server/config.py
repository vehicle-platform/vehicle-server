"""Runtime configuration, read from the environment (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from vehicle_server.auth import load_device_tokens


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    api_token: str | None
    max_upload_mb: int
    live_source: str = "none"
    cors_origins: tuple[str, ...] = ()
    # (device_id, token) pairs from VEHICLE_DEVICE_TOKENS_FILE, read once at startup (D-077).
    device_tokens: tuple[tuple[str, str], ...] = ()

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
    device_tokens = load_device_tokens(Path(tokens_file)) if tokens_file else ()
    return Settings(
        data_dir=data_dir,
        api_token=api_token,
        max_upload_mb=max_upload_mb,
        live_source=live_source,
        cors_origins=cors_origins,
        device_tokens=device_tokens,
    )
