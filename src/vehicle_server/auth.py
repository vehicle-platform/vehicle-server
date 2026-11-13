"""Token resolution shared by the HTTP API and the /ws/live hello (D-077 item 3).

Two kinds of token: the operator token (`VEHICLE_API_TOKEN`) and one token per device
(`VEHICLE_DEVICE_TOKENS_FILE`, lines of `device_id = token`). `resolve_token` maps a
presented token to `OPERATOR`, a device id, or None. Token values are never logged.
"""

from __future__ import annotations

import re
import secrets
from pathlib import Path

OPERATOR = "operator"
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class DeviceTokensError(ValueError):
    """The device tokens file is malformed (the message never contains a token)."""


def parse_device_tokens(
    text: str, source: str = "device tokens file"
) -> tuple[tuple[str, str], ...]:
    """Parses `device_id = token` lines; `#` comments and blank lines are ignored."""
    entries: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    seen_tokens: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        where = f"{source}:{lineno}"
        device_id, sep, token = (part.strip() for part in line.partition("="))
        if not sep or not device_id or not token:
            raise DeviceTokensError(f"{where}: expected 'device_id = token'")
        if not _DEVICE_ID_RE.match(device_id):
            raise DeviceTokensError(f"{where}: invalid device id (use letters, digits, . _ -)")
        if device_id == OPERATOR:
            raise DeviceTokensError(f"{where}: device id {OPERATOR!r} is reserved")
        if device_id in seen_ids:
            raise DeviceTokensError(f"{where}: duplicate device id {device_id!r}")
        if token in seen_tokens:
            raise DeviceTokensError(f"{where}: token is already used by another device")
        seen_ids.add(device_id)
        seen_tokens.add(token)
        entries.append((device_id, token))
    return tuple(entries)


def load_device_tokens(path: Path) -> tuple[tuple[str, str], ...]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DeviceTokensError(f"cannot read VEHICLE_DEVICE_TOKENS_FILE {path}: {exc}") from exc
    return parse_device_tokens(text, str(path))


def auth_configured(api_token: str | None, device_tokens: tuple[tuple[str, str], ...]) -> bool:
    return api_token is not None or bool(device_tokens)


def resolve_token(
    token: str | None,
    api_token: str | None,
    device_tokens: tuple[tuple[str, str], ...] = (),
) -> str | None:
    """Returns OPERATOR, the device id, or None for an unknown or missing token.

    Every candidate is compared in constant time and the loop never exits early, so
    timing does not reveal which (or whether a) token matched.
    """
    presented = (token or "").encode()
    found: str | None = None
    if api_token is not None and secrets.compare_digest(presented, api_token.encode()):
        found = OPERATOR
    for device_id, device_token in device_tokens:
        if secrets.compare_digest(presented, device_token.encode()) and found is None:
            found = device_id
    return found if token else None
