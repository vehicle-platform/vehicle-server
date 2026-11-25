"""Token resolution shared by the HTTP API and the /ws/live hello (D-077 item 3).

Two kinds of token: the operator token (`VEHICLE_API_TOKEN`) and one token per device
(`VEHICLE_DEVICE_TOKENS_FILE`, lines of `device_id = token`). `resolve_token` maps a
presented token to `OPERATOR`, a device id, or None. Token values are never logged.

Scopes (least privilege): the operator reads everything and may upload; a device token may
upload and read only the sessions (and live batches) whose `device_id` is its own; a device
line ending in the word `reader` (`analyzer-host = <token> reader`) may read everything but
never upload. A user token (D-122, `accounts.py`) reads only the devices bound to its vehicles
and never uploads. `can_read_all` / `can_upload` are the one place these rules live.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Callable
from pathlib import Path

OPERATOR = "operator"
# A user principal (D-122) is `user:<username>`; no device id can contain ':' (see the regex).
USER_PREFIX = "user:"
UserResolver = Callable[[str], str | None]
MAX_TOKEN_CHARS = 256
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class DeviceTokensError(ValueError):
    """The device tokens file is malformed (the message never contains a token)."""


READER_ROLE = "reader"


def parse_device_tokens(
    text: str, source: str = "device tokens file"
) -> tuple[tuple[str, str], ...]:
    """Parses `device_id = token` lines; `#` comments and blank lines are ignored."""
    return parse_device_entries(text, source)[0]


def parse_device_entries(
    text: str, source: str = "device tokens file"
) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
    """Like `parse_device_tokens`, plus the ids that carry the optional `reader` role."""
    readers: set[str] = set()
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
            raise DeviceTokensError(
                f"{where}: expected 'device_id = token' (optionally followed by 'reader')"
            )
        words = token.split()
        if len(words) > 2 or (len(words) == 2 and words[1] != READER_ROLE):
            raise DeviceTokensError(
                f"{where}: expected 'device_id = token' (optionally followed by 'reader')"
            )
        token = words[0]
        if len(words) == 2:
            readers.add(device_id)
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
    return tuple(entries), frozenset(readers)


def load_device_entries(
    path: Path,
) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DeviceTokensError(f"cannot read VEHICLE_DEVICE_TOKENS_FILE {path}: {exc}") from exc
    return parse_device_entries(text, str(path))


def load_device_tokens(path: Path) -> tuple[tuple[str, str], ...]:
    return load_device_entries(path)[0]


def is_user(caller: str | None) -> bool:
    return caller is not None and caller.startswith(USER_PREFIX)


def username_of(caller: str) -> str:
    return caller[len(USER_PREFIX) :]


def auth_configured(
    api_token: str | None,
    device_tokens: tuple[tuple[str, str], ...],
    accounts_active: bool = False,
) -> bool:
    return api_token is not None or bool(device_tokens) or accounts_active


def resolve_token(
    token: str | None,
    api_token: str | None,
    device_tokens: tuple[tuple[str, str], ...] = (),
    user_resolver: UserResolver | None = None,
) -> str | None:
    """Returns OPERATOR, the device id, `user:<name>` or None for an unknown or missing token.

    Static tokens are tried first; only an unmatched token is looked up (by its SHA-256) among
    the user session tokens of D-122.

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
    if found is None and token and len(token) <= MAX_TOKEN_CHARS and user_resolver is not None:
        username = user_resolver(token)
        if username is not None:
            found = USER_PREFIX + username
    return found if token else None


def can_read_all(caller: str | None, reader_ids: frozenset[str] = frozenset()) -> bool:
    """Operator and `reader` devices see every device's data; other devices only their own."""
    return caller == OPERATOR or (caller is not None and caller in reader_ids)


def can_upload(caller: str | None, reader_ids: frozenset[str] = frozenset()) -> bool:
    """Everyone but a `reader` device may upload (the device id is recorded with it)."""
    return caller is not None and caller not in reader_ids and not is_user(caller)


def may_access(
    caller: str | None,
    owner_device_id: str | None,
    reader_ids: frozenset[str] = frozenset(),
    user_devices: frozenset[str] = frozenset(),
) -> bool:
    """Whether `caller` may read a session uploaded by `owner_device_id` (None = CLI import).

    A user reads only sessions of the devices bound to the vehicles it owns (D-122).
    """
    if can_read_all(caller, reader_ids):
        return True
    if is_user(caller):
        return owner_device_id is not None and owner_device_id in user_devices
    return caller is not None and caller == owner_device_id
