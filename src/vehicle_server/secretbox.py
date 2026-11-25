"""At-rest encryption of the users' provider API keys (D-124 item 4).

Fernet (`cryptography`, authenticated AES-128-CBC + HMAC-SHA256) with one master key kept in a
0600 file named by `VEHICLE_SECRET_KEY_FILE`, outside the data dir (so a copy of `auth.sqlite`
alone reveals nothing). Without a readable valid key file cloud providers are disabled. The
`cryptography` import is lazy: it belongs to the optional `chat` extra.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class SecretKeyError(Exception):
    """The key file is missing, unreadable or malformed (the message never holds key bytes)."""


class SecretBox:
    def __init__(self, fernet: Any) -> None:
        self._fernet = fernet

    def encrypt(self, plaintext: str) -> str:
        return str(self._fernet.encrypt(plaintext.encode()).decode())

    def decrypt(self, token: str) -> str | None:
        """The plaintext, or None when the token was made with another key or is damaged."""
        from cryptography.fernet import InvalidToken

        try:
            return str(self._fernet.decrypt(token.encode()).decode())
        except (InvalidToken, ValueError):
            return None


def _fernet_module() -> Any:
    try:
        from cryptography import fernet
    except ImportError as exc:
        raise SecretKeyError("the `cryptography` package is not installed (chat extra)") from exc
    return fernet


def load_secretbox(path: Path | None) -> SecretBox:
    """Reads the master key file; raises SecretKeyError when cloud keys cannot be protected."""
    if path is None:
        raise SecretKeyError("VEHICLE_SECRET_KEY_FILE is not set")
    fernet = _fernet_module()
    try:
        raw = path.read_bytes().strip()
    except OSError as exc:
        raise SecretKeyError(f"cannot read the secret key file: {type(exc).__name__}") from None
    try:
        return SecretBox(fernet.Fernet(raw))
    except (ValueError, TypeError):
        raise SecretKeyError("the secret key file does not hold a valid Fernet key") from None


def init_key_file(path: Path) -> None:
    """Creates a new random master key at `path` with mode 0600; never overwrites a file."""
    fernet = _fernet_module()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SecretKeyError(f"{path} already exists; refusing to overwrite a master key") from None
    with os.fdopen(fd, "wb") as handle:
        handle.write(fernet.Fernet.generate_key() + b"\n")
    os.chmod(path, 0o600)
