"""User accounts, vehicles and claim codes (D-122), stored in `auth.sqlite` (mode 0600).

A rider registers with a username, a password and a (vehicle id, claim code) pair that the
operator printed with `vehicle-server vehicle add`. The account then owns that vehicle; the
vehicle's bound device ids (the D-077 device tokens of its ESP32 / Raspi uploader) define which
sessions the account may read. Passwords are hashed with stdlib scrypt (per-user random salt);
session tokens are 32 random bytes shown once and stored only as SHA-256; claim codes are
stored only as a salted SHA-256. Nothing here logs a token, password or code.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,32}$")
DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

TOKEN_TTL = timedelta(days=30)
TOKEN_REFRESH_AFTER = timedelta(hours=1)
CLAIM_CODE_TTL = timedelta(hours=24)
MAX_ACTIVE_TOKENS = 20  # per user; the oldest are dropped on a new login

# Unambiguous alphabet (no I, L, O, 0, 1): 31 symbols x 16 = ~79 bits, typed as 4 groups of 4.
CLAIM_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CLAIM_GROUPS = 4
CLAIM_GROUP_LEN = 4

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1
_SCRYPT_MAXMEM = 64 * 1024 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    disabled INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_tokens (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_utc TEXT NOT NULL,
    expires_utc TEXT NOT NULL,
    refreshed_utc TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS user_tokens_user ON user_tokens(user_id);
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vehicle_devices (
    vehicle_id TEXT NOT NULL REFERENCES vehicles(vehicle_id) ON DELETE CASCADE,
    device_id TEXT NOT NULL UNIQUE,
    PRIMARY KEY (vehicle_id, device_id)
);
CREATE TABLE IF NOT EXISTS vehicle_owners (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    vehicle_id TEXT NOT NULL REFERENCES vehicles(vehicle_id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, vehicle_id)
);
CREATE TABLE IF NOT EXISTS claim_codes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vehicle_id TEXT NOT NULL REFERENCES vehicles(vehicle_id) ON DELETE CASCADE,
    code_hash TEXT NOT NULL,
    expires_utc TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS user_llm_settings (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    model TEXT,
    base_url TEXT,
    api_key_enc TEXT,
    key_hint TEXT,
    consent_cloud INTEGER NOT NULL DEFAULT 0,
    allow_position INTEGER NOT NULL DEFAULT 0,
    updated_utc TEXT NOT NULL,
    consent_web_research INTEGER NOT NULL DEFAULT 0,
    cloud_general INTEGER NOT NULL DEFAULT 0,
    full_numbers INTEGER NOT NULL DEFAULT 0
);
"""

# Columns added after a table first shipped: (table, column, declaration). Applied inside the
# write transaction, so concurrent writers never add a column twice; existing rows take the
# declared default (D-131 item 4: web research is off for every existing user).
_ADDED_COLUMNS = (
    ("user_llm_settings", "consent_web_research", "INTEGER NOT NULL DEFAULT 0"),
    ("user_llm_settings", "cloud_general", "INTEGER NOT NULL DEFAULT 0"),
    ("user_llm_settings", "full_numbers", "INTEGER NOT NULL DEFAULT 0"),
)


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, column, declaration in _ADDED_COLUMNS:
        present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in present:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")


class AccountError(Exception):
    """Base class; messages are safe to show to the operator (never a secret)."""


class UsernameTakenError(AccountError):
    pass


class InvalidClaimError(AccountError):
    """Unknown vehicle, or a wrong, expired or already used claim code (one generic error)."""


class UnknownVehicleError(AccountError):
    pass


class UnknownUserError(AccountError):
    pass


class DeviceBoundError(AccountError):
    pass


@dataclass(frozen=True)
class Vehicle:
    vehicle_id: str
    name: str


@dataclass(frozen=True)
class VehicleInfo:
    vehicle_id: str
    name: str
    created_utc: str
    devices: tuple[str, ...]
    owners: int


@dataclass(frozen=True)
class UserInfo:
    username: str
    disabled: bool
    created_utc: str
    vehicles: int


@dataclass(frozen=True)
class Session:
    """What register / login return: the token is shown once, never stored in clear."""

    token: str
    expires_utc: str
    username: str
    vehicles: tuple[Vehicle, ...]


# ---------------------------------------------------------------- hashing helpers


def hash_password(password: str) -> str:
    """`scrypt$n$r$p$salt_hex$hash_hex` with a fresh random salt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=32,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check against a `hash_password` string (False for a malformed one)."""
    try:
        scheme, n, r, p, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = bytes.fromhex(hash_hex)
        digest = hashlib.scrypt(
            password.encode(),
            salt=bytes.fromhex(salt_hex),
            n=int(n),
            r=int(r),
            p=int(p),
            maxmem=_SCRYPT_MAXMEM,
            dklen=len(expected),
        )
    except ValueError:
        return False
    return hmac.compare_digest(digest, expected)


_dummy_hash: str | None = None


def _dummy_password_hash() -> str:
    """A valid hash nobody knows: unknown users cost the same scrypt as known ones."""
    global _dummy_hash  # noqa: PLW0603 - lazily computed constant
    if _dummy_hash is None:
        _dummy_hash = hash_password(secrets.token_urlsafe(16))
    return _dummy_hash


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def normalize_claim_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def _code_hash(vehicle_id: str, code: str) -> str:
    return hashlib.sha256(f"{vehicle_id}\0{normalize_claim_code(code)}".encode()).hexdigest()


def generate_claim_code() -> str:
    groups = [
        "".join(secrets.choice(CLAIM_ALPHABET) for _ in range(CLAIM_GROUP_LEN))
        for _ in range(CLAIM_GROUPS)
    ]
    return "-".join(groups)


def new_vehicle_id() -> str:
    return "veh-" + secrets.token_hex(6)


# ---------------------------------------------------------------- store


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utcnow() -> datetime:
    return datetime.now(UTC)


class AccountStore:
    """SQLite-backed accounts. One short-lived connection per call (like `index.py`).

    Read paths never create the file, so a server without accounts stays without `auth.sqlite`;
    write paths create it with mode 0600.
    """

    def __init__(self, path: Path, clock: Callable[[], datetime] = _utcnow) -> None:
        self.path = path
        self._clock = clock

    # -- connections

    def exists(self) -> bool:
        return self.path.is_file()

    def _create_file(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.path, 0o600)

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection | None]:
        if not self.exists():
            yield None
            return
        conn = self._open()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One IMMEDIATE transaction: commit on success, roll back on any exception."""
        self._create_file()
        conn = self._open()
        try:
            conn.executescript(_SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            try:
                _add_missing_columns(conn)
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def reader(self) -> AbstractContextManager[sqlite3.Connection | None]:
        """A read connection (None when no database exists yet) for sibling modules (D-124)."""
        return self._read()

    def transaction(self) -> AbstractContextManager[sqlite3.Connection]:
        """One IMMEDIATE write transaction on the full schema, for sibling modules (D-124)."""
        return self._write()

    def now_iso(self) -> str:
        return _iso(self._clock())

    # -- queries

    def has_users(self) -> bool:
        with self._read() as conn:
            if conn is None:
                return False
            try:
                return conn.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None
            except sqlite3.OperationalError:
                return False

    @staticmethod
    def _vehicles_of(conn: sqlite3.Connection, user_id: int) -> tuple[Vehicle, ...]:
        rows = conn.execute(
            "SELECT v.vehicle_id, v.name FROM vehicles v "
            "JOIN vehicle_owners o ON o.vehicle_id = v.vehicle_id "
            "WHERE o.user_id = ? ORDER BY o.rowid",
            (user_id,),
        ).fetchall()
        return tuple(Vehicle(r["vehicle_id"], r["name"]) for r in rows)

    def vehicles_of(self, username: str) -> tuple[Vehicle, ...]:
        with self._read() as conn:
            if conn is None:
                return ()
            row = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
            return self._vehicles_of(conn, row["id"]) if row else ()

    def devices_of(self, username: str) -> frozenset[str]:
        """Device ids bound to any vehicle the user owns: the read scope of the account."""
        with self._read() as conn:
            if conn is None:
                return frozenset()
            rows = conn.execute(
                "SELECT d.device_id FROM vehicle_devices d "
                "JOIN vehicle_owners o ON o.vehicle_id = d.vehicle_id "
                "JOIN users u ON u.id = o.user_id WHERE u.username = ?",
                (username,),
            ).fetchall()
            return frozenset(r["device_id"] for r in rows)

    def vehicle_ids_of(self, username: str) -> frozenset[str]:
        return frozenset(v.vehicle_id for v in self.vehicles_of(username))

    def vehicle_of_device(self, device_id: str) -> str | None:
        with self._read() as conn:
            if conn is None:
                return None
            row = conn.execute(
                "SELECT vehicle_id FROM vehicle_devices WHERE device_id = ?", (device_id,)
            ).fetchone()
            return str(row["vehicle_id"]) if row else None

    def device_vehicle_map(self) -> dict[str, str]:
        """device_id -> vehicle_id for every bound device."""
        with self._read() as conn:
            if conn is None:
                return {}
            rows = conn.execute("SELECT device_id, vehicle_id FROM vehicle_devices").fetchall()
            return {r["device_id"]: r["vehicle_id"] for r in rows}

    def devices_of_vehicle(self, vehicle_id: str) -> frozenset[str]:
        with self._read() as conn:
            if conn is None:
                return frozenset()
            rows = conn.execute(
                "SELECT device_id FROM vehicle_devices WHERE vehicle_id = ?", (vehicle_id,)
            ).fetchall()
            return frozenset(r["device_id"] for r in rows)

    def list_vehicles(self) -> list[VehicleInfo]:
        with self._read() as conn:
            if conn is None:
                return []
            out: list[VehicleInfo] = []
            for row in conn.execute("SELECT * FROM vehicles ORDER BY created_utc, vehicle_id"):
                devices = conn.execute(
                    "SELECT device_id FROM vehicle_devices WHERE vehicle_id = ? ORDER BY 1",
                    (row["vehicle_id"],),
                ).fetchall()
                owners = conn.execute(
                    "SELECT COUNT(*) FROM vehicle_owners WHERE vehicle_id = ?",
                    (row["vehicle_id"],),
                ).fetchone()[0]
                out.append(
                    VehicleInfo(
                        row["vehicle_id"],
                        row["name"],
                        row["created_utc"],
                        tuple(d["device_id"] for d in devices),
                        int(owners),
                    )
                )
            return out

    def list_users(self) -> list[UserInfo]:
        with self._read() as conn:
            if conn is None:
                return []
            rows = conn.execute(
                "SELECT u.username, u.disabled, u.created_utc, "
                "(SELECT COUNT(*) FROM vehicle_owners o WHERE o.user_id = u.id) AS n "
                "FROM users u ORDER BY u.username"
            ).fetchall()
            return [
                UserInfo(r["username"], bool(r["disabled"]), r["created_utc"], int(r["n"]))
                for r in rows
            ]

    # -- operator actions (CLI)

    def create_vehicle(self, name: str, device_ids: tuple[str, ...] = ()) -> tuple[str, str]:
        """Creates a vehicle with its devices; returns (vehicle_id, claim code shown once)."""
        name = name.strip()
        if not name or len(name) > 64:
            raise AccountError("vehicle name must be 1..64 characters")
        for device_id in device_ids:
            if not DEVICE_ID_RE.match(device_id):
                raise AccountError("invalid device id (use letters, digits, . _ -)")
        now = self._clock()
        vehicle_id = new_vehicle_id()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO vehicles (vehicle_id, name, created_utc) VALUES (?, ?, ?)",
                (vehicle_id, name, _iso(now)),
            )
            for device_id in dict.fromkeys(device_ids):
                self._bind(conn, vehicle_id, device_id)
            code = self._issue_code(conn, vehicle_id, now)
        return vehicle_id, code

    @staticmethod
    def _bind(conn: sqlite3.Connection, vehicle_id: str, device_id: str) -> None:
        row = conn.execute(
            "SELECT vehicle_id FROM vehicle_devices WHERE device_id = ?", (device_id,)
        ).fetchone()
        if row is not None:
            if row["vehicle_id"] == vehicle_id:
                return
            raise DeviceBoundError(f"device {device_id} is already bound to {row['vehicle_id']}")
        conn.execute(
            "INSERT INTO vehicle_devices (vehicle_id, device_id) VALUES (?, ?)",
            (vehicle_id, device_id),
        )

    def bind_device(self, vehicle_id: str, device_id: str) -> None:
        if not DEVICE_ID_RE.match(device_id):
            raise AccountError("invalid device id (use letters, digits, . _ -)")
        with self._write() as conn:
            self._require_vehicle(conn, vehicle_id)
            self._bind(conn, vehicle_id, device_id)

    @staticmethod
    def _require_vehicle(conn: sqlite3.Connection, vehicle_id: str) -> None:
        row = conn.execute("SELECT 1 FROM vehicles WHERE vehicle_id = ?", (vehicle_id,)).fetchone()
        if row is None:
            raise UnknownVehicleError(f"unknown vehicle: {vehicle_id}")

    @staticmethod
    def _issue_code(conn: sqlite3.Connection, vehicle_id: str, now: datetime) -> str:
        """A fresh single-use code; earlier unused codes of the vehicle stop working."""
        conn.execute("DELETE FROM claim_codes WHERE vehicle_id = ?", (vehicle_id,))
        code = generate_claim_code()
        conn.execute(
            "INSERT INTO claim_codes (vehicle_id, code_hash, expires_utc) VALUES (?, ?, ?)",
            (vehicle_id, _code_hash(vehicle_id, code), _iso(now + CLAIM_CODE_TTL)),
        )
        return code

    def new_claim_code(self, vehicle_id: str) -> str:
        with self._write() as conn:
            self._require_vehicle(conn, vehicle_id)
            return self._issue_code(conn, vehicle_id, self._clock())

    def set_disabled(self, username: str, disabled: bool) -> None:
        with self._write() as conn:
            user_id = self._user_id(conn, username)
            conn.execute("UPDATE users SET disabled = ? WHERE id = ?", (int(disabled), user_id))
            if disabled:
                conn.execute("UPDATE user_tokens SET revoked = 1 WHERE user_id = ?", (user_id,))

    def set_password(self, username: str, password: str) -> None:
        """Replaces the password and revokes every session token of the user."""
        new_hash = hash_password(password)
        with self._write() as conn:
            user_id = self._user_id(conn, username)
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user_id))
            conn.execute("UPDATE user_tokens SET revoked = 1 WHERE user_id = ?", (user_id,))

    @staticmethod
    def _user_id(conn: sqlite3.Connection, username: str) -> int:
        row = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if row is None:
            raise UnknownUserError(f"unknown user: {username}")
        return int(row["id"])

    # -- claim codes

    def _consume_code(
        self, conn: sqlite3.Connection, vehicle_id: str, code: str, now: datetime
    ) -> bool:
        """Marks a matching, unexpired, unused code as used. Compares every candidate."""
        given = _code_hash(vehicle_id, code)
        rows = conn.execute(
            "SELECT id, code_hash FROM claim_codes "
            "WHERE vehicle_id = ? AND used = 0 AND expires_utc > ?",
            (vehicle_id, _iso(now)),
        ).fetchall()
        matched: int | None = None
        for row in rows:
            if hmac.compare_digest(row["code_hash"], given) and matched is None:
                matched = int(row["id"])
        if matched is None:
            return False
        cur = conn.execute("UPDATE claim_codes SET used = 1 WHERE id = ? AND used = 0", (matched,))
        return cur.rowcount == 1

    # -- tokens

    def _issue_token(
        self, conn: sqlite3.Connection, user_id: int, now: datetime
    ) -> tuple[str, str]:
        token = secrets.token_urlsafe(32)
        expires = _iso(now + TOKEN_TTL)
        conn.execute(
            "DELETE FROM user_tokens WHERE user_id = ? AND (revoked = 1 OR expires_utc <= ?)",
            (user_id, _iso(now)),
        )
        conn.execute(
            "DELETE FROM user_tokens WHERE user_id = ? AND token_hash NOT IN ("
            "SELECT token_hash FROM user_tokens WHERE user_id = ? "
            "ORDER BY created_utc DESC, rowid DESC LIMIT ?)",
            (user_id, user_id, MAX_ACTIVE_TOKENS - 1),
        )
        conn.execute(
            "INSERT INTO user_tokens (token_hash, user_id, created_utc, expires_utc, "
            "refreshed_utc) VALUES (?, ?, ?, ?, ?)",
            (hash_token(token), user_id, _iso(now), expires, _iso(now)),
        )
        return token, expires

    def user_from_token(self, token: str) -> str | None:
        """Username of a live session token (sliding expiry refreshed at most hourly)."""
        if not token or len(token) > 256:
            return None
        now = self._clock()
        with self._read() as conn:
            if conn is None:
                return None
            row = conn.execute(
                "SELECT u.username, t.refreshed_utc FROM user_tokens t "
                "JOIN users u ON u.id = t.user_id "
                "WHERE t.token_hash = ? AND t.revoked = 0 AND t.expires_utc > ? "
                "AND u.disabled = 0",
                (hash_token(token), _iso(now)),
            ).fetchone()
            if row is None:
                return None
            if row["refreshed_utc"] <= _iso(now - TOKEN_REFRESH_AFTER):
                conn.execute(
                    "UPDATE user_tokens SET expires_utc = ?, refreshed_utc = ? "
                    "WHERE token_hash = ?",
                    (_iso(now + TOKEN_TTL), _iso(now), hash_token(token)),
                )
            return str(row["username"])

    def revoke_token(self, token: str) -> bool:
        if not self.exists():
            return False
        with self._write() as conn:
            cur = conn.execute(
                "UPDATE user_tokens SET revoked = 1 WHERE token_hash = ? AND revoked = 0",
                (hash_token(token),),
            )
            return cur.rowcount == 1

    # -- register / login / claim

    def register(self, username: str, password: str, vehicle_id: str, claim_code: str) -> Session:
        """Creates the account and its first vehicle in one transaction.

        The claim code is checked before the username so an anonymous caller cannot probe which
        usernames exist; a taken username rolls the code back (it stays usable).
        """
        password_hash = hash_password(password)  # always paid, whatever the outcome
        now = self._clock()
        with self._write() as conn:
            if not self._consume_code(conn, vehicle_id, claim_code, now):
                raise InvalidClaimError("invalid vehicle or code")
            try:
                cur = conn.execute(
                    "INSERT INTO users (username, password_hash, created_utc) VALUES (?, ?, ?)",
                    (username, password_hash, _iso(now)),
                )
            except sqlite3.IntegrityError as exc:
                raise UsernameTakenError("username taken") from exc
            user_id = int(cur.lastrowid or 0)
            conn.execute(
                "INSERT INTO vehicle_owners (user_id, vehicle_id) VALUES (?, ?)",
                (user_id, vehicle_id),
            )
            token, expires = self._issue_token(conn, user_id, now)
            vehicles = self._vehicles_of(conn, user_id)
        return Session(token, expires, username, vehicles)

    def login(self, username: str, password: str) -> Session | None:
        """None for an unknown, disabled or wrong-password user; scrypt always runs."""
        with self._read() as conn:
            row = (
                conn.execute(
                    "SELECT id, password_hash, disabled FROM users WHERE username = ?",
                    (username,),
                ).fetchone()
                if conn is not None
                else None
            )
        stored = str(row["password_hash"]) if row is not None else _dummy_password_hash()
        password_ok = verify_password(password, stored)
        if row is None or not password_ok or row["disabled"]:
            return None
        now = self._clock()
        with self._write() as conn:
            token, expires = self._issue_token(conn, int(row["id"]), now)
            vehicles = self._vehicles_of(conn, int(row["id"]))
        return Session(token, expires, username, vehicles)

    def claim(self, username: str, vehicle_id: str, claim_code: str) -> tuple[Vehicle, ...]:
        """Adds a vehicle to an existing account (the code is consumed either way)."""
        now = self._clock()
        with self._write() as conn:
            row = conn.execute(
                "SELECT id FROM users WHERE username = ? AND disabled = 0", (username,)
            ).fetchone()
            if row is None or not self._consume_code(conn, vehicle_id, claim_code, now):
                raise InvalidClaimError("invalid vehicle or code")
            conn.execute(
                "INSERT OR IGNORE INTO vehicle_owners (user_id, vehicle_id) VALUES (?, ?)",
                (row["id"], vehicle_id),
            )
            return self._vehicles_of(conn, int(row["id"]))
