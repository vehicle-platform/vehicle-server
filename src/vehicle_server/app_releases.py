"""Phone app release distribution from our own server (D-153, PROVISIONAL).

Metadata lives in `index.sqlite` (table `app_releases`, primary key `(platform, version_code)`),
the files in `<VEHICLE_DATA_DIR>/app_releases/<platform>/<version_code>.apk`. The HTTP routes
(`app_releases_api.py`) and the CLI (`vehicle-server app-release`) share the validation and the
storage below. Only Android exists today.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from vehicle_server import index

PLATFORM = "android"
ZIP_MAGIC = b"PK\x03\x04"
MAX_VERSION_CODE = 2_100_000_000  # Android's documented ceiling for versionCode
MAX_VERSION_NAME = 64
MAX_NOTES = 2000
_CODE_RE = re.compile(r"^[0-9]{1,10}$")
_lock = threading.Lock()


class ReleaseInputError(ValueError):
    """Invalid input (HTTP 422)."""


class ReleaseTooLargeError(ValueError):
    """The APK exceeds the size limit (HTTP 413)."""


class ReleaseConflictError(ValueError):
    """The version code exists with a different file (HTTP 409)."""


@dataclass(frozen=True)
class ReleaseMeta:
    version_code: int
    version_name: str
    notes: str | None


def parse_meta(version_code: object, version_name: object, notes: object = None) -> ReleaseMeta:
    code_text = str(version_code).strip() if version_code is not None else ""
    if not _CODE_RE.match(code_text) or not 0 < int(code_text) <= MAX_VERSION_CODE:
        raise ReleaseInputError(f"version_code must be an integer in 1..{MAX_VERSION_CODE}")
    if not isinstance(version_name, str) or not 1 <= len(version_name.strip()) <= MAX_VERSION_NAME:
        raise ReleaseInputError(f"version_name must be 1..{MAX_VERSION_NAME} characters")
    if notes is not None and not isinstance(notes, str):
        raise ReleaseInputError("notes must be text")
    if notes is not None and len(notes) > MAX_NOTES:
        raise ReleaseInputError(f"notes must be at most {MAX_NOTES} characters")
    return ReleaseMeta(int(code_text), version_name.strip(), notes or None)


def release_dir(releases_dir: Path) -> Path:
    return releases_dir / PLATFORM


def apk_path(releases_dir: Path, version_code: int) -> Path:
    return release_dir(releases_dir) / f"{version_code}.apk"


class ApkSink:
    """Streams an APK to a temp file next to the final path, hashing as it goes."""

    def __init__(self, releases_dir: Path, max_bytes: int) -> None:
        self._dir = release_dir(releases_dir)
        self._max = max_bytes
        self._sha = hashlib.sha256()
        self._head = b""
        self.size = 0
        self.path: Path | None = None
        self._fh: Any = None

    def __enter__(self) -> ApkSink:
        self._dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".upload-", suffix=".tmp", dir=self._dir)
        self.path = Path(name)
        self._fh = os.fdopen(fd, "wb")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._fh is not None:
            self._fh.close()
        if self.path is not None:
            self.path.unlink(missing_ok=True)  # a no-op once finalize() moved it

    def write(self, chunk: bytes) -> None:
        if len(self._head) < len(ZIP_MAGIC):
            self._head = (self._head + chunk)[: len(ZIP_MAGIC)]
        self.size += len(chunk)
        if self.size > self._max:
            raise ReleaseTooLargeError(f"APK exceeds VEHICLE_MAX_APK_MB={self._max // 2**20}")
        self._sha.update(chunk)
        self._fh.write(chunk)

    def finish(self) -> str:
        """Closes the file and returns the SHA-256; the file must start with the zip magic."""
        self._fh.close()
        if self.size == 0 or self._head != ZIP_MAGIC:
            raise ReleaseInputError("the file is not an APK (zip magic PK\\x03\\x04 missing)")
        return self._sha.hexdigest()


def _record(row: Any) -> dict[str, Any]:
    return {
        "platform": row["platform"],
        "version_code": row["version_code"],
        "version_name": row["version_name"],
        "sha256": row["sha256"],
        "size": row["size"],
        "notes": row["notes"],
        "uploaded_utc": row["uploaded_utc"],
        "download_path": f"/app-releases/{row['platform']}/{row['version_code']}.apk",
    }


def get_release(db_path: Path, version_code: int) -> dict[str, Any] | None:
    with index.connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM app_releases WHERE platform = ? AND version_code = ?",
            (PLATFORM, version_code),
        ).fetchone()
    return _record(row) if row else None


def latest_release(db_path: Path) -> dict[str, Any] | None:
    with index.connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM app_releases WHERE platform = ? ORDER BY version_code DESC LIMIT 1",
            (PLATFORM,),
        ).fetchone()
    return _record(row) if row else None


def list_releases(db_path: Path) -> Iterator[dict[str, Any]]:
    with index.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM app_releases WHERE platform = ? ORDER BY version_code DESC", (PLATFORM,)
        ).fetchall()
    return iter([_record(r) for r in rows])


def finalize(
    releases_dir: Path, db_path: Path, sink: ApkSink, sha256: str, meta: ReleaseMeta
) -> tuple[dict[str, Any], bool]:
    """Stores a finished upload; returns (record, created). Identical re-upload -> not created."""
    assert sink.path is not None
    with _lock:
        existing = get_release(db_path, meta.version_code)
        if existing is not None:
            if existing["sha256"] == sha256:
                return existing, False
            raise ReleaseConflictError(
                f"version_code {meta.version_code} already exists with different content"
            )
        os.replace(sink.path, apk_path(releases_dir, meta.version_code))
        uploaded = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with index.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO app_releases (platform, version_code, version_name, sha256, size,"
                " notes, uploaded_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    PLATFORM,
                    meta.version_code,
                    meta.version_name,
                    sha256,
                    sink.size,
                    meta.notes,
                    uploaded,
                ),
            )
    record = get_release(db_path, meta.version_code)
    assert record is not None
    return record, True


def add_release_file(
    releases_dir: Path, db_path: Path, max_bytes: int, source: Path, meta: ReleaseMeta
) -> tuple[dict[str, Any], bool]:
    """CLI path: same validation and storage as the upload, from a local file."""
    with ApkSink(releases_dir, max_bytes) as sink, source.open("rb") as src:
        while chunk := src.read(1024 * 1024):
            sink.write(chunk)
        sha = sink.finish()
        return finalize(releases_dir, db_path, sink, sha, meta)
