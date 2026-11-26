"""Accepts a session upload (folder or zip), validates it against the session
contract, stores it, and produces report.json + parquet.

Storage layout under $VEHICLE_DATA_DIR/sessions/<session_id>/:
    raw/       the four contract files, copied verbatim (plus imu.csv / gps.csv / signals.csv
               if present)
    parquet/   telemetry.parquet (and imu.parquet / gps.parquet / signals.parquet)
    derived.parquet   derived signals (D-070 item 2), when at least one could be computed
    derived_summary.parquet   class-B per-ride summaries (one session = one ride), if any
    report.json       (with a `derived` block: per-signal status, row/valid counts, and a
                      `derived_summary` block: per-record summary entries)
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import re
import shutil
import stat
import tempfile
import threading
import uuid
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vehicle_server import ble_schema, derived, index, notifications, parquet, report
from vehicle_server.alerts import replay as alert_replay
from vehicle_server.config import Settings
from vehicle_server.decode import ContractError

# ASCII digits only and \Z (not $): `$` would accept a trailing newline and `\d` Unicode digits.
SESSION_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}\Z")
REQUIRED_FILES = {"meta.json", "telemetry.csv", "events.csv", "summary.json"}
OPTIONAL_FILES = {"imu.csv", "gps.csv", "signals.csv"}
ALLOWED_FILES = REQUIRED_FILES | OPTIONAL_FILES

# Zip-bomb limits (audit A-1). The total unpacked size is a multiple of VEHICLE_MAX_UPLOAD_MB;
# a member or an archive that claims more, or that actually inflates past the cap while
# streaming (the zip header can lie), is refused and the partial extraction is deleted.
UNPACK_FACTOR = 8  # total unpacked bytes <= UNPACK_FACTOR * max_upload_bytes
MAX_MEMBERS = 32  # the contract has at most 7 files (plus one top-level folder entry)
MAX_RATIO = 100  # uncompressed / compressed, checked for members above RATIO_MIN_BYTES
RATIO_MIN_BYTES = 1024 * 1024
_COPY_CHUNK = 1024 * 1024

# Free-text meta fields that reach the index, GET /sessions and the LLM through vehicle-mcp
# (audit A-16) are restricted to a short, plain charset so they cannot carry instructions.
_VERSION_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}\Z")
_TIMESTAMP_RE = re.compile(r"^[0-9T:.+Z -]{1,40}\Z")

_session_locks: dict[str, threading.Lock] = {}
_session_locks_guard = threading.Lock()


def _lock_for(session_id: str) -> threading.Lock:
    """One in-process lock per session id (the server runs as one process)."""
    with _session_locks_guard:
        return _session_locks.setdefault(session_id, threading.Lock())


class InvalidSessionError(ValueError):
    """The uploaded session does not satisfy the session contract."""


class SessionConflictError(ValueError):
    """A session with this id already exists with different content."""

    def __init__(self, session_id: str):
        super().__init__(f"session {session_id} already exists with different content")
        self.session_id = session_id


@dataclass
class IngestResult:
    session_id: str
    created: bool  # False when an identical session already existed (idempotent replay)
    report: dict[str, Any]
    content_hash: str


def _reject_traversal(name: str) -> None:
    parts = Path(name).parts
    if Path(name).is_absolute() or ".." in parts:
        raise InvalidSessionError(f"unsafe path in archive: {name!r}")


def _extract_zip_safely(zip_path: Path, dest: Path, max_unpacked_bytes: int) -> None:
    """Extracts into `dest`; on any refusal the partial extraction is deleted."""
    try:
        _extract_members(zip_path, dest, max_unpacked_bytes)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True, exist_ok=True)
        raise


def _extract_members(zip_path: Path, dest: Path, max_unpacked_bytes: int) -> None:
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError, NotImplementedError, EOFError, ValueError) as exc:
        # NotImplementedError: a central-directory entry claims an unsupported zip version.
        raise InvalidSessionError(f"not a valid zip archive: {exc}") from exc
    try:
        with zf:
            infos = zf.infolist()
            if len(infos) > MAX_MEMBERS:
                raise InvalidSessionError(f"archive has more than {MAX_MEMBERS} entries")
            if sum(i.file_size for i in infos) > max_unpacked_bytes:
                raise InvalidSessionError("archive unpacks to more than the allowed size")
            written = 0
            for info in infos:
                if info.is_dir():
                    continue
                _reject_traversal(info.filename)
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise InvalidSessionError(
                        f"symlink in archive is not allowed: {info.filename!r}"
                    )
                if info.file_size > RATIO_MIN_BYTES and info.file_size > MAX_RATIO * max(
                    info.compress_size, 1
                ):
                    raise InvalidSessionError(
                        f"compression ratio of {info.filename!r} is implausibly high"
                    )
                target = dest / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as out:
                    while chunk := src.read(_COPY_CHUNK):
                        written += len(chunk)
                        if written > max_unpacked_bytes:
                            raise InvalidSessionError(
                                "archive unpacks to more than the allowed size"
                            )
                        out.write(chunk)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        raise InvalidSessionError(f"corrupt zip archive: {exc}") from exc


def _find_session_base(root: Path) -> Path:
    """Returns the directory that directly holds meta.json: `root` itself, or
    root's single subdirectory (the zip-with-top-folder / <session_id>/ case)."""
    if (root / "meta.json").is_file():
        return root
    entries = [p for p in root.iterdir() if not p.name.startswith(".")]
    subdirs = [p for p in entries if p.is_dir()]
    if len(entries) == 1 and len(subdirs) == 1 and (subdirs[0] / "meta.json").is_file():
        return subdirs[0]
    raise InvalidSessionError(
        "meta.json not found at the archive root or inside a single top-level folder"
    )


def _validate_files(base: Path) -> None:
    entries = [p for p in base.iterdir() if not p.name.startswith(".")]
    subdirs = [p.name for p in entries if p.is_dir()]
    if subdirs:
        raise InvalidSessionError(f"unexpected subdirectory(ies) in session: {sorted(subdirs)}")

    present = {p.name for p in entries if p.is_file()}
    missing = REQUIRED_FILES - present
    if missing:
        raise InvalidSessionError(f"missing required file(s): {sorted(missing)}")
    unexpected = present - ALLOWED_FILES
    if unexpected:
        raise InvalidSessionError(f"unexpected file(s) in session: {sorted(unexpected)}")
    for name in present:
        if (base / name).is_symlink():
            raise InvalidSessionError(f"symlink is not allowed: {name!r}")


def _content_hash(base: Path) -> str:
    """sha256 over (filename, content) pairs, sorted by filename -- order-independent."""
    digest = hashlib.sha256()
    for name in sorted(ALLOWED_FILES):
        path = base / name
        if not path.is_file():
            continue
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _read_json_object(path: Path, name: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError, OSError) as exc:
        # JSONDecodeError and UnicodeDecodeError are ValueErrors; deeply nested input
        # raises RecursionError.
        raise InvalidSessionError(f"{name} is not valid UTF-8 JSON") from exc
    if not isinstance(data, dict):
        raise InvalidSessionError(f"{name} must be a JSON object")
    return data


def _load_meta(base: Path) -> dict[str, Any]:
    meta = _read_json_object(base / "meta.json", "meta.json")
    session_id = meta.get("session_id")
    if not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id):
        raise InvalidSessionError(
            f"meta.json session_id {session_id!r} does not match ^\\d{{8}}-\\d{{6}}-[0-9a-f]{{4}}$"
        )
    app_version = meta.get("app_version")
    if app_version is not None and not (
        isinstance(app_version, str) and _VERSION_RE.match(app_version)
    ):
        raise InvalidSessionError("meta.json app_version must match ^[A-Za-z0-9._+-]{1,64}$")
    created = meta.get("created_utc")
    if created is not None and not (isinstance(created, str) and _TIMESTAMP_RE.match(created)):
        raise InvalidSessionError("meta.json created_utc is not a plain ISO 8601 timestamp")
    schema_version = meta.get("ble_schema_version")
    if schema_version is not None and (
        isinstance(schema_version, bool) or not isinstance(schema_version, int)
    ):
        raise InvalidSessionError("meta.json ble_schema_version must be an integer")
    return meta


def ingest_path(
    source: Path,
    settings: Settings,
    schema: dict[str, Any] | None = None,
    device_id: str | None = None,
) -> IngestResult:
    """Ingests a session from a folder or a .zip file (files at the root or
    inside one top-level folder, per the session contract).

    The session is built in a private staging directory next to its final place and moved
    in with one atomic rename, under a per-session-id lock (audit A-6): a failure leaves
    nothing behind and two concurrent uploads of one id cannot interleave."""
    schema = schema or ble_schema.load_default_schema()

    with tempfile.TemporaryDirectory(prefix="vehicle-server-ingest-") as tmp:
        tmp_path = Path(tmp)
        if source.is_file() and source.suffix == ".zip":
            extract_dir = tmp_path / "extracted"
            extract_dir.mkdir()
            _extract_zip_safely(source, extract_dir, settings.max_upload_bytes * UNPACK_FACTOR)
            base = _find_session_base(extract_dir)
        elif source.is_dir():
            base = _find_session_base(source)
        else:
            raise InvalidSessionError(f"source is neither a directory nor a .zip file: {source}")

        _validate_files(base)
        meta = _load_meta(base)
        session_id = meta["session_id"]
        content_hash = _content_hash(base)
        summary = _read_json_object(base / "summary.json", "summary.json")

        with _lock_for(session_id):
            existing = index.get_session(settings.index_db_path, session_id)
            if existing is not None:
                if existing.content_hash == content_hash:
                    existing_report_path = settings.sessions_dir / session_id / "report.json"
                    return IngestResult(
                        session_id=session_id,
                        created=False,
                        report=json.loads(existing_report_path.read_text()),
                        content_hash=content_hash,
                    )
                raise SessionConflictError(session_id)
            return _store_session(
                settings, schema, base, meta, summary, session_id, content_hash, device_id
            )


def _store_session(
    settings: Settings,
    schema: dict[str, Any],
    base: Path,
    meta: dict[str, Any],
    summary: dict[str, Any],
    session_id: str,
    content_hash: str,
    device_id: str | None,
) -> IngestResult:
    settings.sessions_dir.mkdir(parents=True, exist_ok=True)
    staging = settings.sessions_dir / f".staging-{uuid.uuid4().hex}"
    final_dir = settings.sessions_dir / session_id
    try:
        raw_dir = staging / "raw"
        raw_dir.mkdir(parents=True)
        for name in ALLOWED_FILES:
            src_path = base / name
            if src_path.is_file():
                shutil.copy2(src_path, raw_dir / name)

        try:
            report_dict = report.build_report(raw_dir, session_id, meta, summary, schema)
        except ContractError:
            raise  # a clear contract message; the API maps it to 422
        except (ValueError, KeyError, IndexError, csv.Error) as exc:
            # A CSV that cannot be parsed (binary data, ragged rows) is an invalid session,
            # not a server error; the staging directory is removed below.
            raise InvalidSessionError(
                f"a session file could not be parsed ({type(exc).__name__})"
            ) from exc
        if device_id is not None:
            # Who uploaded it (D-077 item 3): a device id or "operator"; absent for the CLI.
            report_dict["device_id"] = device_id
        parquet.write_session_parquet(staging, session_id, schema)

        # Derived signals and the class-B per-ride summaries never fail an ingest: an
        # exception is recorded as derived.error / derived_summary.error.
        derived_block, has_derived, summary_block = derived.store_all(staging, session_id)
        report_dict["derived"] = derived_block
        report_dict["derived_summary"] = summary_block
        (staging / "report.json").write_text(json.dumps(report_dict, indent=2) + "\n")

        # A directory without an index row is debris of a failed pre-A-6 ingest: replace it.
        if final_dir.exists():
            shutil.rmtree(final_dir)
        staging.rename(final_dir)  # atomic on one filesystem: readers see all or nothing

        index.upsert_session(
            settings.index_db_path,
            index.SessionIndexRow(
                session_id=session_id,
                created_utc=meta.get("created_utc"),
                imported_utc=datetime.datetime.now(datetime.UTC).isoformat(),
                content_hash=content_hash,
                app_version=meta.get("app_version"),
                ble_schema_version=meta.get("ble_schema_version"),
                packet_count=report_dict["packet_count"],
                loss_percent=report_dict["loss"]["loss_percent"],
                status=report_dict["status"],
                has_imu=(final_dir / "raw" / "imu.csv").is_file(),
                has_gps=(final_dir / "raw" / "gps.csv").is_file(),
                has_vehicle_signals=(final_dir / "raw" / "signals.csv").is_file(),
                has_derived=has_derived,
                defs_version=report_dict["defs_version"],
                device_id=device_id,
            ),
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    # D-123: rider notifications; a failure is logged and recorded, never fails the ingest.
    error = notifications.generate_safely(settings, session_id)
    if error is not None:
        report_dict["notifications"] = {"error": error}
    # D-129: the alert rules re-run over the stored ride (anomaly notifications); same contract.
    alert_error = alert_replay.replay_safely(settings, session_id)
    if alert_error is not None:
        report_dict["alerts"] = {"error": alert_error}
    if error is not None or alert_error is not None:
        (final_dir / "report.json").write_text(json.dumps(report_dict, indent=2) + "\n")

    return IngestResult(
        session_id=session_id, created=True, report=report_dict, content_hash=content_hash
    )


def rederive_session(settings: Settings, session_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recomputes derived.parquet and derived_summary.parquet of a stored session, rewrites the
    `derived` and `derived_summary` blocks of report.json and the index flag. Returns both
    blocks. Raises FileNotFoundError for an unknown session."""
    session_dir = settings.sessions_dir / session_id
    report_path = session_dir / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"unknown session: {session_id}")

    block, has_derived, summary_block = derived.store_all(session_dir, session_id)
    report_dict = json.loads(report_path.read_text())
    report_dict["derived"] = block
    report_dict["derived_summary"] = summary_block
    report_path.write_text(json.dumps(report_dict, indent=2) + "\n")
    index.set_has_derived(settings.index_db_path, session_id, has_derived)
    return block, summary_block
