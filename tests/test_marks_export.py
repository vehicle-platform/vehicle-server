"""Tests for offline ride-mark JSONL export CLI (G6-3, D-133 item 4, T65)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest

from vehicle_server import cli, index, marks
from vehicle_server.config import Settings

RIDE_A_ID = "20261116-090000-aaaa"
RIDE_A_START_UTC = "2026-11-16T09:00:00.000Z"
RIDE_A_START_MS = 1_794_819_600_000  # 2026-11-16T09:00:00.000Z
RIDE_A_DURATION_MS = 1_200_000  # 20 minutes -> end 09:20:00Z

RIDE_B_ID = "20261118-140000-bbbb"
RIDE_B_START_UTC = "2026-11-18T14:00:00.000Z"
RIDE_B_START_MS = 1_795_010_400_000  # 2026-11-18T14:00:00.000Z
RIDE_B_DURATION_MS = 600_000  # 10 minutes -> end 14:10:00Z


def _seed_session(
    settings: Settings,
    session_id: str,
    created_utc: str,
    duration_ms: int,
    *,
    device_id: str = "dev-a",
) -> None:
    sdir = settings.sessions_dir / session_id
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "report.json").write_text(
        json.dumps({"session_id": session_id, "summary_json": {"duration_ms": duration_ms}}),
        encoding="utf-8",
    )
    index.upsert_session(
        settings.index_db_path,
        index.SessionIndexRow(
            session_id=session_id,
            created_utc=created_utc,
            imported_utc="2026-11-19T00:00:00Z",
            content_hash=f"hash-{session_id}",
            app_version="0.1.0",
            ble_schema_version=4,
            packet_count=50,
            loss_percent=0.0,
            status="ok",
            has_imu=True,
            defs_version="0.33.0",
            device_id=device_id,
        ),
    )


def _run_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    data_dir: Path,
    argv: list[str],
) -> tuple[int, str, str]:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(data_dir))
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    captured = capsys.readouterr()
    code = exc.value.code if isinstance(exc.value.code, int) else 1
    return code, captured.out, captured.err


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [json.loads(line) for line in text.splitlines()]


def test_export_inside_outside_window_inclusive_bounds_and_notes_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, api_token=None, max_upload_mb=10)
    _seed_session(settings, RIDE_A_ID, RIDE_A_START_UTC, RIDE_A_DURATION_MS)

    # Exact start, middle (with note), exact end, plus one before and one after window.
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS - 1,
        kind="noise",
        note="before start",
        mark_id="m-before",
    )
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS,
        kind="misfire",
        note=None,
        mark_id="m-start",
    )
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS + 90_500,
        kind="vibration",
        note="personal phone number 555-0100",
        mark_id="m-mid",
    )
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS + RIDE_A_DURATION_MS,
        kind="rough_road",
        note="at end",
        mark_id="m-end",
    )
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS + RIDE_A_DURATION_MS + 1,
        kind="traffic",
        note="after end",
        mark_id="m-after",
    )

    out_default = tmp_path / "marks.jsonl"
    code, stdout, stderr = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        ["marks", "export", "--out", str(out_default)],
    )
    assert code == 0
    assert "exported 3 mark(s)" in stdout
    assert "2" in stderr
    assert "outside" in stderr

    rows = _read_jsonl(out_default)
    assert rows == [
        {
            "session_id": RIDE_A_ID,
            "mark_id": "m-start",
            "offset_s": 0.0,
            "kind": "misfire",
            "has_note": False,
        },
        {
            "session_id": RIDE_A_ID,
            "mark_id": "m-mid",
            "offset_s": 90.5,
            "kind": "vibration",
            "has_note": True,
        },
        {
            "session_id": RIDE_A_ID,
            "mark_id": "m-end",
            "offset_s": 1200.0,
            "kind": "rough_road",
            "has_note": True,
        },
    ]
    # Notes, owner principals, and GPS position must never leak by default.
    raw = out_default.read_text(encoding="utf-8")
    assert "555-0100" not in raw
    assert "user:alice" not in raw
    for row in rows:
        assert "note" not in row
        assert "owner" not in row
        assert "lat" not in row and "lon" not in row

    # With --include-notes, notes appear only for marks that have one.
    out_notes = tmp_path / "marks-with-notes.jsonl"
    code2, _, stderr2 = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        ["marks", "export", "--out", str(out_notes), "--include-notes"],
    )
    assert code2 == 0
    assert "2" in stderr2
    rows_notes = _read_jsonl(out_notes)
    assert "note" not in rows_notes[0]
    assert rows_notes[1]["note"] == "personal phone number 555-0100"
    assert rows_notes[2]["note"] == "at end"


def test_export_owner_and_date_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, api_token=None, max_upload_mb=10)
    _seed_session(settings, RIDE_A_ID, RIDE_A_START_UTC, RIDE_A_DURATION_MS)
    _seed_session(settings, RIDE_B_ID, RIDE_B_START_UTC, RIDE_B_DURATION_MS)

    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS + 10_000,
        kind="noise",
        mark_id="alice-a",
    )
    marks.create_mark(
        settings.index_db_path,
        "user:bob",
        t_utc=RIDE_A_START_MS + 20_000,
        kind="vibration",
        mark_id="bob-a",
    )
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_B_START_MS + 30_000,
        kind="misfire",
        mark_id="alice-b",
    )
    marks.create_mark(
        settings.index_db_path,
        "user:bob",
        t_utc=RIDE_B_START_MS + RIDE_B_DURATION_MS + 5_000,
        kind="other",
        mark_id="bob-outside",
    )

    out_owner = tmp_path / "alice.jsonl"
    code, _, stderr = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        ["marks", "export", "--out", str(out_owner), "--owner", "user:alice"],
    )
    assert code == 0
    assert stderr == ""
    assert [r["mark_id"] for r in _read_jsonl(out_owner)] == ["alice-a", "alice-b"]

    # Date-only --from / --to covers the full inclusive UTC day.
    out_day = tmp_path / "day-b.jsonl"
    code_day, _, _ = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        [
            "marks",
            "export",
            "--out",
            str(out_day),
            "--owner",
            "user:alice",
            "--from",
            "2026-11-18",
            "--to",
            "2026-11-18",
        ],
    )
    assert code_day == 0
    assert [r["mark_id"] for r in _read_jsonl(out_day)] == ["alice-b"]


def test_export_empty_store_and_db_without_marks_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_dir = tmp_path / "empty-data"
    empty_dir.mkdir()
    out_file = tmp_path / "empty.jsonl"
    code, stdout, stderr = _run_cli(
        monkeypatch,
        capsys,
        empty_dir,
        ["marks", "export", "--out", str(out_file)],
    )
    assert code == 0
    assert "exported 0 mark(s)" in stdout
    assert "warning: no index database" in stderr  # a missing input is never silent
    assert out_file.read_text(encoding="utf-8") == ""
    # Read-only export must not create index.sqlite in an empty store.
    assert not (empty_dir / "index.sqlite").exists()

    # Existing sqlite DB without ride_marks table still exports 0 rows cleanly.
    old_dir = tmp_path / "old-data"
    old_dir.mkdir()
    conn = sqlite3.connect(old_dir / "index.sqlite")
    conn.execute("CREATE TABLE unrelated (id TEXT)")
    conn.commit()
    conn.close()
    out_old = tmp_path / "old.jsonl"
    code_old, _, stderr_old = _run_cli(
        monkeypatch,
        capsys,
        old_dir,
        ["marks", "export", "--out", str(out_old)],
    )
    assert code_old == 0
    assert "no ride_marks table" in stderr_old
    assert out_old.read_text(encoding="utf-8") == ""


def test_export_bad_date_and_inverted_range_exit_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_file = tmp_path / "bad.jsonl"

    code, _, stderr = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        ["marks", "export", "--out", str(out_file), "--from", "not-a-date"],
    )
    assert code == 1
    assert "invalid ISO 8601" in stderr
    assert not out_file.exists()

    code2, _, stderr2 = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        [
            "marks",
            "export",
            "--out",
            str(out_file),
            "--from",
            "2026-11-20",
            "--to",
            "2026-11-10",
        ],
    )
    assert code2 == 1
    assert "--from must not be after --to" in stderr2
    assert not out_file.exists()


def test_export_unreadable_data_dir_corrupt_db_and_missing_out_dir_exit_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Missing data directory
    missing_dir = tmp_path / "does-not-exist"
    out_file = tmp_path / "out.jsonl"
    code, _, stderr = _run_cli(
        monkeypatch,
        capsys,
        missing_dir,
        ["marks", "export", "--out", str(out_file)],
    )
    assert code == 1
    assert "data directory" in stderr
    assert not out_file.exists()

    # Corrupt index.sqlite
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "index.sqlite").write_bytes(b"not a sqlite file")
    code_corrupt, _, stderr_corrupt = _run_cli(
        monkeypatch,
        capsys,
        corrupt_dir,
        ["marks", "export", "--out", str(out_file)],
    )
    assert code_corrupt == 1
    assert "index database" in stderr_corrupt

    # Missing output parent directory
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    code_out, _, stderr_out = _run_cli(
        monkeypatch,
        capsys,
        good_dir,
        ["marks", "export", "--out", str(tmp_path / "no-such-dir" / "out.jsonl")],
    )
    assert code_out == 1
    assert "output directory" in stderr_out

    # Unreadable data directory (chmod 000, skipped only if running as root)
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        locked_dir = tmp_path / "locked"
        locked_dir.mkdir()
        os.chmod(locked_dir, 0)
        try:
            code_locked, _, stderr_locked = _run_cli(
                monkeypatch,
                capsys,
                locked_dir,
                ["marks", "export", "--out", str(out_file)],
            )
            assert code_locked == 1
            assert "not readable" in stderr_locked
        finally:
            os.chmod(locked_dir, stat.S_IRWXU)


def test_export_overlapping_windows_and_missing_owner_are_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(data_dir))
    from vehicle_server.config import load_settings

    settings = load_settings()
    # Two sessions whose windows overlap (09:00-09:20 and 09:10-09:30).
    _seed_session(settings, RIDE_A_ID, RIDE_A_START_UTC, RIDE_A_DURATION_MS)
    _seed_session(settings, "20261116-091000-cccc", "2026-11-16T09:10:00.000Z", 1_200_000)
    marks.create_mark(
        settings.index_db_path,
        owner="user:alice",
        mark_id="both",
        t_utc=RIDE_A_START_MS + 900_000,
        kind="noise",
        note=None,
    )
    out_file = tmp_path / "out.jsonl"
    code, _, stderr = _run_cli(
        monkeypatch, capsys, data_dir, ["marks", "export", "--out", str(out_file)]
    )
    assert code == 0
    rows = _read_jsonl(out_file)
    # One line per window, as each ride's GET /rides/{id}/marks lists it; offsets differ.
    assert sorted(r["session_id"] for r in rows) == sorted([RIDE_A_ID, "20261116-091000-cccc"])
    assert sorted(r["offset_s"] for r in rows) == [300.0, 900.0]
    assert "1 mark(s) fall inside more than one session window" in stderr
    assert "no --owner given" in stderr

    code_owner, _, stderr_owner = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        ["marks", "export", "--out", str(out_file), "--owner", "user:alice"],
    )
    assert code_owner == 0
    assert "no --owner given" not in stderr_owner
