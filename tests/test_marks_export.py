"""Tests for offline ride-mark JSONL export CLI (G6-3, G8-1, D-133 items 4-5, T65)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vehicle_server import cli, index, marks, marks_export
from vehicle_server.config import Settings

RIDE_A_ID = "20261116-090000-aaaa"
RIDE_A_START_UTC = "2026-11-16T09:00:00.000Z"
RIDE_A_START_MS = 1_794_819_600_000  # 2026-11-16T09:00:00.000Z
RIDE_A_DURATION_MS = 1_200_000  # 20 minutes -> end 09:20:00Z

RIDE_B_ID = "20261118-140000-bbbb"
RIDE_B_START_UTC = "2026-11-18T14:00:00.000Z"
RIDE_B_START_MS = 1_795_010_400_000  # 2026-11-18T14:00:00.000Z
RIDE_B_DURATION_MS = 600_000  # 10 minutes -> end 14:10:00Z


def _ms_to_iso(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _write_time_parquet(
    settings: Settings,
    session_id: str,
    kind: str,
    rx_utc_ms_list: list[int | None],
    device_time_ms_list: list[int | None],
) -> Path:
    parquet_dir = settings.sessions_dir / session_id / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    path = parquet_dir / f"{kind}.parquet"
    table = pa.table(
        {
            "session_id": pa.array([session_id] * len(rx_utc_ms_list), type=pa.string()),
            "rx_utc": pa.array(
                [_ms_to_iso(v) if v is not None else None for v in rx_utc_ms_list],
                type=pa.string(),
            ),
            "device_time_ms": pa.array(device_time_ms_list, type=pa.int64()),
        }
    )
    pq.write_table(table, path)
    return path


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
    _write_time_parquet(
        settings,
        RIDE_A_ID,
        "telemetry",
        [RIDE_A_START_MS + i * 1000 + 50 for i in range(5)],
        [5_000 + i * 1000 for i in range(5)],
    )
    _write_time_parquet(
        settings,
        RIDE_B_ID,
        "telemetry",
        [RIDE_B_START_MS + i * 1000 + 50 for i in range(5)],
        [10_000 + i * 1000 for i in range(5)],
    )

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


def test_export_device_time_mapping_offset_delay_jitter_and_before_first_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """D-133 item 5: device_time_ms starting at 5000 ms, constant delay, outlier jitter,
    and a mark inside the ride window before the first Parquet row (offset, not lookup)."""
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, api_token=None, max_upload_mb=10)
    _seed_session(settings, RIDE_A_ID, RIDE_A_START_UTC, RIDE_A_DURATION_MS)

    # First Parquet row arrives 10 s after ride start with device_time_ms = 5000 ms.
    # Constant base receive delay = 50 ms, plus jitter and one huge 900 ms outlier.
    # Delays: [40, 45, 50, 55, 900] -> median delay = 50 ms.
    delays = [40, 45, 50, 55, 900]
    first_row_t = RIDE_A_START_MS + 10_000
    rx_ms = [first_row_t + i * 1_000 + d for i, d in enumerate(delays)]
    dev_ms = [5_000 + i * 1_000 for i in range(len(delays))]
    _write_time_parquet(settings, RIDE_A_ID, "telemetry", rx_ms, dev_ms)

    # Mark 1: 2 s BEFORE the first Parquet row (offset_s = 8.0, still mapped via offset).
    # offset_ms = (RIDE_A_START_MS + 10_000 + 50) - 5_000 = RIDE_A_START_MS + 5_050
    # device_time_ms = (RIDE_A_START_MS + 8_000) - (RIDE_A_START_MS + 5_050) = 2_950
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS + 8_000,
        kind="noise",
        mark_id="m-before-first-row",
    )
    # Mark 2: at first row + 2000 ms + 50 ms receive delay -> exact device_time_ms = 7000.
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=first_row_t + 2_050,
        kind="misfire",
        mark_id="m-during-rows",
    )

    out_file = tmp_path / "mapped.jsonl"
    code, stdout, stderr = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        ["marks", "export", "--out", str(out_file), "--owner", "user:alice"],
    )
    assert code == 0
    assert stderr == ""
    assert "exported 2 mark(s)" in stdout
    assert "without device_time_ms" not in stdout

    rows = _read_jsonl(out_file)
    assert rows == [
        {
            "session_id": RIDE_A_ID,
            "mark_id": "m-before-first-row",
            "offset_s": 8.0,
            "kind": "noise",
            "has_note": False,
            "device_time_ms": 2_950,
            "time_kind": "telemetry",
        },
        {
            "session_id": RIDE_A_ID,
            "mark_id": "m-during-rows",
            "offset_s": 12.05,
            "kind": "misfire",
            "has_note": False,
            "device_time_ms": 7_000,
            "time_kind": "telemetry",
        },
    ]


def test_export_kind_selection_matches_ml_base_and_fallback_order(tmp_path: Path) -> None:
    """Base kind picks the kind with most rows among (telemetry, imu), ties to telemetry,
    then falls back in fixed order (telemetry, imu, gps, signals)."""
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, api_token=None, max_upload_mb=10)

    # Session 1: imu has more rows than telemetry -> time_kind == "imu".
    _seed_session(settings, RIDE_A_ID, RIDE_A_START_UTC, RIDE_A_DURATION_MS)
    _write_time_parquet(
        settings,
        RIDE_A_ID,
        "telemetry",
        [RIDE_A_START_MS + i * 1_000 + 80 for i in range(4)],
        [5_000 + i * 1_000 for i in range(4)],
    )
    _write_time_parquet(
        settings,
        RIDE_A_ID,
        "imu",
        [RIDE_A_START_MS + i * 100 + 30 for i in range(10)],
        [5_000 + i * 100 for i in range(10)],
    )
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_A_START_MS + 1_030,
        kind="vibration",
        mark_id="m-imu",
    )

    # Session 2: only signals.parquet exists -> falls back to "signals".
    _seed_session(settings, RIDE_B_ID, RIDE_B_START_UTC, RIDE_B_DURATION_MS)
    _write_time_parquet(
        settings,
        RIDE_B_ID,
        "signals",
        [RIDE_B_START_MS + i * 500 + 20 for i in range(4)],
        [5_000 + i * 500 for i in range(4)],
    )
    marks.create_mark(
        settings.index_db_path,
        "user:alice",
        t_utc=RIDE_B_START_MS + 1_020,
        kind="noise",
        mark_id="m-sig",
    )

    out_file = tmp_path / "kinds.jsonl"
    summary = marks_export.export_marks(settings, out_file, owner="user:alice")
    assert summary.exported == 2
    assert summary.unmapped_marks == 0
    assert summary.unmapped_sessions == 0
    assert summary.warnings == ()

    by_id = {r["mark_id"]: r for r in _read_jsonl(out_file)}
    assert by_id["m-imu"]["time_kind"] == "imu"
    assert by_id["m-imu"]["device_time_ms"] == 6_000
    assert by_id["m-sig"]["time_kind"] == "signals"
    assert by_id["m-sig"]["device_time_ms"] == 6_000


def test_export_unmapped_sessions_backwards_jump_too_few_rows_and_no_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No guessed values: backwards device_time_ms, < MIN_TIME_AXIS_ROWS rows, and missing
    Parquet each omit device_time_ms/time_kind, emit one warning per session, and update counts."""
    data_dir = tmp_path / "data"
    settings = Settings(data_dir=data_dir, api_token=None, max_upload_mb=10)

    sid_backwards = "20261116-090000-back"
    sid_few = "20261117-090000-few"
    sid_nopq = "20261118-090000-nopq"
    t_back = 1_794_819_600_000
    t_few = 1_794_906_000_000
    t_nopq = 1_794_992_400_000

    _seed_session(settings, sid_backwards, _ms_to_iso(t_back), 600_000)
    _seed_session(settings, sid_few, _ms_to_iso(t_few), 600_000)
    _seed_session(settings, sid_nopq, _ms_to_iso(t_nopq), 600_000)

    # Backwards jump (MCU reset) in imu.parquet, even though telemetry.parquet is monotonic:
    # must refuse to guess and not fall back past an MCU reset.
    _write_time_parquet(
        settings,
        sid_backwards,
        "telemetry",
        [t_back + i * 1_000 + 50 for i in range(4)],
        [5_000 + i * 1_000 for i in range(4)],
    )
    _write_time_parquet(
        settings,
        sid_backwards,
        "imu",
        [t_back + i * 1_000 + 50 for i in range(6)],
        [5_000, 6_000, 7_000, 1_000, 2_000, 3_000],
    )
    # Too few rows (2 < MIN_TIME_AXIS_ROWS == 3).
    _write_time_parquet(
        settings,
        sid_few,
        "telemetry",
        [t_few + 50, t_few + 1_050],
        [5_000, 6_000],
    )
    # sid_nopq intentionally has no parquet/ files.

    # Put two marks in sid_backwards to verify only ONE warning is emitted per session.
    for idx, (_sid, t_utc) in enumerate(
        [
            (sid_backwards, t_back + 10_000),
            (sid_backwards, t_back + 20_000),
            (sid_few, t_few + 10_000),
            (sid_nopq, t_nopq + 10_000),
        ]
    ):
        marks.create_mark(
            settings.index_db_path,
            "user:alice",
            t_utc=t_utc,
            kind="other",
            mark_id=f"m-{idx}",
        )

    out_file = tmp_path / "unmapped.jsonl"
    summary = marks_export.export_marks(settings, out_file, owner="user:alice")
    assert summary.exported == 4
    assert summary.unmapped_marks == 4
    assert summary.unmapped_sessions == 3
    assert len(summary.warnings) == 3

    rows = _read_jsonl(out_file)
    assert len(rows) == 4
    for row in rows:
        assert "device_time_ms" not in row
        assert "time_kind" not in row
        assert isinstance(row["offset_s"], float)

    # Verify CLI stderr reports each session with its reason and stdout counts unmapped marks.
    out_cli = tmp_path / "unmapped-cli.jsonl"
    code, stdout, stderr = _run_cli(
        monkeypatch,
        capsys,
        data_dir,
        ["marks", "export", "--out", str(out_cli), "--owner", "user:alice"],
    )
    assert code == 0
    assert "exported 4 mark(s)" in stdout
    assert "4 without device_time_ms across 3 session(s)" in stdout
    assert f"session {sid_backwards}" in stderr and "goes backwards" in stderr
    assert f"session {sid_few}" in stderr and "minimum 3" in stderr
    assert f"session {sid_nopq}" in stderr and "no Parquet file" in stderr
    assert stderr.count(f"session {sid_backwards}") == 1
