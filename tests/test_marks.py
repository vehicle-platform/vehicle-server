"""Tests for ride event marks API, storage migration, validation and user isolation (G4-4, T68)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import get_args

from fastapi.testclient import TestClient

from vehicle_server import accounts, index, marks, marks_api
from vehicle_server.api import create_app
from vehicle_server.auth import parse_device_entries
from vehicle_server.config import Settings

OP_TOKEN = "op-token-marks-0123456789"
DEV_A_TOKEN = "dev-a-token-marks-0123456789"
DEV_B_TOKEN = "dev-b-token-marks-0123456789"
RIDE_ID = "20261116-090000-d83e"
RIDE_START_UTC = "2026-11-16T09:00:00.000Z"
RIDE_START_MS = 1_794_819_600_000  # 2026-11-16T09:00:00.000Z
RIDE_DURATION_MS = 1_200_000  # 20 minutes


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _seed_ride(
    settings: Settings,
    session_id: str = RIDE_ID,
    device_id: str = "dev-a",
    created_utc: str = RIDE_START_UTC,
    duration_ms: int = RIDE_DURATION_MS,
) -> Path:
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
            imported_utc="2026-11-16T10:00:00Z",
            content_hash="abc123",
            app_version="0.1.0",
            ble_schema_version=4,
            packet_count=100,
            loss_percent=0.0,
            status="ok",
            has_imu=True,
            defs_version="0.33.0",
            device_id=device_id,
        ),
    )
    return sdir


def _setup(tmp_path: Path) -> tuple[Settings, TestClient]:
    entries, readers = parse_device_entries(f"dev-a = {DEV_A_TOKEN}\ndev-b = {DEV_B_TOKEN}\n")
    settings = Settings(
        data_dir=tmp_path / "data",
        api_token=OP_TOKEN,
        max_upload_mb=10,
        device_tokens=entries,
        reader_ids=readers,
    )
    _seed_ride(settings)
    app = create_app(settings)
    return settings, TestClient(app)


def _register_and_login(
    client: TestClient,
    settings: Settings,
    username: str,
    *,
    vehicle_id: str | None = None,
    bind_device: str | None = None,
) -> tuple[str, str]:
    store = accounts.AccountStore(settings.auth_db_path)
    if vehicle_id is None:
        devs = (bind_device,) if bind_device is not None else ()
        vehicle_id, code = store.create_vehicle(f"Bike {username}", device_ids=devs)
    else:
        if bind_device is not None:
            store.bind_device(vehicle_id, bind_device)
        code = store.new_claim_code(vehicle_id)
    reg = client.post(
        "/auth/register",
        json={
            "username": username,
            "password": "correct-horse-battery-staple",
            "vehicle_id": vehicle_id,
            "claim_code": code,
        },
    )
    assert reg.status_code == 201, reg.text
    return str(reg.json()["token"]), vehicle_id


def test_create_list_window_and_delete_mark(tmp_path: Path) -> None:
    _, client = _setup(tmp_path)
    headers = _bearer(OP_TOKEN)

    # Create with explicit id inside the ride window
    r1 = client.post(
        "/marks",
        headers=headers,
        json={
            "id": "mark-1",
            "t_utc": RIDE_START_MS + 60_000,
            "kind": "vibration",
            "note": "  buzz at 5000 rpm  ",
        },
    )
    assert r1.status_code == 201
    assert r1.json() == {
        "id": "mark-1",
        "t_utc": RIDE_START_MS + 60_000,
        "kind": "vibration",
        "note": "buzz at 5000 rpm",
    }

    # Exact idempotent retry returns 200 and does not duplicate
    r1_dup = client.post(
        "/marks",
        headers=headers,
        json={
            "id": "mark-1",
            "t_utc": RIDE_START_MS + 60_000,
            "kind": "vibration",
            "note": "buzz at 5000 rpm",
        },
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json() == r1.json()

    # Same id with different payload returns 409
    r1_conflict = client.post(
        "/marks",
        headers=headers,
        json={"id": "mark-1", "t_utc": RIDE_START_MS + 60_000, "kind": "noise"},
    )
    assert r1_conflict.status_code == 409

    # Create boundary marks (at start and end) + outside marks (before and after)
    r_start = client.post(
        "/marks", headers=headers, json={"t_utc": RIDE_START_MS, "kind": "misfire"}
    )
    assert r_start.status_code == 201 and r_start.json()["id"]
    r_end = client.post(
        "/marks",
        headers=headers,
        json={"id": "mark-end", "t_utc": RIDE_START_MS + RIDE_DURATION_MS, "kind": "other"},
    )
    assert r_end.status_code == 201
    assert (
        client.post(
            "/marks", headers=headers, json={"t_utc": RIDE_START_MS - 1, "kind": "traffic"}
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/marks",
            headers=headers,
            json={"t_utc": RIDE_START_MS + RIDE_DURATION_MS + 1, "kind": "rough_road"},
        ).status_code
        == 201
    )

    listing = client.get(f"/rides/{RIDE_ID}/marks", headers=headers)
    assert listing.status_code == 200
    body = listing.json()
    assert body["ride_id"] == RIDE_ID
    assert body["start_utc_ms"] == RIDE_START_MS
    assert body["end_utc_ms"] == RIDE_START_MS + RIDE_DURATION_MS
    assert [m["kind"] for m in body["marks"]] == ["misfire", "vibration", "other"]

    # Delete own mark
    assert client.delete("/marks/mark-1", headers=headers).status_code == 204
    assert client.delete("/marks/mark-1", headers=headers).status_code == 404
    after = client.get(f"/rides/{RIDE_ID}/marks", headers=headers).json()
    assert [m["kind"] for m in after["marks"]] == ["misfire", "other"]


def test_mark_validation_and_no_position_fields(tmp_path: Path) -> None:
    _, client = _setup(tmp_path)
    headers = _bearer(OP_TOKEN)

    bad_payloads = [
        {"t_utc": RIDE_START_MS, "kind": "bogus_kind"},
        {"t_utc": -1, "kind": "noise"},
        {"t_utc": True, "kind": "noise"},
        {"t_utc": "12345", "kind": "noise"},
        {"t_utc": RIDE_START_MS, "kind": "noise", "note": "x" * 201},
        {"id": "../bad", "t_utc": RIDE_START_MS, "kind": "noise"},
        # D-076: no position fields allowed in marks
        {"t_utc": RIDE_START_MS, "kind": "noise", "lat": 41.0, "lon": 29.0},
        {"t_utc": RIDE_START_MS, "kind": "noise", "position": [41.0, 29.0]},
    ]
    for payload in bad_payloads:
        res = client.post("/marks", headers=headers, json=payload)
        assert res.status_code == 422, f"expected 422 for {payload!r}, got {res.status_code}"

    # Whitespace-only note normalizes to None; 200-char note is accepted
    ok_blank = client.post(
        "/marks",
        headers=headers,
        json={"t_utc": RIDE_START_MS, "kind": "warning_light", "note": "   "},
    )
    assert ok_blank.status_code == 201 and ok_blank.json()["note"] is None
    ok_200 = client.post(
        "/marks", headers=headers, json={"t_utc": RIDE_START_MS, "kind": "other", "note": "a" * 200}
    )
    assert ok_200.status_code == 201 and len(ok_200.json()["note"]) == 200


def test_mark_per_user_and_ride_isolation(tmp_path: Path) -> None:
    settings, client = _setup(tmp_path)
    tok_alice, veh_alice = _register_and_login(client, settings, "alice", bind_device="dev-a")
    tok_bob, _ = _register_and_login(client, settings, "bob", bind_device="dev-b")
    # Also register carol bound to the SAME vehicle/device as alice (shared bike)
    carol_tok, _ = _register_and_login(client, settings, "carol", vehicle_id=veh_alice)

    # Alice creates a mark in her ride
    created = client.post(
        "/marks",
        headers=_bearer(tok_alice),
        json={"id": "shared-id", "t_utc": RIDE_START_MS + 10_000, "kind": "misfire"},
    )
    assert created.status_code == 201

    # Bob cannot access Alice's ride -> 404, and cannot delete Alice's mark -> 404
    assert client.get(f"/rides/{RIDE_ID}/marks", headers=_bearer(tok_bob)).status_code == 404
    assert client.delete("/marks/shared-id", headers=_bearer(tok_bob)).status_code == 404

    # Carol can read the shared ride, but does NOT see Alice's marks and gets 404 deleting it
    carol_list = client.get(f"/rides/{RIDE_ID}/marks", headers=_bearer(carol_tok))
    assert carol_list.status_code == 200 and carol_list.json()["marks"] == []
    assert client.delete("/marks/shared-id", headers=_bearer(carol_tok)).status_code == 404

    # Carol can create her own mark with the same id without colliding with Alice
    carol_create = client.post(
        "/marks",
        headers=_bearer(carol_tok),
        json={"id": "shared-id", "t_utc": RIDE_START_MS + 20_000, "kind": "noise"},
    )
    assert carol_create.status_code == 201

    # Alice still sees only her own mark
    alice_list = client.get(f"/rides/{RIDE_ID}/marks", headers=_bearer(tok_alice))
    assert alice_list.status_code == 200
    assert [m["kind"] for m in alice_list.json()["marks"]] == ["misfire"]


def test_legacy_index_sqlite_migrates_ride_marks_table(tmp_path: Path) -> None:
    db_path = tmp_path / "index.sqlite"
    # Create an older index.sqlite with only the original `sessions` table
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            created_utc TEXT,
            imported_utc TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            app_version TEXT,
            ble_schema_version INTEGER,
            packet_count INTEGER,
            loss_percent REAL,
            status TEXT,
            has_imu INTEGER NOT NULL DEFAULT 0,
            defs_version TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            RIDE_ID,
            RIDE_START_UTC,
            "2026-11-16T10:00:00Z",
            "h1",
            "0.1",
            4,
            10,
            0.0,
            "ok",
            1,
            "0.33.0",
        ),
    )
    conn.commit()
    conn.close()

    saved, created = marks.create_mark(
        db_path, "user:alice", t_utc=RIDE_START_MS + 5000, kind="rough_road", mark_id="m-mig"
    )
    assert created and saved.id == "m-mig"
    # Existing session row survived the additive migration
    row = index.get_session(db_path, RIDE_ID)
    assert row is not None and row.session_id == RIDE_ID
    found = marks.list_marks_in_window(db_path, "user:alice", RIDE_START_MS, RIDE_START_MS + 10_000)
    assert [m.id for m in found] == ["m-mig"]


def test_kind_literal_matches_single_source() -> None:
    assert get_args(marks_api.MarkKind) == marks.MARK_KINDS


def test_create_mark_retry_is_idempotent_and_conflict_keeps_original(tmp_path: Path) -> None:
    db_path = tmp_path / "index.sqlite"
    first, created = marks.create_mark(
        db_path, "op", t_utc=RIDE_START_MS, kind="noise", note="a", mark_id="m1"
    )
    again, created_again = marks.create_mark(
        db_path, "op", t_utc=RIDE_START_MS, kind="noise", note="a", mark_id="m1"
    )
    assert created and not created_again and first == again
    try:
        marks.create_mark(db_path, "op", t_utc=RIDE_START_MS, kind="other", mark_id="m1")
    except marks.MarkConflictError:
        pass
    else:
        raise AssertionError("expected MarkConflictError")
    found = marks.list_marks_in_window(db_path, "op", 0, RIDE_START_MS * 2)
    assert [(m.id, m.kind) for m in found] == [("m1", "noise")]
