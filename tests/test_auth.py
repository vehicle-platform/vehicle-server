"""Per-device tokens (D-077 item 3): parsing, resolution, HTTP + WebSocket auth, device id."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from vehicle_server import index, stream
from vehicle_server.api import create_app
from vehicle_server.auth import (
    OPERATOR,
    DeviceTokensError,
    load_device_tokens,
    parse_device_tokens,
    resolve_token,
)
from vehicle_server.config import Settings, load_settings

from .conftest import zip_fixture

DEVICES = (("phone-1", "tok-phone"), ("raspi", "tok-raspi"))


def _settings(tmp_path: Path, api_token: str | None = "op-token", devices=DEVICES) -> Settings:
    return Settings(
        data_dir=tmp_path / "data", api_token=api_token, max_upload_mb=100, device_tokens=devices
    )


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _upload(client: TestClient, fixtures_dir: Path, tmp_path: Path, token: str):
    body = zip_fixture(fixtures_dir / "v2_session", tmp_path / "s.zip").read_bytes()
    return client.post(
        "/sessions",
        headers=_bearer(token),
        files={"archive": ("s.zip", io.BytesIO(body), "application/zip")},
    )


# ---------------------------------------------------------------- parsing


def test_parse_ignores_comments_and_blank_lines():
    text = "# devices\n\nphone-1 = abc\n  raspi=def  \n# trailing\n"
    assert parse_device_tokens(text) == (("phone-1", "abc"), ("raspi", "def"))


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("phone-1 abc\n", "expected 'device_id = token'"),
        ("phone-1 =\n", "expected 'device_id = token'"),
        ("= abc\n", "expected 'device_id = token'"),
        ("bad id = abc\n", "invalid device id"),
        ("operator = abc\n", "reserved"),
        ("a = x\na = y\n", "duplicate device id"),
        ("a = x\nb = x\n", "already used"),
    ],
)
def test_parse_rejects_malformed_lines_with_line_number(text: str, fragment: str):
    with pytest.raises(DeviceTokensError, match=fragment) as exc:
        parse_device_tokens(text, "tokens")
    assert "tokens:" in str(exc.value)
    assert "abc" not in str(exc.value)  # never echoes a token


def test_load_missing_file_is_a_clear_error(tmp_path: Path):
    with pytest.raises(DeviceTokensError, match="VEHICLE_DEVICE_TOKENS_FILE"):
        load_device_tokens(tmp_path / "nope")


def test_load_settings_reads_tokens_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    f = tmp_path / "tokens"
    f.write_text("phone-1 = abc\n")
    monkeypatch.setenv("VEHICLE_DEVICE_TOKENS_FILE", str(f))
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path / "d"))
    assert load_settings().device_tokens == (("phone-1", "abc"),)


# ---------------------------------------------------------------- resolution


def test_resolve_operator_device_unknown_and_missing():
    assert resolve_token("op-token", "op-token", DEVICES) == OPERATOR
    assert resolve_token("tok-raspi", "op-token", DEVICES) == "raspi"
    assert resolve_token("nope", "op-token", DEVICES) is None
    assert resolve_token("", "op-token", DEVICES) is None
    assert resolve_token(None, "op-token", DEVICES) is None
    assert resolve_token("tok-phone", None, DEVICES) == "phone-1"
    assert resolve_token("op-token", None, DEVICES) is None


# ---------------------------------------------------------------- HTTP


def test_http_device_and_operator_tokens_both_work(tmp_path: Path):
    client = TestClient(create_app(_settings(tmp_path)))
    assert client.get("/sessions", headers=_bearer("op-token")).status_code == 200
    assert client.get("/sessions", headers=_bearer("tok-phone")).status_code == 200


def test_http_unknown_token_401_and_wrong_scheme_401(tmp_path: Path):
    client = TestClient(create_app(_settings(tmp_path)))
    assert client.get("/sessions", headers=_bearer("nope")).status_code == 401
    assert client.get("/sessions", headers={"Authorization": "Basic tok-phone"}).status_code == 401
    assert client.get("/sessions").status_code == 401


def test_http_503_only_when_nothing_configured(tmp_path: Path):
    none = TestClient(create_app(_settings(tmp_path, api_token=None, devices=())))
    assert none.get("/sessions", headers=_bearer("x")).status_code == 503
    only_devices = TestClient(create_app(_settings(tmp_path, api_token=None)))
    assert only_devices.get("/sessions", headers=_bearer("tok-phone")).status_code == 200
    assert only_devices.get("/sessions", headers=_bearer("op-token")).status_code == 401


def test_upload_records_device_id_and_lists_it(tmp_path: Path, fixtures_dir: Path):
    client = TestClient(create_app(_settings(tmp_path)))
    resp = _upload(client, fixtures_dir, tmp_path, "tok-phone")
    assert resp.status_code == 201
    assert resp.json()["device_id"] == "phone-1"
    rows = client.get("/sessions", headers=_bearer("op-token")).json()
    assert [r["device_id"] for r in rows] == ["phone-1"]
    sid = rows[0]["session_id"]
    report = client.get(f"/sessions/{sid}/report", headers=_bearer("op-token")).json()
    assert report["device_id"] == "phone-1"


def test_upload_with_operator_token_records_operator(tmp_path: Path, fixtures_dir: Path):
    client = TestClient(create_app(_settings(tmp_path)))
    assert _upload(client, fixtures_dir, tmp_path, "op-token").status_code == 201
    rows = client.get("/sessions", headers=_bearer("op-token")).json()
    assert rows[0]["device_id"] == OPERATOR


def test_index_migration_adds_device_id_column(tmp_path: Path):
    import sqlite3

    db = tmp_path / "index.sqlite"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, created_utc TEXT,"
        " imported_utc TEXT NOT NULL, content_hash TEXT NOT NULL, app_version TEXT,"
        " ble_schema_version INTEGER, packet_count INTEGER, loss_percent REAL, status TEXT,"
        " has_imu INTEGER NOT NULL DEFAULT 0, defs_version TEXT, has_gps INTEGER NOT NULL"
        " DEFAULT 0, has_vehicle_signals INTEGER NOT NULL DEFAULT 0,"
        " has_derived INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute(
        "INSERT INTO sessions (session_id, imported_utc, content_hash) VALUES ('s1', 'n', 'h')"
    )
    conn.commit()
    conn.close()
    rows = index.list_sessions(db)
    assert rows[0].device_id is None


# ---------------------------------------------------------------- WebSocket


def test_ws_hello_with_device_token_is_accepted(tmp_path: Path):
    with (
        TestClient(create_app(_settings(tmp_path))) as client,
        client.websocket_connect("/ws/live") as ws,
    ):
        ws.send_text(json.dumps({"type": "hello", "token": "tok-raspi"}))
        assert json.loads(ws.receive_text())["type"] == "heartbeat"


def test_ws_hello_with_unknown_token_is_rejected(tmp_path: Path):
    with (
        TestClient(create_app(_settings(tmp_path))) as client,
        client.websocket_connect("/ws/live") as ws,
    ):
        ws.send_text(json.dumps({"type": "hello", "token": "nope"}))
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
    assert exc.value.code == stream.CLOSE_POLICY


def test_ws_not_configured_closes_1011(tmp_path: Path):
    with (
        TestClient(create_app(_settings(tmp_path, api_token=None, devices=()))) as client,
        client.websocket_connect("/ws/live") as ws,
    ):
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
    assert exc.value.code == stream.CLOSE_NOT_CONFIGURED
