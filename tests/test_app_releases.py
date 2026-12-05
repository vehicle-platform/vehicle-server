"""D-153: Android app release distribution (`/app-releases/android`, CLI `app-release`)."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vehicle_server import cli
from vehicle_server.api import create_app
from vehicle_server.auth import parse_device_entries
from vehicle_server.config import Settings

OP, DEV, USER = "op-token-0123456789", "tok-dev-a-0123456789", None
BASE = "/app-releases/android"


def make_apk(payload: bytes = b"hello") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("AndroidManifest.xml", payload)
    return buf.getvalue()


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def upload(
    client: TestClient,
    apk: bytes,
    code: Any = 10,
    name: Any = "1.0.0",
    token: str = OP,
    notes: str | None = None,
):
    data: dict[str, Any] = {}
    if code is not None:
        data["version_code"] = str(code)
    if name is not None:
        data["version_name"] = name
    if notes is not None:
        data["notes"] = notes
    return client.post(
        BASE, headers=bearer(token), data=data, files={"apk": ("app.apk", io.BytesIO(apk))}
    )


@pytest.fixture
def world(tmp_path: Path) -> tuple[TestClient, str]:
    entries, readers = parse_device_entries(f"dev-a = {DEV}\n")
    settings = Settings(
        data_dir=tmp_path / "data",
        api_token=OP,
        max_upload_mb=1,
        device_tokens=entries,
        reader_ids=readers,
        max_apk_mb=1,
    )
    client = TestClient(create_app(settings))
    store = client.app.state.accounts  # type: ignore[attr-defined]
    vid, code = store.create_vehicle("Bike", ("dev-a",))
    token = client.post(
        "/auth/register",
        json={
            "username": "rider",
            "password": "a long enough pass",
            "vehicle_id": vid,
            "claim_code": code,
        },
    ).json()["token"]
    return client, token


def test_upload_created_then_identical_then_conflict(world):
    client, _ = world
    apk = make_apk()
    resp = upload(client, apk, notes="first")
    assert resp.status_code == 201
    body = resp.json()
    assert body == {
        "platform": "android",
        "version_code": 10,
        "version_name": "1.0.0",
        "sha256": hashlib.sha256(apk).hexdigest(),
        "size": len(apk),
        "notes": "first",
        "uploaded_utc": body["uploaded_utc"],
        "download_path": "/app-releases/android/10.apk",
    }
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", body["uploaded_utc"])
    again = upload(client, apk, name="ignored")
    assert again.status_code == 200
    assert again.json() == body
    other = upload(client, make_apk(b"different"))
    assert other.status_code == 409
    assert other.json()["detail"]


def test_upload_rejects_invalid_input(world):
    client, _ = world
    apk = make_apk()
    assert upload(client, b"not a zip at all").status_code == 422
    assert upload(client, b"").status_code == 422
    for code in (0, -1, "abc", "1.5", None, 2**40):
        assert upload(client, apk, code=code).status_code == 422, code
    assert upload(client, apk, name=None).status_code == 422
    assert upload(client, apk, name="").status_code == 422
    assert upload(client, apk, name="x" * 65).status_code == 422
    assert upload(client, apk, notes="n" * 2001).status_code == 422
    assert upload(client, apk, notes="n" * 2000).status_code == 201
    no_file = client.post(BASE, headers=bearer(OP), data={"version_code": "5", "version_name": "x"})
    assert no_file.status_code == 422
    assert client.get(f"{BASE}/latest", headers=bearer(OP)).json()["version_code"] == 10


def test_upload_too_large_is_413_and_leaves_nothing(world, tmp_path: Path):
    client, _ = world
    big = b"PK\x03\x04" + b"0" * (1024 * 1024 + 10)
    assert upload(client, big).status_code == 413
    assert client.get(f"{BASE}/latest", headers=bearer(OP)).status_code == 404
    leftovers = list((tmp_path / "data" / "app_releases" / "android").glob("*"))
    assert leftovers == []


def test_upload_is_operator_only(world):
    client, user = world
    apk = make_apk()
    assert upload(client, apk, token=DEV).status_code == 403
    assert upload(client, apk, token=user).status_code == 403
    assert client.post(BASE, files={"apk": ("a.apk", io.BytesIO(apk))}).status_code == 401
    assert client.get(f"{BASE}/latest", headers=bearer(OP)).status_code == 404


def test_latest_picks_highest_code_and_404_when_empty(world):
    client, user = world
    for token in (OP, DEV, user):
        resp = client.get(f"{BASE}/latest", headers=bearer(token))
        assert resp.status_code == 404
        assert resp.json() == {"detail": "no release"}
    for code in (7, 12, 9):
        assert upload(client, make_apk(str(code).encode()), code=code).status_code == 201
    for token in (OP, DEV, user):
        resp = client.get(f"{BASE}/latest", headers=bearer(token))
        assert resp.status_code == 200
        assert resp.json()["version_code"] == 12
    assert client.get(f"{BASE}/latest").status_code == 401


def test_download_bytes_and_headers(world):
    client, user = world
    apk = make_apk(b"payload")
    assert upload(client, apk, code=3).status_code == 201
    for token in (OP, DEV, user):
        resp = client.get(f"{BASE}/3.apk", headers=bearer(token))
        assert resp.status_code == 200
        assert resp.content == apk
        assert resp.headers["content-type"] == "application/vnd.android.package-archive"
        assert resp.headers["content-length"] == str(len(apk))
        assert resp.headers["x-content-sha256"] == hashlib.sha256(apk).hexdigest()
    assert client.get(f"{BASE}/3.apk").status_code == 401


def test_download_unknown_code_is_404(world):
    client, _ = world
    assert client.get(f"{BASE}/99.apk", headers=bearer(OP)).status_code == 404
    assert client.get(f"{BASE}/abc.apk", headers=bearer(OP)).status_code == 422
    assert client.get(f"{BASE}/{2**63}.apk", headers=bearer(OP)).status_code == 422


def _cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]) -> int:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    return exc_info.value.code


def test_cli_add_and_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys):
    apk_file = tmp_path / "app.apk"
    apk_file.write_bytes(make_apk(b"cli"))
    add = ["app-release", "add", str(apk_file), "--version-code", "21", "--version-name", "2.1"]
    assert _cli(monkeypatch, tmp_path, [*add, "--notes", "from cli"]) == 0
    assert "added" in capsys.readouterr().out
    assert _cli(monkeypatch, tmp_path, add) == 0  # identical
    assert "already stored" in capsys.readouterr().out
    other = tmp_path / "other.apk"
    other.write_bytes(make_apk(b"other"))
    assert (
        _cli(
            monkeypatch,
            tmp_path,
            ["app-release", "add", str(other), "--version-code", "21", "--version-name", "2.1"],
        )
        == 2
    )
    bad = tmp_path / "bad.apk"
    bad.write_bytes(b"nope")
    assert (
        _cli(
            monkeypatch,
            tmp_path,
            ["app-release", "add", str(bad), "--version-code", "22", "--version-name", "2.2"],
        )
        == 1
    )
    capsys.readouterr()
    assert _cli(monkeypatch, tmp_path, ["app-release", "list"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert out.startswith("21  2.1  ")
    assert hashlib.sha256(apk_file.read_bytes()).hexdigest() in out
    # the file is served by the HTTP app over the same data dir
    settings = Settings(data_dir=tmp_path / "data", api_token=OP, max_upload_mb=1)
    client = TestClient(create_app(settings))
    assert client.get(f"{BASE}/latest", headers=bearer(OP)).json()["notes"] == "from cli"
