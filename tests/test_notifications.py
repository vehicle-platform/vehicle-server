"""D-123 rider notifications: rules, generator, scope, read state, ingest hook, CLI."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vehicle_server import cli, notifications
from vehicle_server.accounts import AccountStore
from vehicle_server.api import create_app
from vehicle_server.auth import parse_device_entries
from vehicle_server.config import Settings

from .make_demo_session import build

OP = "op-token-0123456789"
TOK_A = "tok-device-a-0123456789"
TOK_B = "tok-device-b-0123456789"
TOK_C = "tok-device-c-0123456789"
PW = "correct horse battery"
SENTENCE_EN = "You rode 11.0 km in about 18 min 36 s. You stopped 3 times and idled 2 min 18 s."
SENTENCE_TR = "11,0 km sürdün, yaklaşık 18 dk 36 sn. 3 kez durdun, rölantide 2 dk 18 sn geçti."


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def demo_zips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    root = tmp_path_factory.mktemp("demo")
    return {
        "d1": build(root, True, date(2026, 1, 1)).read_bytes(),
        "d2": build(root, True, date(2026, 1, 2)).read_bytes(),
    }


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    entries, readers = parse_device_entries(f"dev-a = {TOK_A}\ndev-b = {TOK_B}\ndev-c = {TOK_C}\n")
    settings = Settings(
        data_dir=tmp_path / "data",
        api_token=OP,
        max_upload_mb=100,
        device_tokens=entries,
        reader_ids=readers,
    )
    store = AccountStore(settings.auth_db_path)
    v1, c1 = store.create_vehicle("Bike A", ("dev-a",))
    v2, c2 = store.create_vehicle("Bike B", ("dev-b",))
    client = TestClient(create_app(settings))

    def register(name: str, vid: str, code: str) -> str:
        resp = client.post(
            "/auth/register",
            json={"username": name, "password": PW, "vehicle_id": vid, "claim_code": code},
        )
        return str(resp.json()["token"])

    return {
        "client": client,
        "settings": settings,
        "store": store,
        "v1": v1,
        "v2": v2,
        "alice": register("alice", v1, c1),
        "bob": register("bob", v2, c2),
    }


def upload(env: dict[str, Any], blob: bytes, token: str = TOK_A):
    return env["client"].post(
        "/sessions", headers=_bearer(token), files={"archive": ("s.zip", blob)}
    )


def fetch(env: dict[str, Any], token: str, **params: Any) -> dict[str, Any]:
    resp = env["client"].get("/notifications", headers=_bearer(token), params=params)
    assert resp.status_code == 200, resp.text
    return resp.json()


# ---------------------------------------------------------------- rules (pure)


def test_ride_summary_draft_and_empty():
    draft = notifications.ride_summary_draft("S1", {"ride_distance": 11.0333, "ride_time": 1115.83})
    assert draft is not None and draft.title == "Ride summary" and draft.severity == "info"
    assert draft.body == "You rode 11.0 km in about 18 min 36 s."
    assert draft.template_key == "ride_summary"
    assert draft.template_params == {"ride_distance": 11.0333, "ride_time": 1115.83}
    draft_tr = notifications.ride_summary_draft(
        "S1", {"ride_distance": 11.0333, "ride_time": 1115.83}, locale="tr"
    )
    assert draft_tr is not None and draft_tr.title == "Sürüş özeti"
    assert draft_tr.body == "11,0 km sürdün, yaklaşık 18 dk 36 sn."
    assert notifications.ride_summary_draft("S1", {}) is None


def _block(missing: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "records": {
            "R": {
                "signals": {
                    name: {"status": "missing_inputs", "missing": inputs}
                    for name, inputs in missing.items()
                }
            }
        }
    }


def test_data_quality_rules():
    ok = {"status": "ok", "loss": {"loss_percent": 0.0}}
    assert notifications.data_quality_draft("S", ok, _block({})) is None
    block = _block(
        {
            "a": ["did.ENGINE_LOAD", "did.ENGINE_FUEL_RATE"],
            "b": ["did.ENGINE_OIL_TEMP", "sensor.gps_ground_speed"],
            "c": ["derived.ride_fuel_used"],
        }
    )
    draft = notifications.data_quality_draft("S", ok, block)
    assert draft is not None and draft.title == "Missing data" and draft.severity == "info"
    assert draft.body == (
        "Missing data in this ride: Engine load, Fuel rate, Oil temperature and more."
    )
    tr_title, tr_body = notifications.render_notification(
        draft.template_key, draft.template_params, draft.title, draft.body, "tr"
    )
    assert tr_title == "Eksik veri"
    assert tr_body == (
        "Bu sürüşte şu veriler eksik: Motor yükü, Yakıt debisi, Yağ sıcaklığı ve diğerleri."
    )
    fail = notifications.data_quality_draft(
        "S", {"status": "fail", "loss": {"loss_percent": 12.5}}, None
    )
    assert fail is not None and fail.severity == "warning"
    assert fail.title == "Data quality issue" and "12.5% data loss" in fail.body
    fail_tr_title, fail_tr_body = notifications.render_notification(
        fail.template_key, fail.template_params, fail.title, fail.body, "tr"
    )
    assert fail_tr_title == "Veri kalitesi sorunu" and "veri kaybı %12,5" in fail_tr_body
    warn = notifications.data_quality_draft("S", {"status": "warn"}, None)
    assert warn is not None and warn.severity == "info"


def test_outlook_rules():
    assert notifications.outlook_draft([]) is None
    rides = [({"ride_warmup_time": 60.0}, "ok"), ({"ride_warmup_time": 120.0}, "ok"), ({}, "ok")]
    draft = notifications.outlook_draft(rides)
    assert draft is not None and draft.kind == "outlook"
    assert "last 3 rides" in draft.body and "about 1 min 30 s" in draft.body
    assert "no issues" in draft.body
    tr_title, tr_body = notifications.render_notification(
        draft.template_key, draft.template_params, draft.title, draft.body, "tr"
    )
    assert tr_title == "Bir sonraki sürüş"
    assert "Son 3 sürüşe göre" in tr_body and "yaklaşık 1 dk 30 sn içinde ısınıyor" in tr_body
    assert "sorunsuzdu" in tr_body
    bad = notifications.outlook_draft([({}, "fail")])
    assert bad is not None and "could not be calculated" in bad.body and "had issues" in bad.body
    _, bad_tr = notifications.render_notification(
        bad.template_key, bad.template_params, bad.title, bad.body, "tr"
    )
    assert "hesaplanamadı" in bad_tr and "sorun vardı" in bad_tr


# ---------------------------------------------------------------- generator + API


def test_upload_generates_the_three_kinds(env, demo_zips):
    assert upload(env, demo_zips["d1"]).status_code == 201
    body = fetch(env, env["alice"])
    items = body["notifications"]
    assert [i["kind"] for i in items] == ["ride_summary", "data_quality", "outlook"]
    assert [i["id"] for i in items] == sorted(i["id"] for i in items)
    assert body["latest_id"] == items[-1]["id"]
    summary, quality, outlook = items
    assert summary["body"] == SENTENCE_EN and summary["title"] == "Ride summary"
    assert summary["session_id"] and quality["session_id"] == summary["session_id"]
    assert summary["vehicle_id"] == env["v1"] and summary["severity"] == "info"
    assert summary["fault_id"] is None and summary["read"] is False
    assert summary["created_utc"].endswith("Z")
    assert quality["title"] == "Missing data" and quality["body"].startswith("Missing data in this")
    assert outlook["session_id"] is None and outlook["body"].startswith("Notes for your next ride")
    assert "about 57 s" in outlook["body"]
    assert set(summary) == {
        "id", "vehicle_id", "kind", "severity", "title", "body",
        "session_id", "fault_id", "rule_id", "created_utc", "read",
    }  # fmt: skip

    body_tr = fetch(env, env["alice"], locale="tr")
    sum_tr, qual_tr, out_tr = body_tr["notifications"]
    assert sum_tr["body"] == SENTENCE_TR and sum_tr["title"] == "Sürüş özeti"
    assert qual_tr["title"] == "Eksik veri" and qual_tr["body"].startswith("Bu sürüşte şu veriler")
    assert out_tr["title"] == "Bir sonraki sürüş"
    assert out_tr["body"].startswith("Son 1 sürüşe göre")
    assert "yaklaşık 57 sn içinde ısınıyor" in out_tr["body"]


def test_legacy_rows_migrate_and_keep_stored_text(env):
    import sqlite3

    db = env["settings"].notifications_db_path
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE notifications (id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT, "
        "session_id TEXT, kind TEXT NOT NULL, fault_id TEXT, severity TEXT NOT NULL, "
        "title TEXT NOT NULL, body TEXT NOT NULL, created_utc TEXT NOT NULL, "
        "dedupe_key TEXT NOT NULL UNIQUE);"
        "INSERT INTO notifications (device_id, kind, severity, title, body, created_utc, "
        "dedupe_key) VALUES ('dev-a', 'ride_summary', 'info', 'Legacy title', 'Legacy body', "
        "'2026-01-01T00:00:00Z', 'legacy-1');"
    )
    conn.commit()
    conn.close()
    for loc in ("en", "tr"):
        items = fetch(env, env["alice"], locale=loc)["notifications"]
        assert len(items) == 1
        assert items[0]["title"] == "Legacy title" and items[0]["body"] == "Legacy body"
    resp = env["client"].get(
        "/notifications", headers=_bearer(env["alice"]), params={"locale": "de"}
    )
    assert resp.status_code == 422


def test_paging_since_id_and_limit(env, demo_zips):
    upload(env, demo_zips["d1"])
    first = fetch(env, env["alice"], limit=2)
    assert (
        len(first["notifications"]) == 2 and first["latest_id"] == first["notifications"][-1]["id"]
    )
    rest = fetch(env, env["alice"], since_id=first["latest_id"])
    assert len(rest["notifications"]) == 1
    empty = fetch(env, env["alice"], since_id=rest["latest_id"])
    assert empty == {"notifications": [], "latest_id": rest["latest_id"]}
    for bad in ({"limit": 0}, {"limit": 101}, {"since_id": -1}, {"limit": "x"}):
        resp = env["client"].get("/notifications", headers=_bearer(env["alice"]), params=bad)
        assert resp.status_code == 422


def test_scope_isolation(env, demo_zips):
    upload(env, demo_zips["d1"], TOK_A)
    assert len(fetch(env, env["alice"])["notifications"]) == 3
    assert fetch(env, env["bob"])["notifications"] == []
    assert len(fetch(env, OP)["notifications"]) == 3
    assert len(fetch(env, TOK_A)["notifications"]) == 3
    assert fetch(env, TOK_B)["notifications"] == []
    assert fetch(env, TOK_C)["notifications"] == []  # unbound, nothing of its own
    upload(env, demo_zips["d2"], TOK_B)
    bob = fetch(env, env["bob"])["notifications"]
    assert bob and all(n["vehicle_id"] == env["v2"] for n in bob)
    assert len(fetch(env, OP)["notifications"]) == 3 + len(bob)


def test_unbound_device_sees_only_its_own_and_vehicle_is_null(env, demo_zips):
    upload(env, demo_zips["d1"], TOK_C)
    own = fetch(env, TOK_C)["notifications"]
    assert len(own) == 3 and all(n["vehicle_id"] is None for n in own)
    assert fetch(env, env["alice"])["notifications"] == []


def test_device_token_sees_the_whole_vehicle(env, demo_zips):
    env["store"].bind_device(env["v1"], "dev-c")
    upload(env, demo_zips["d1"], TOK_C)
    assert len(fetch(env, TOK_A)["notifications"]) == 3  # same vehicle as dev-c
    assert len(fetch(env, env["alice"])["notifications"]) == 3


def test_binding_later_moves_existing_notifications_to_the_vehicle(env, demo_zips):
    upload(env, demo_zips["d1"], TOK_C)
    assert fetch(env, env["alice"])["notifications"] == []
    env["store"].bind_device(env["v1"], "dev-c")
    items = fetch(env, env["alice"])["notifications"]
    assert len(items) == 3 and items[0]["vehicle_id"] == env["v1"]


def test_read_state_is_per_principal(env, demo_zips):
    upload(env, demo_zips["d1"])
    client = env["client"]
    first = fetch(env, env["alice"])["notifications"][0]["id"]
    assert (
        client.post(f"/notifications/{first}/read", headers=_bearer(env["alice"])).status_code
        == 204
    )
    assert (
        client.post(f"/notifications/{first}/read", headers=_bearer(env["alice"])).status_code
        == 204
    )
    reads = {n["id"]: n["read"] for n in fetch(env, env["alice"])["notifications"]}
    assert reads[first] is True and list(reads.values()).count(False) == 2
    assert {n["id"]: n["read"] for n in fetch(env, OP)["notifications"]}[first] is False
    assert client.post("/notifications/read-all", headers=_bearer(env["alice"])).status_code == 204
    assert all(n["read"] for n in fetch(env, env["alice"])["notifications"])
    assert not any(n["read"] for n in fetch(env, OP)["notifications"])
    assert not any(n["read"] for n in fetch(env, TOK_A)["notifications"])


def test_read_outside_scope_is_404(env, demo_zips):
    upload(env, demo_zips["d1"])
    nid = fetch(env, env["alice"])["notifications"][0]["id"]
    client = env["client"]
    assert client.post(f"/notifications/{nid}/read", headers=_bearer(env["bob"])).status_code == 404
    assert client.post(f"/notifications/{nid}/read", headers=_bearer(TOK_B)).status_code == 404
    assert (
        client.post("/notifications/99999/read", headers=_bearer(env["alice"])).status_code == 404
    )
    assert client.post("/notifications/0/read", headers=_bearer(env["alice"])).status_code == 404
    assert client.post("/notifications/x/read", headers=_bearer(env["alice"])).status_code == 422
    # bob's read-all must not touch alice's notification
    client.post("/notifications/read-all", headers=_bearer(env["bob"]))
    assert fetch(env, env["alice"])["notifications"][0]["read"] is False


def test_empty_server_lists_nothing(env):
    assert fetch(env, env["alice"]) == {"notifications": [], "latest_id": 0}
    assert env["client"].post("/notifications/read-all", headers=_bearer(OP)).status_code == 204
    assert env["client"].post("/notifications/1/read", headers=_bearer(OP)).status_code == 404


def test_reupload_is_idempotent(env, demo_zips):
    assert upload(env, demo_zips["d1"]).status_code == 201
    before = fetch(env, OP)["notifications"]
    assert upload(env, demo_zips["d1"]).status_code == 200
    assert fetch(env, OP)["notifications"] == before
    settings = env["settings"]
    sid = before[0]["session_id"]
    notifications.generate_for_session(settings, sid)
    notifications.generate_for_session(settings, sid)
    assert fetch(env, OP)["notifications"] == before  # same ids, read flags, timestamps


def test_outlook_is_replaced_by_the_next_ride_and_stays_single(env, demo_zips):
    upload(env, demo_zips["d1"])
    first = [n for n in fetch(env, env["alice"])["notifications"] if n["kind"] == "outlook"]
    client = env["client"]
    client.post(f"/notifications/{first[0]['id']}/read", headers=_bearer(env["alice"]))
    upload(env, demo_zips["d2"])
    items = fetch(env, env["alice"])["notifications"]
    outlooks = [n for n in items if n["kind"] == "outlook"]
    assert len(outlooks) == 1 and outlooks[0]["id"] != first[0]["id"]
    assert "last 2 rides" in outlooks[0]["body"] and outlooks[0]["read"] is False
    outlooks_tr = [
        n for n in fetch(env, env["alice"], locale="tr")["notifications"] if n["kind"] == "outlook"
    ]
    assert outlooks_tr[0]["body"].startswith("Son 2 sürüşe göre")
    assert [n["kind"] for n in items].count("ride_summary") == 2


def test_generator_failure_never_fails_the_ingest(env, demo_zips, monkeypatch, caplog):
    def boom(*_a: Any, **_k: Any) -> int:
        raise RuntimeError("boom")

    monkeypatch.setattr(notifications, "generate_for_session", boom)
    resp = upload(env, demo_zips["d1"])
    assert resp.status_code == 201
    assert resp.json()["notifications"]["error"].startswith("RuntimeError")
    sid = resp.json()["session_id"]
    stored = json.loads((env["settings"].sessions_dir / sid / "report.json").read_text())
    assert "RuntimeError" in stored["notifications"]["error"]
    assert fetch(env, OP)["notifications"] == []


def test_generate_for_unknown_session_raises(env):
    with pytest.raises(FileNotFoundError):
        notifications.generate_for_session(env["settings"], "20260101-000000-abcd")


def test_rebuild_removes_notifications_that_no_longer_apply(env, demo_zips):
    upload(env, demo_zips["d1"])
    settings = env["settings"]
    sid = fetch(env, OP)["notifications"][0]["session_id"]
    path = settings.sessions_dir / sid / "report.json"
    report = json.loads(path.read_text())
    report["derived_summary"] = {"error": "gone"}
    path.write_text(json.dumps(report))
    notifications.generate_for_session(settings, sid)
    kinds = [n["kind"] for n in fetch(env, OP)["notifications"]]
    assert "ride_summary" not in kinds and "outlook" in kinds


# ---------------------------------------------------------------- CLI


def _cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]) -> int:
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    return int(exc.value.code or 0)


def test_cli_import_with_device_id_feeds_accounts_and_notifications(
    monkeypatch, tmp_path, capsys, demo_zips
):
    zip_path = tmp_path / "demo.zip"
    zip_path.write_bytes(demo_zips["d1"])
    assert (
        _cli(monkeypatch, tmp_path, ["vehicle", "add", "--name", "Demo", "--device", "demo-bike"])
        == 0
    )
    out = capsys.readouterr().out
    vid = out.split("vehicle_id: ")[1].split()[0]
    code = out.split("claim code: ")[1].split()[0]
    assert _cli(monkeypatch, tmp_path, ["import", str(zip_path), "--device-id", "demo-bike"]) == 0
    capsys.readouterr()

    settings = Settings(data_dir=tmp_path / "data", api_token=OP, max_upload_mb=100)
    client = TestClient(create_app(settings))
    token = client.post(
        "/auth/register",
        json={"username": "demo", "password": PW, "vehicle_id": vid, "claim_code": code},
    ).json()["token"]
    sessions = client.get("/sessions", headers=_bearer(token)).json()
    assert len(sessions) == 1 and sessions[0]["device_id"] == "demo-bike"
    report = client.get(
        f"/sessions/{sessions[0]['session_id']}/report", headers=_bearer(token)
    ).json()
    assert report["device_id"] == "demo-bike"
    items = client.get("/notifications", headers=_bearer(token)).json()["notifications"]
    assert [i["kind"] for i in items] == ["ride_summary", "data_quality", "outlook"]
    assert items[0]["vehicle_id"] == vid


def test_cli_import_without_device_id_stays_invisible_to_users(monkeypatch, tmp_path, demo_zips):
    zip_path = tmp_path / "demo.zip"
    zip_path.write_bytes(demo_zips["d1"])
    assert _cli(monkeypatch, tmp_path, ["import", str(zip_path)]) == 0
    settings = Settings(data_dir=tmp_path / "data", api_token=OP, max_upload_mb=100)
    client = TestClient(create_app(settings))
    assert len(client.get("/notifications", headers=_bearer(OP)).json()["notifications"]) == 3


@pytest.mark.parametrize("bad", ["bad id", "-x", "a" * 70, "operator", "a/b"])
def test_cli_import_rejects_a_bad_device_id(monkeypatch, tmp_path, bad):
    assert _cli(monkeypatch, tmp_path, ["import", str(tmp_path), "--device-id", bad]) == 2


def test_cli_notify_rebuild(monkeypatch, tmp_path, capsys, demo_zips):
    zip_path = tmp_path / "demo.zip"
    zip_path.write_bytes(demo_zips["d1"])
    _cli(monkeypatch, tmp_path, ["import", str(zip_path), "--device-id", "dev-a"])
    capsys.readouterr()
    assert _cli(monkeypatch, tmp_path, ["notify", "rebuild", "--all"]) == 0
    assert "notifications=3" in capsys.readouterr().out
    sid = capsys.readouterr().out
    assert _cli(monkeypatch, tmp_path, ["notify", "rebuild", "20260101-000000-abcd"]) == 1
    with pytest.raises(SystemExit) as exc:
        cli.main(["notify", "rebuild"])
    assert exc.value.code == 2
    assert sid == ""
