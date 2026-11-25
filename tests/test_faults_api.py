"""Read-only fault catalog API: GET /faults and /faults/{id} (D-084)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from vehicle_server import faults
from vehicle_server.api import create_app
from vehicle_server.config import Settings
from vehicle_server.defs import vehicle_defs

gen = vehicle_defs.faults

AUTH = {"Authorization": "Bearer test-token"}
APPLIED = [gen.FAULTS[i] for i in gen.APPLIES_CL250]
SHOWN = [e for e in APPLIED if e["displayable"]]
HIDDEN = [e for e in APPLIED if not e["displayable"]]


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))


def test_default_lists_only_displayable(client: TestClient) -> None:
    body = client.get("/faults", headers=AUTH).json()
    assert body["vehicle"] == "cl250"
    assert body["defs_version"]
    assert len(body["entries"]) == len(SHOWN)
    assert all(e["displayable"] for e in body["entries"])
    assert body["entries"] == [faults.serialize(e) for e in SHOWN]


def test_include_unconfirmed(client: TestClient) -> None:
    body = client.get("/faults?include_unconfirmed=true", headers=AUTH).json()
    assert len(body["entries"]) == len(APPLIED)
    assert any(not e["displayable"] for e in body["entries"]) == bool(HIDDEN)


def test_subsystem_filter(client: TestClient) -> None:
    sub = APPLIED[0]["subsystem"]
    body = client.get(f"/faults?subsystem={sub}&include_unconfirmed=true", headers=AUTH).json()
    assert body["entries"] == [faults.serialize(e) for e in APPLIED if e["subsystem"] == sub]


def test_bad_subsystem_422(client: TestClient) -> None:
    assert client.get("/faults?subsystem=nope", headers=AUTH).status_code == 422


def test_single_entry_ok(client: TestClient) -> None:
    entry = SHOWN[0]
    r = client.get(f"/faults/{entry['id']}", headers=AUTH)
    assert r.status_code == 200
    assert r.json()["entry"] == faults.serialize(entry)


def test_single_unknown_404(client: TestClient) -> None:
    assert client.get("/faults/NOPE-999", headers=AUTH).status_code == 404


def test_single_unconfirmed(client: TestClient) -> None:
    if not HIDDEN:
        pytest.skip("no unconfirmed entries in the defs")
    fid = HIDDEN[0]["id"]
    r = client.get(f"/faults/{fid}", headers=AUTH)
    assert r.status_code == 404
    assert "unconfirmed" in r.json()["detail"]
    r = client.get(f"/faults/{fid}?include_unconfirmed=true", headers=AUTH)
    assert r.status_code == 200
    assert r.json()["entry"]["id"] == fid


def test_auth_required(client: TestClient) -> None:
    assert client.get("/faults").status_code == 401
    assert client.get(f"/faults/{SHOWN[0]['id']}").status_code == 401
    bad = {"Authorization": "Bearer wrong"}
    assert client.get("/faults", headers=bad).status_code == 401


def test_complaints_served(client: TestClient) -> None:
    body = client.get("/faults?include_unconfirmed=true", headers=AUTH).json()
    by_id = {e["id"]: e for e in body["entries"]}
    for fid in gen.APPLIES_CL250:
        entry = by_id[fid]
        assert entry["complaints"] == list(gen.FAULTS[fid]["complaints"])
        for locale, phrases in entry["complaints_i18n"].items():
            assert phrases == list(gen.COMPLAINTS_I18N[locale][fid])
    assert any(e["complaints"] for e in body["entries"])
    assert any("tr" in e["complaints_i18n"] for e in body["entries"])


def test_engine_mechanical_empty_symptoms_and_needs(client: TestClient) -> None:
    body = client.get("/faults?subsystem=engine_mechanical&include_unconfirmed=true", headers=AUTH)
    assert body.status_code == 200
    entries = body.json()["entries"]
    assert entries
    assert all(e["symptoms"] == [] and e["needs"] == [] for e in entries)
    assert all(e["detectable_now"] is False for e in entries)
    assert all(e["complaints"] for e in entries)
