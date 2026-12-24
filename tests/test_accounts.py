"""D-122 user accounts: store, HTTP contract, scope isolation, limits, CLI."""

from __future__ import annotations

import json
import sqlite3
import stat
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vehicle_server import accounts, cli, stream
from vehicle_server.accounts import AccountStore
from vehicle_server.api import create_app
from vehicle_server.auth import parse_device_entries
from vehicle_server.config import Settings

from .conftest import zip_fixture

OP = "op-token-0123456789"
TOK_A = "tok-device-a-0123456789"
TOK_B = "tok-device-b-0123456789"
PW = "correct horse battery"


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _settings(tmp_path: Path, **kw: Any) -> Settings:
    entries, readers = parse_device_entries(f"dev-a = {TOK_A}\ndev-b = {TOK_B}\n")
    return Settings(
        data_dir=tmp_path / "data",
        api_token=OP,
        max_upload_mb=100,
        device_tokens=entries,
        reader_ids=readers,
        **kw,
    )


@pytest.fixture
def store(tmp_path: Path) -> AccountStore:
    return AccountStore(tmp_path / "data" / "auth.sqlite")


@pytest.fixture
def world(tmp_path: Path, store: AccountStore) -> dict[str, Any]:
    """Two vehicles (dev-a / dev-b) with claim codes; a client; sessions are not uploaded."""
    v1, c1 = store.create_vehicle("Honda A", ("dev-a",))
    v2, c2 = store.create_vehicle("Honda B", ("dev-b",))
    app = create_app(_settings(tmp_path))
    return {"client": TestClient(app), "v1": v1, "c1": c1, "v2": v2, "c2": c2, "app": app}


def register(client: TestClient, username: str, vehicle_id: str, code: str, pw: str = PW):
    return client.post(
        "/auth/register",
        json={"username": username, "password": pw, "vehicle_id": vehicle_id, "claim_code": code},
    )


def login(client: TestClient, username: str, pw: str = PW):
    return client.post("/auth/login", json={"username": username, "password": pw})


# ---------------------------------------------------------------- helpers / hashing


def test_password_hash_roundtrip_and_salt():
    h1, h2 = accounts.hash_password(PW), accounts.hash_password(PW)
    assert h1 != h2 and h1.startswith("scrypt$16384$8$1$")
    assert accounts.verify_password(PW, h1)
    assert not accounts.verify_password(PW + "x", h1)
    assert not accounts.verify_password(PW, "garbage")
    assert not accounts.verify_password(PW, "md5$1$1$1$00$00")


def test_claim_code_format_and_normalization():
    code = accounts.generate_claim_code()
    groups = code.split("-")
    assert len(groups) == 4 and all(len(g) == 4 for g in groups)
    assert set(code.replace("-", "")) <= set(accounts.CLAIM_ALPHABET)
    assert not set("ILO01") & set(accounts.CLAIM_ALPHABET)
    assert accounts.normalize_claim_code(" ab-cd 12 ") == "ABCD12"


def test_vehicle_id_shape(store: AccountStore):
    vid, _ = store.create_vehicle("x")
    assert len(vid) == 16 and vid.startswith("veh-") and int(vid[4:], 16) >= 0


# ---------------------------------------------------------------- store


def test_file_is_created_0600_and_secrets_are_hashed(store: AccountStore, tmp_path: Path):
    vid, code = store.create_vehicle("Bike", ("dev-a",))
    session = store.register("alice", PW, vid, code)
    mode = stat.S_IMODE(store.path.stat().st_mode)
    assert mode == 0o600
    raw = store.path.read_bytes()
    for secret in (session.token, code, code.replace("-", ""), PW):
        assert secret.encode() not in raw


def test_read_paths_never_create_the_file(tmp_path: Path):
    store = AccountStore(tmp_path / "nowhere" / "auth.sqlite")
    assert store.user_from_token("abc") is None
    assert store.login("alice", PW) is None
    assert not store.has_users() and store.list_users() == [] and store.list_vehicles() == []
    assert not store.path.parent.exists()


def test_claim_code_single_use_and_expiry(store: AccountStore):
    vid, code = store.create_vehicle("Bike")
    store.register("alice", PW, vid, code.lower().replace("-", " "))  # typing tolerance
    with pytest.raises(accounts.InvalidClaimError):
        store.register("bob", PW, vid, code)  # used
    code2 = store.new_claim_code(vid)
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE claim_codes SET expires_utc = '2000-01-01T00:00:00Z'")
    with pytest.raises(accounts.InvalidClaimError):
        store.register("bob", PW, vid, code2)  # expired
    with pytest.raises(accounts.InvalidClaimError):
        store.register("bob", PW, "veh-000000000000", code2)  # unknown vehicle


def test_new_claim_code_replaces_the_old_one(store: AccountStore):
    vid, old = store.create_vehicle("Bike")
    new = store.new_claim_code(vid)
    with pytest.raises(accounts.InvalidClaimError):
        store.register("alice", PW, vid, old)
    store.register("alice", PW, vid, new)


def test_taken_username_keeps_the_code_usable(store: AccountStore):
    v1, c1 = store.create_vehicle("A")
    v2, c2 = store.create_vehicle("B")
    store.register("alice", PW, v1, c1)
    with pytest.raises(accounts.UsernameTakenError):
        store.register("alice", PW, v2, c2)
    store.register("bob", PW, v2, c2)


def test_device_is_bound_to_one_vehicle(store: AccountStore):
    v1, _ = store.create_vehicle("A", ("dev-a",))
    v2, _ = store.create_vehicle("B")
    with pytest.raises(accounts.DeviceBoundError):
        store.bind_device(v2, "dev-a")
    with pytest.raises(accounts.DeviceBoundError):
        store.create_vehicle("C", ("dev-a",))
    store.bind_device(v1, "dev-a")  # idempotent
    with pytest.raises(accounts.AccountError):
        store.bind_device(v1, "bad id!")
    with pytest.raises(accounts.UnknownVehicleError):
        store.bind_device("veh-nope", "dev-z")
    with pytest.raises(accounts.AccountError):
        store.create_vehicle(" ")
    assert store.vehicle_of_device("dev-a") == v1
    assert store.vehicle_of_device("dev-q") is None


def test_token_expiry_sliding_refresh_and_revoke(store: AccountStore):
    vid, code = store.create_vehicle("Bike")
    session = store.register("alice", PW, vid, code)
    assert store.user_from_token(session.token) == "alice"

    def expires() -> str:
        with sqlite3.connect(store.path) as conn:
            return str(conn.execute("SELECT expires_utc FROM user_tokens").fetchone()[0])

    first = expires()
    store.user_from_token(session.token)
    assert expires() == first  # no write inside the hour
    old = (datetime.now(UTC) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE user_tokens SET refreshed_utc = ?", (old,))
    future = (datetime.now(UTC) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE user_tokens SET expires_utc = ?", (future,))
    assert store.user_from_token(session.token) == "alice"
    assert expires() > future  # slid forward to now + 30 days

    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE user_tokens SET expires_utc = '2000-01-01T00:00:00Z'")
    assert store.user_from_token(session.token) is None  # expired


def test_revoked_and_disabled_tokens_fail(store: AccountStore):
    vid, code = store.create_vehicle("Bike")
    session = store.register("alice", PW, vid, code)
    assert store.revoke_token(session.token) and not store.revoke_token(session.token)
    assert store.user_from_token(session.token) is None
    again = store.login("alice", PW)
    assert again is not None and store.user_from_token(again.token) == "alice"
    store.set_disabled("alice", True)
    assert store.user_from_token(again.token) is None
    assert store.login("alice", PW) is None
    store.set_disabled("alice", False)
    assert store.login("alice", PW) is not None
    with pytest.raises(accounts.UnknownUserError):
        store.set_disabled("ghost", True)


def test_reset_password_revokes_sessions(store: AccountStore):
    vid, code = store.create_vehicle("Bike")
    session = store.register("alice", PW, vid, code)
    store.set_password("alice", "another long password")
    assert store.user_from_token(session.token) is None
    assert store.login("alice", PW) is None
    assert store.login("alice", "another long password") is not None


def test_active_tokens_are_capped(store: AccountStore):
    vid, code = store.create_vehicle("Bike")
    first = store.register("alice", PW, vid, code)
    last = first
    for _ in range(accounts.MAX_ACTIVE_TOKENS + 3):
        nxt = store.login("alice", PW)
        assert nxt is not None
        last = nxt
    assert store.user_from_token(first.token) is None
    assert store.user_from_token(last.token) == "alice"
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM user_tokens").fetchone()[0] <= (
            accounts.MAX_ACTIVE_TOKENS
        )


def test_user_and_vehicle_listings_and_devices(store: AccountStore):
    v1, c1 = store.create_vehicle("A", ("dev-a", "dev-a2"))
    store.create_vehicle("B")
    store.register("alice", PW, v1, c1)
    assert store.devices_of("alice") == {"dev-a", "dev-a2"}
    assert store.devices_of("nobody") == frozenset()
    assert store.vehicle_ids_of("alice") == {v1}
    infos = {v.vehicle_id: v for v in store.list_vehicles()}
    assert infos[v1].devices == ("dev-a", "dev-a2") and infos[v1].owners == 1
    (user,) = store.list_users()
    assert (user.username, user.disabled, user.vehicles) == ("alice", False, 1)


# ---------------------------------------------------------------- HTTP contract


def test_register_contract(world):
    client = world["client"]
    resp = register(client, "Alice.R", world["v1"], world["c1"])
    assert resp.status_code == 201
    body = resp.json()
    assert set(body) == {"token", "expires_utc", "user", "vehicles"}
    assert body["user"] == {"username": "alice.r"}
    assert body["vehicles"] == [{"vehicle_id": world["v1"], "name": "Honda A"}]
    assert len(body["token"]) >= 43 and body["expires_utc"].endswith("Z")
    me = client.get("/auth/me", headers=_bearer(body["token"]))
    assert me.status_code == 200 and me.json() == {
        "user": {"username": "alice.r"},
        "vehicles": body["vehicles"],
    }


def test_register_conflict_and_generic_403(world):
    client = world["client"]
    assert register(client, "alice", world["v1"], world["c1"]).status_code == 201
    taken = register(client, "ALICE", world["v2"], world["c2"])
    assert taken.status_code == 409 and taken.json() == {"detail": "username taken"}
    generic = {"detail": "invalid vehicle or code"}
    for vid, code in (
        (world["v1"], world["c1"]),  # used
        (world["v2"], "WRONG-CODE-0000-0000"),
        ("veh-000000000000", world["c2"]),
        ("", "x"),
    ):
        resp = register(client, "carol", vid, code)
        assert resp.status_code in (403, 422)
        if resp.status_code == 403:
            assert resp.json() == generic
    # an anonymous caller without a valid code cannot learn that "alice" exists
    probe = register(client, "alice", world["v2"], "WRONG-CODE-0000-0000")
    assert probe.status_code == 403 and probe.json() == generic


@pytest.mark.parametrize(
    "username, password",
    [
        ("ab", PW),
        ("a" * 33, PW),
        ("bad name", PW),
        ("ünicode", PW),
        ("ok.name", "short"),
        ("ok.name", "x" * 129),
    ],
)
def test_register_validation_is_422(world, username, password):
    resp = register(world["client"], username, world["v1"], world["c1"], password)
    assert resp.status_code == 422
    # the code was not burnt by a malformed request
    assert register(world["client"], "fine.name", world["v1"], world["c1"]).status_code == 201


def test_login_contract_and_generic_401(world):
    client = world["client"]
    register(client, "alice", world["v1"], world["c1"])
    ok = login(client, "Alice")
    assert ok.status_code == 200
    assert set(ok.json()) == {"token", "expires_utc", "user", "vehicles"}
    generic = {"detail": "invalid username or password"}
    for username, pw in (("alice", "wrong password!!"), ("nobody", PW), ("", PW)):
        resp = login(client, username, pw)
        assert resp.status_code == 401 and resp.json() == generic
    world["app"].state.accounts.set_disabled("alice", True)
    disabled = login(client, "alice")
    assert disabled.status_code == 401 and disabled.json() == generic


def test_login_runs_scrypt_for_unknown_users(world, monkeypatch):
    calls: list[str] = []
    real = accounts.verify_password

    def spy(password: str, stored: str) -> bool:
        calls.append(stored[:6])
        return real(password, stored)

    monkeypatch.setattr(accounts, "verify_password", spy)
    register(world["client"], "alice", world["v1"], world["c1"])
    login(world["client"], "nobody")
    login(world["client"], "alice", "wrong password!!")
    assert calls == ["scrypt", "scrypt"]


def test_login_without_any_accounts_file_is_401(tmp_path):
    client = TestClient(create_app(_settings(tmp_path)))
    assert login(client, "alice").status_code == 401
    assert not (tmp_path / "data" / "auth.sqlite").exists()


def test_logout_revokes_only_that_token(world):
    client = world["client"]
    register(client, "alice", world["v1"], world["c1"])
    t1 = login(client, "alice").json()["token"]
    t2 = login(client, "alice").json()["token"]
    assert client.post("/auth/logout", headers=_bearer(t1)).status_code == 204
    assert client.get("/auth/me", headers=_bearer(t1)).status_code == 401
    assert client.get("/auth/me", headers=_bearer(t2)).status_code == 200


def test_user_only_routes_refuse_operator_and_device_tokens(world):
    client = world["client"]
    for token in (OP, TOK_A):
        assert client.get("/auth/me", headers=_bearer(token)).status_code == 403
        assert client.get("/vehicles", headers=_bearer(token)).status_code == 403
        assert client.post("/auth/logout", headers=_bearer(token)).status_code == 403
        claim = client.post(
            "/vehicles/claim",
            headers=_bearer(token),
            json={"vehicle_id": world["v1"], "claim_code": world["c1"]},
        )
        assert claim.status_code == 403


def test_vehicles_and_claim(world):
    client = world["client"]
    tok = register(client, "alice", world["v1"], world["c1"]).json()["token"]
    h = _bearer(tok)
    assert [v["vehicle_id"] for v in client.get("/vehicles", headers=h).json()["vehicles"]] == [
        world["v1"]
    ]
    bad = client.post(
        "/vehicles/claim",
        headers=h,
        json={"vehicle_id": world["v2"], "claim_code": "AAAA-AAAA-AAAA-AAAA"},
    )
    assert bad.status_code == 403 and bad.json() == {"detail": "invalid vehicle or code"}
    good = client.post(
        "/vehicles/claim", headers=h, json={"vehicle_id": world["v2"], "claim_code": world["c2"]}
    )
    assert good.status_code == 200
    assert [v["vehicle_id"] for v in good.json()["vehicles"]] == [world["v1"], world["v2"]]
    again = client.post(
        "/vehicles/claim", headers=h, json={"vehicle_id": world["v2"], "claim_code": world["c2"]}
    )
    assert again.status_code == 403  # single use


def test_claim_code_expiry_over_http(world):
    client = world["client"]
    tok = register(client, "alice", world["v1"], world["c1"]).json()["token"]
    with sqlite3.connect(world["app"].state.accounts.path) as conn:
        conn.execute("UPDATE claim_codes SET expires_utc = '2000-01-01T00:00:00Z'")
    resp = client.post(
        "/vehicles/claim",
        headers=_bearer(tok),
        json={"vehicle_id": world["v2"], "claim_code": world["c2"]},
    )
    assert resp.status_code == 403


# ---------------------------------------------------------------- rate limits


def test_login_rate_limit_per_username(tmp_path, store):
    vid, code = store.create_vehicle("A")
    client = TestClient(create_app(_settings(tmp_path, auth_rate_per_min=3)))
    register(client, "alice", vid, code)  # not a login attempt
    codes = [login(client, "alice", "wrong password!!").status_code for _ in range(5)]
    assert codes == [401, 401, 401, 429, 429]
    limited = login(client, "alice")
    assert limited.status_code == 429 and int(limited.headers["Retry-After"]) >= 1
    assert limited.json() == {"detail": "too many attempts"}
    # another username is not affected by alice's window
    assert login(client, "bob").status_code == 401


def test_login_rate_limit_per_address(tmp_path):
    client = TestClient(create_app(_settings(tmp_path, auth_rate_per_min=1)))  # 4 per address
    codes = [login(client, f"user{i}").status_code for i in range(6)]
    assert codes[:4] == [401] * 4 and codes[4:] == [429, 429]


def test_register_and_claim_guesses_are_limited_per_vehicle(tmp_path, store):
    vid, _ = store.create_vehicle("A")
    client = TestClient(create_app(_settings(tmp_path, auth_rate_per_min=2)))  # 4 per vehicle
    codes = [
        register(client, f"user{i}", vid, f"AAAA-AAAA-AAAA-AAA{i}").status_code for i in range(6)
    ]
    assert codes[:4] == [403] * 4 and codes[4:] == [429, 429]


# ---------------------------------------------------------------- scope isolation


def _upload(client: TestClient, fixtures_dir: Path, tmp_path: Path, token: str, name: str):
    blob = zip_fixture(fixtures_dir / name, tmp_path / f"{name}.zip").read_bytes()
    return client.post("/sessions", headers=_bearer(token), files={"archive": ("s.zip", blob)})


@pytest.fixture
def scoped(world, fixtures_dir, tmp_path):
    client = world["client"]
    sid_a = _upload(client, fixtures_dir, tmp_path, TOK_A, "v4_session").json()["session_id"]
    sid_b = _upload(client, fixtures_dir, tmp_path, TOK_B, "v2_session").json()["session_id"]
    alice = register(client, "alice", world["v1"], world["c1"]).json()["token"]
    bob = register(client, "bob", world["v2"], world["c2"]).json()["token"]
    return {**world, "sid_a": sid_a, "sid_b": sid_b, "alice": alice, "bob": bob}


def test_listings_are_filtered_per_user(scoped):
    client = scoped["client"]
    for who, mine, theirs in (("alice", "sid_a", "sid_b"), ("bob", "sid_b", "sid_a")):
        sessions = client.get("/sessions", headers=_bearer(scoped[who])).json()
        assert [s["session_id"] for s in sessions] == [scoped[mine]]
        rides = client.get("/rides", headers=_bearer(scoped[who])).json()
        assert scoped[theirs] not in json.dumps(rides)


@pytest.mark.parametrize(
    "route",
    ["report", "series", "stats?signals=x", "track", "summary", "bringup?gate=B0"],
)
def test_foreign_session_is_404_like_unknown(scoped, route):
    client = scoped["client"]
    h = _bearer(scoped["bob"])
    foreign = client.get(f"/sessions/{scoped['sid_a']}/{route}", headers=h)
    unknown = client.get(f"/sessions/20260101-000000-abcd/{route}", headers=h)
    assert foreign.status_code == 404
    assert foreign.json()["detail"].split(":")[0] == unknown.json()["detail"].split(":")[0]


def test_owner_reads_own_session(scoped):
    client = scoped["client"]
    resp = client.get(f"/sessions/{scoped['sid_a']}/report", headers=_bearer(scoped["alice"]))
    assert resp.status_code == 200


def test_claiming_a_second_vehicle_widens_scope(scoped):
    client = scoped["client"]
    # bob claims vehicle 1 with a fresh code and then sees both sessions
    code = scoped["app"].state.accounts.new_claim_code(scoped["v1"])
    resp = client.post(
        "/vehicles/claim",
        headers=_bearer(scoped["bob"]),
        json={"vehicle_id": scoped["v1"], "claim_code": code},
    )
    assert resp.status_code == 200
    ids = {s["session_id"] for s in client.get("/sessions", headers=_bearer(scoped["bob"])).json()}
    assert ids == {scoped["sid_a"], scoped["sid_b"]}


def test_user_with_no_bound_device_sees_nothing(tmp_path, store, fixtures_dir):
    vid, code = store.create_vehicle("Bare")  # no device bound
    client = TestClient(create_app(_settings(tmp_path)))
    _upload(client, fixtures_dir, tmp_path, TOK_A, "v4_session")
    tok = register(client, "alice", vid, code).json()["token"]
    assert client.get("/sessions", headers=_bearer(tok)).json() == []


def test_user_cannot_upload_even_with_an_invalid_body(scoped):
    client = scoped["client"]
    h = _bearer(scoped["alice"])
    assert client.post("/sessions", headers=h, content=b"junk").status_code == 403
    assert (
        client.post("/sessions", headers=h, files={"archive": ("a.zip", b"x")}).status_code == 403
    )


def test_faults_catalog_is_readable_by_a_user(scoped):
    assert scoped["client"].get("/faults", headers=_bearer(scoped["alice"])).status_code == 200


def test_disabled_user_token_stops_working_at_once(scoped):
    scoped["app"].state.accounts.set_disabled("alice", True)
    resp = scoped["client"].get("/sessions", headers=_bearer(scoped["alice"]))
    assert resp.status_code == 401


def test_only_accounts_configured_server_is_not_open(tmp_path, store):
    """No operator/device token: the server is configured once an account exists."""
    bare = Settings(data_dir=tmp_path / "data", api_token=None, max_upload_mb=1)
    client = TestClient(create_app(bare))
    assert client.get("/sessions", headers=_bearer("x")).status_code == 503
    vid, code = store.create_vehicle("A", ("dev-a",))
    tok = register(client, "alice", vid, code).json()["token"]
    assert client.get("/sessions", headers=_bearer(tok)).status_code == 200
    assert client.get("/sessions", headers=_bearer("x")).status_code == 401


def test_tokens_and_passwords_are_never_logged(scoped, caplog):
    import logging

    with caplog.at_level(logging.DEBUG):
        login(scoped["client"], "alice", "wrong password!!")
        scoped["client"].get("/sessions", headers=_bearer(scoped["alice"]))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert scoped["alice"] not in text and "wrong password" not in text


# ---------------------------------------------------------------- live + chat


def test_ws_live_user_scope(scoped):
    client = scoped["client"]
    hub = scoped["app"].state.live_hub
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "hello", "token": scoped["alice"]}))
        assert json.loads(ws.receive_text())["type"] == "heartbeat"
        (sub,) = hub._subscribers
        assert sub.device_ids == frozenset({"dev-a"})
    assert sub.accepts(_batch("dev-a")) and not sub.accepts(_batch("dev-b"))
    assert not sub.accepts(_batch(None))


def test_ws_live_rejects_revoked_user_token(scoped):
    from starlette.websockets import WebSocketDisconnect

    client = scoped["client"]
    client.post("/auth/logout", headers=_bearer(scoped["alice"]))
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "hello", "token": scoped["alice"]}))
        ws.receive_text()


@pytest.mark.parametrize("how", ["logout", "disabled"])
def test_ws_live_closes_when_the_token_stops_being_valid(scoped, monkeypatch, how):
    from starlette.websockets import WebSocketDisconnect

    from vehicle_server import stream

    monkeypatch.setattr(stream, "HEARTBEAT_PERIOD_S", 0.05)
    client = scoped["client"]
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "hello", "token": scoped["alice"]}))
        for _ in range(3):  # a valid token keeps the socket open
            assert json.loads(ws.receive_text())["type"] == "heartbeat"
        if how == "logout":
            client.post("/auth/logout", headers=_bearer(scoped["alice"]))
        else:
            scoped["app"].state.accounts.set_disabled("alice", True)
        with pytest.raises(WebSocketDisconnect) as closed:
            for _ in range(20):
                ws.receive_text()
    assert closed.value.code == 1008


def test_ws_live_picks_up_a_vehicle_claimed_while_open(scoped, monkeypatch):
    from vehicle_server import stream

    monkeypatch.setattr(stream, "HEARTBEAT_PERIOD_S", 0.05)
    client = scoped["client"]
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "hello", "token": scoped["bob"]}))
        ws.receive_text()
        (sub,) = scoped["app"].state.live_hub._subscribers
        assert sub.device_ids == frozenset({"dev-b"})
        code = scoped["app"].state.accounts.new_claim_code(scoped["v1"])
        body = {"vehicle_id": scoped["v1"], "claim_code": code}
        assert client.post("/vehicles/claim", headers=_bearer(scoped["bob"]), json=body).is_success
        for _ in range(3):
            ws.receive_text()
        assert sub.device_ids == frozenset({"dev-a", "dev-b"})


@pytest.mark.parametrize("busy", [False, True])
def test_alert_stream_ends_when_the_user_logs_out(scoped, tmp_path, monkeypatch, busy):
    """`busy`: events keep coming, so the idle heartbeat never fires."""
    import asyncio
    from types import SimpleNamespace

    from vehicle_server import alerts_api

    app, accounts = scoped["app"], scoped["app"].state.accounts
    (route,) = alerts_api.build_router(lambda: "", _settings(tmp_path)).routes
    real = alerts_api.event_stream

    def spy(*args, **kwargs):
        return real(*args, heartbeat_s=0.02, **kwargs)

    monkeypatch.setattr(alerts_api, "event_stream", spy)

    async def connected() -> bool:
        return False

    async def scenario() -> int:
        request = SimpleNamespace(
            app=app,
            headers={"authorization": f"Bearer {scoped['alice']}"},
            state=SimpleNamespace(user_devices=accounts.devices_of("alice")),
            is_disconnected=connected,
        )
        response = await route.endpoint(request, caller="user:alice", locale="en")
        service = app.state.alert_service
        (sub,) = service._subscribers
        frames = response.body_iterator
        for _ in range(3):
            assert await anext(frames) == alerts_api.HEARTBEAT_FRAME
        accounts.revoke_token(scoped["alice"])
        if busy:
            await asyncio.sleep(0.03)
            sub.queue.put_nowait({"event": "alert"})
        rest = [f async for f in frames]
        assert service.subscriber_count == 0
        return len(rest)

    assert asyncio.run(asyncio.wait_for(scenario(), 5)) == 0


def _batch(device_id: str | None):
    from vehicle_server.schemas.stream import StreamBatchDto

    return StreamBatchDto(timestamp_us=1, device_id=device_id)


def test_chat_passes_the_user_token_to_the_tool_runner(tmp_path, store):
    from vehicle_server.chat.service import ChatService

    from .test_chat import FakeLlm, FakeRunner

    vid, code = store.create_vehicle("A", ("dev-a",))
    seen: list[str] = []

    def factory(token: str) -> FakeRunner:
        seen.append(token)
        return FakeRunner()

    service = ChatService(FakeLlm('{"tool": null}', ""), factory)
    app = create_app(_settings(tmp_path, chat_enabled=True), chat_service=service)
    client = TestClient(app)
    tok = register(client, "alice", vid, code).json()["token"]
    resp = client.post("/chat", json={"message": "son sürüş özeti"}, headers=_bearer(tok))
    assert resp.status_code == 200 and seen == [tok]


# ---------------------------------------------------------------- auth helpers


def test_auth_helpers_user_rules():
    from vehicle_server import auth

    assert auth.is_user("user:alice") and not auth.is_user("dev-a") and not auth.is_user(None)
    assert auth.username_of("user:alice") == "alice"
    assert not auth.can_read_all("user:alice") and not auth.can_upload("user:alice")
    devs = frozenset({"dev-a"})
    assert auth.may_access("user:alice", "dev-a", frozenset(), devs)
    assert not auth.may_access("user:alice", "dev-b", frozenset(), devs)
    assert not auth.may_access("user:alice", None, frozenset(), devs)
    assert auth.auth_configured(None, (), True) and not auth.auth_configured(None, ())
    resolver: Callable[[str], str | None] = lambda t: "alice" if t == "good" else None  # noqa: E731
    assert auth.resolve_token("good", None, (), resolver) == "user:alice"
    assert auth.resolve_token("bad", None, (), resolver) is None
    assert auth.resolve_token("good" + "x" * 300, None, (), resolver) is None
    assert auth.resolve_token("op", "op", (), resolver) == auth.OPERATOR


def test_limiter_prunes_idle_keys():
    from vehicle_server.chat.ratelimit import SlidingWindowLimiter

    now = [0.0]
    limiter = SlidingWindowLimiter(1, 10.0, lambda: now[0])
    for i in range(5000):
        limiter.check(f"k{i}")
    now[0] = 100.0
    limiter.check("fresh")
    assert len(limiter._hits) < 10


def test_stream_module_still_exposes_policy_codes():
    assert stream.CLOSE_POLICY == 1008


# ---------------------------------------------------------------- CLI


def _cli(monkeypatch, tmp_path, argv: list[str], stdin: str | None = None) -> int:
    import io
    import sys

    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path / "data"))
    if stdin is not None:
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    return int(exc.value.code or 0)


def test_cli_vehicle_and_user_flow(monkeypatch, tmp_path, capsys):
    assert (
        _cli(monkeypatch, tmp_path, ["vehicle", "add", "--name", "CL250", "--device", "dev-a"]) == 0
    )
    out = capsys.readouterr().out
    vid = out.split("vehicle_id: ")[1].split()[0]
    code = out.split("claim code: ")[1].split()[0]
    assert vid.startswith("veh-") and len(code) == 19
    assert _cli(monkeypatch, tmp_path, ["vehicle", "bind", vid, "dev-b"]) == 0
    assert _cli(monkeypatch, tmp_path, ["vehicle", "bind", vid, "bad id"]) == 1
    assert _cli(monkeypatch, tmp_path, ["vehicle", "claim-code", vid]) == 0
    new_code = capsys.readouterr().out.split("claim code: ")[-1].split()[0]
    assert _cli(monkeypatch, tmp_path, ["vehicle", "claim-code", "veh-nope"]) == 1
    capsys.readouterr()
    assert _cli(monkeypatch, tmp_path, ["vehicle", "list"]) == 0
    listing = capsys.readouterr().out
    assert vid in listing and "dev-a,dev-b" in listing and code not in listing

    store = AccountStore(tmp_path / "data" / "auth.sqlite")
    store.register("alice", PW, vid, new_code)
    assert _cli(monkeypatch, tmp_path, ["user", "list"]) == 0
    assert "alice  active  vehicles=1" in capsys.readouterr().out
    assert _cli(monkeypatch, tmp_path, ["user", "disable", "alice"]) == 0
    assert store.login("alice", PW) is None
    assert _cli(monkeypatch, tmp_path, ["user", "enable", "alice"]) == 0
    assert _cli(monkeypatch, tmp_path, ["user", "reset-password", "alice"], "short\n") == 1
    assert (
        _cli(monkeypatch, tmp_path, ["user", "reset-password", "alice"], "brand new password\n")
        == 0
    )
    assert store.login("alice", "brand new password") is not None
    assert _cli(monkeypatch, tmp_path, ["user", "disable", "ghost"]) == 1


def test_cli_password_is_not_an_argument(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["user", "reset-password", "alice", "secret-in-argv"])
    assert exc.value.code == 2
