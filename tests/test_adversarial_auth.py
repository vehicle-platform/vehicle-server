"""PY-3 / T31: ASVS V4 (access control) and V3 (token) matrix, derived from the OpenAPI schema.

Every operation in `app.openapi()` is exercised with no token, a malformed header, a wrong
scheme, an unknown token and a revoked (removed) device token: always 401, never a 2xx, so a
new route is covered without editing this file. Scope rules (D-077, server#72): a device sees
only its own sessions, a `reader` device reads everything but never uploads.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.auth import parse_device_entries
from vehicle_server.config import Settings

from .conftest import zip_fixture

OP_TOKEN = "op-token-0123456789"
TOK_A = "tok-device-a-0123456789"
TOK_B = "tok-device-b-0123456789"
TOK_R = "tok-reader-0123456789"
FAKE_SID = "20260101-000000-abcd"
# /auth/register and /auth/login are the credential exchange: no bearer, own tests in
# tests/test_accounts.py (generic errors, rate limits, timing).
PUBLIC_PATHS = {"/health", "/auth/register", "/auth/login"}
METHODS = ("get", "post", "put", "patch", "delete")


def _settings(tmp_path: Path, **kw) -> Settings:
    entries, readers = parse_device_entries(
        f"dev-a = {TOK_A}\ndev-b = {TOK_B}\nreader-1 = {TOK_R} reader\n"
    )
    base = {
        "data_dir": tmp_path / "data",
        "api_token": OP_TOKEN,
        "max_upload_mb": 100,
        "device_tokens": entries,
        "reader_ids": readers,
    }
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(_settings(tmp_path)))


# The matrix below only sends requests that must be refused, so nothing changes between two
# cases and each group shares one app. Building the app took most of the time of this file.


@pytest.fixture(scope="module")
def shared_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(_settings(tmp_path_factory.mktemp("matrix"))))


@pytest.fixture(scope="module")
def unconfigured_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    root = tmp_path_factory.mktemp("unconfigured")
    return TestClient(create_app(_settings(root, api_token=None, device_tokens=())))


@pytest.fixture(scope="module")
def revoked_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    entries, readers = parse_device_entries(f"dev-b = {TOK_B}\n")
    root = tmp_path_factory.mktemp("revoked")
    return TestClient(create_app(_settings(root, device_tokens=entries, reader_ids=readers)))


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _operations(app) -> list[tuple[str, str]]:
    """(method, concrete path) for every OpenAPI operation, params filled with dummies."""
    ops = []
    for path, item in app.openapi()["paths"].items():
        concrete = re.sub(r"\{session_id\}", FAKE_SID, path)
        concrete = re.sub(r"\{[a-z_]+\}", "x", concrete)
        for method in item:
            if method in METHODS:
                ops.append((method, concrete))
    return ops


def _protected_ops(app) -> list[tuple[str, str]]:
    return [(m, p) for m, p in _operations(app) if p not in PUBLIC_PATHS]


_APP = create_app(Settings(data_dir=Path("/nonexistent"), api_token="x", max_upload_mb=1))
PROTECTED = _protected_ops(_APP)


def _wild(path: str) -> str:
    return re.sub(r"/(?:\{[a-z_]+\}|" + FAKE_SID + r"|x)(?=/|$)", "/*", path)


def test_matrix_covers_every_http_route():
    """The OpenAPI-derived list must include every APIRoute (auto-coverage of new routes)."""
    declared = {
        (m.lower(), _wild(r.path))
        for r in _APP.routes
        if isinstance(r, APIRoute) and r.include_in_schema and r.path not in PUBLIC_PATHS
        for m in r.methods
    }
    covered = {(m, _wild(p)) for m, p in PROTECTED}
    assert declared <= covered
    assert len(PROTECTED) >= 10


@pytest.mark.parametrize(("method", "path"), PROTECTED)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer "},
        {"Authorization": "bearer " + OP_TOKEN},  # scheme is case-sensitive here
        {"Authorization": "Basic " + OP_TOKEN},
        {"Authorization": "Token " + OP_TOKEN},
        {"Authorization": OP_TOKEN},
        {"Authorization": "Bearer nope"},
        {"Authorization": "Bearer " + OP_TOKEN + "x"},
        {"Authorization": "Bearer " + OP_TOKEN[:-1]},
        {"Authorization": "Bearer  " + OP_TOKEN},
        {"Authorization": "Bearer " + "A" * 100_000},
        {"X-Api-Key": OP_TOKEN},
    ],
    ids=lambda h: next(iter(h.values()), "none")[:24] or "empty",
)
def test_no_valid_token_is_401_on_every_route(shared_client, method, path, headers):
    resp = shared_client.request(method, path, headers=headers)
    assert resp.status_code == 401, (method, path, resp.text[:200])


@pytest.mark.parametrize(("method", "path"), PROTECTED)
def test_token_in_query_string_is_not_accepted(shared_client, method, path):
    resp = shared_client.request(method, path, params={"token": OP_TOKEN, "access_token": OP_TOKEN})
    assert resp.status_code == 401


@pytest.mark.parametrize(("method", "path"), PROTECTED)
def test_unconfigured_server_is_503_never_open(unconfigured_client, method, path):
    for headers in ({}, _bearer("anything")):
        response = unconfigured_client.request(method, path, headers=headers)
        assert response.status_code == 503


@pytest.mark.parametrize(("method", "path"), PROTECTED)
def test_revoked_device_token_is_401(revoked_client, method, path):
    """Removing a device line from the tokens file revokes it (restart): the old token fails."""
    assert revoked_client.request(method, path, headers=_bearer(TOK_A)).status_code == 401


def test_public_paths_stay_public(client):
    assert client.get("/health").status_code == 200


def test_operator_is_not_a_device_id(client):
    """A device token never grants operator scope: a device cannot read a foreign session."""
    assert client.get(f"/sessions/{FAKE_SID}/report", headers=_bearer(TOK_A)).status_code == 404


# ---------------------------------------------------------------- scopes


def _zip_bytes(fixtures_dir: Path, name: str, tmp_path: Path) -> bytes:
    return zip_fixture(fixtures_dir / name, tmp_path / f"{name}.zip").read_bytes()


def _sid(fixtures_dir: Path, name: str) -> str:
    return json.loads((fixtures_dir / name / "meta.json").read_text())["session_id"]


@pytest.fixture
def uploaded(client, fixtures_dir, tmp_path):
    a = client.post(
        "/sessions",
        headers=_bearer(TOK_A),
        files={"archive": ("s.zip", _zip_bytes(fixtures_dir, "v4_session", tmp_path))},
    )
    assert a.status_code == 201
    return _sid(fixtures_dir, "v4_session")


SESSION_ROUTES = [
    "/sessions/{sid}/report",
    "/sessions/{sid}/series",
    "/sessions/{sid}/stats?signals=x",
    "/sessions/{sid}/track",
    "/sessions/{sid}/summary",
    "/sessions/{sid}/bringup?gate=B0",
]


@pytest.mark.parametrize("route", SESSION_ROUTES)
def test_foreign_device_gets_404_identical_to_unknown(client, uploaded, route):
    """ASVS V4.2.1: another device's session is indistinguishable from a missing one."""
    foreign = client.get(route.format(sid=uploaded), headers=_bearer(TOK_B))
    unknown = client.get(route.format(sid=FAKE_SID), headers=_bearer(TOK_B))
    assert foreign.status_code == 404
    assert foreign.json()["detail"].split(":")[0] == unknown.json()["detail"].split(":")[0]


@pytest.mark.parametrize("route", SESSION_ROUTES[:1] + SESSION_ROUTES[4:5])
@pytest.mark.parametrize("token", [TOK_A, TOK_R, OP_TOKEN])
def test_owner_reader_and_operator_may_read(client, uploaded, route, token):
    assert client.get(route.format(sid=uploaded), headers=_bearer(token)).status_code == 200


def test_listing_is_scoped_to_the_caller(client, uploaded):
    assert len(client.get("/sessions", headers=_bearer(TOK_A)).json()) == 1
    assert client.get("/sessions", headers=_bearer(TOK_B)).json() == []
    assert len(client.get("/sessions", headers=_bearer(TOK_R)).json()) == 1
    assert len(client.get("/sessions", headers=_bearer(OP_TOKEN)).json()) == 1


def test_reader_upload_is_403_even_for_an_invalid_body(client):
    """The scope check runs before the body is parsed (ASVS V4.1.3)."""
    resp = client.post("/sessions", headers=_bearer(TOK_R), content=b"junk")
    assert resp.status_code == 403
    resp = client.post("/sessions", headers=_bearer(TOK_R), files={"archive": ("a.zip", b"x")})
    assert resp.status_code == 403


def test_two_tokens_never_resolve_to_each_other(client):
    assert client.get("/sessions", headers=_bearer(TOK_A + TOK_B)).status_code == 401
    assert client.get("/sessions", headers=_bearer(TOK_A.upper())).status_code == 401


def test_malformed_tokens_file_never_echoes_secrets():
    from vehicle_server.auth import DeviceTokensError, parse_device_tokens

    secret = "SUPERSECRETTOKEN"
    for text in (f"a = {secret} extra words\n", f"a b = {secret}\n", f"operator = {secret}\n"):
        with pytest.raises(DeviceTokensError) as exc:
            parse_device_tokens(text)
        assert secret not in str(exc.value)


def test_token_value_is_never_logged(client, caplog, uploaded):
    """ASVS V7.1.1: neither valid nor rejected tokens appear in any log record."""
    with caplog.at_level(logging.DEBUG):
        client.get("/sessions", headers=_bearer("wrong-secret-value"))
        client.get("/sessions", headers=_bearer(TOK_A))
        client.post("/sessions", headers=_bearer(TOK_R), content=b"x")
    text = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("wrong-secret-value", TOK_A, TOK_R, OP_TOKEN):
        assert secret not in text


def test_error_bodies_never_contain_the_presented_token(client):
    resp = client.get("/sessions", headers=_bearer("leak-me-please"))
    assert "leak-me-please" not in resp.text


def test_resolve_token_is_constant_time_compare():
    """Timing-safe compare is in the one place the rule lives (ASVS V2.9 / V3)."""
    import inspect

    from vehicle_server import auth

    src = inspect.getsource(auth.resolve_token)
    assert "compare_digest" in src and " == " not in src


# ---------------------------------------------------------------- WebSocket hello


def test_ws_rejects_bad_hello_tokens(client):
    from starlette.websockets import WebSocketDisconnect

    for hello in (
        {"type": "hello", "token": "nope"},
        {"type": "hello"},
        {"type": "hello", "token": 5},
        {"type": "hello", "token": None},
        {"type": "bye"},
    ):
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/live") as ws:
            ws.send_json(hello)
            ws.receive_json()
            ws.receive_json()


# ---------------------------------------------------------------- user accounts (D-122)


@pytest.fixture
def user_world(tmp_path: Path):
    from vehicle_server.accounts import AccountStore

    cfg = _settings(tmp_path)
    store = AccountStore(cfg.auth_db_path)
    vid, code = store.create_vehicle("Bike", ("dev-a",))
    app_client = TestClient(create_app(cfg))
    body = app_client.post(
        "/auth/register",
        json={
            "username": "rider",
            "password": "a long enough pass",
            "vehicle_id": vid,
            "claim_code": code,
        },
    ).json()
    return app_client, store, body["token"]


@pytest.fixture(scope="module")
def dead_user_tokens(tmp_path_factory: pytest.TempPathFactory):
    """An app with the token of a disabled user and a revoked token of an enabled user."""
    from vehicle_server.accounts import AccountStore

    cfg = _settings(tmp_path_factory.mktemp("dead-users"))
    store = AccountStore(cfg.auth_db_path)
    app_client = TestClient(create_app(cfg))
    tokens = {}
    for name, device in (("disabled", "dev-a"), ("revoked", "dev-b")):
        vid, code = store.create_vehicle(f"Bike of {name}", (device,))
        body = {"username": name, "password": "a long enough pass"}
        body |= {"vehicle_id": vid, "claim_code": code}
        tokens[name] = app_client.post("/auth/register", json=body).json()["token"]
        assert app_client.get("/auth/me", headers=_bearer(tokens[name])).status_code == 200
    store.set_disabled("disabled", True)
    store.revoke_token(tokens["revoked"])
    return app_client, tokens


@pytest.mark.parametrize(("method", "path"), PROTECTED)
def test_revoked_or_disabled_user_token_is_401_on_every_route(dead_user_tokens, method, path):
    client, tokens = dead_user_tokens
    for name, token in tokens.items():
        assert client.request(method, path, headers=_bearer(token)).status_code == 401, name


@pytest.mark.parametrize(("method", "path"), PROTECTED)
def test_user_token_never_gets_upload_or_operator_reach(user_world, method, path):
    """A live user token is never a 5xx and never an upload; foreign ids look unknown."""
    client, _store, token = user_world
    if path == "/alerts/stream":
        return  # an SSE stream never ends; its scope is tested in tests/test_alert_service.py
    resp = client.request(method, path, headers=_bearer(token))
    assert resp.status_code < 500
    if (method, path) == ("post", "/sessions"):
        assert resp.status_code == 403


@pytest.mark.parametrize("path", ["/auth/register", "/auth/login"])
def test_credential_routes_ignore_bearer_and_never_5xx(user_world, path):
    client, _store, _token = user_world
    for headers in ({}, _bearer("junk"), {"Authorization": "Bearer " + "A" * 100_000}):
        resp = client.post(path, headers=headers, json={})
        assert resp.status_code == 422


def test_user_token_is_not_accepted_in_a_query_string(user_world):
    client, _store, token = user_world
    assert client.get("/sessions", params={"token": token}).status_code == 401


def test_user_tokens_are_not_interchangeable_by_case_or_concat(user_world):
    client, _store, token = user_world
    assert client.get("/sessions", headers=_bearer(token + "x")).status_code == 401
    assert client.get("/sessions", headers=_bearer(token[:-1])).status_code == 401
    assert client.get("/sessions", headers=_bearer(token.swapcase())).status_code == 401


def test_foreign_notification_is_indistinguishable_from_an_unknown_one(user_world):
    """Notification scope (D-123): another principal's id answers like a missing one."""
    client, _store, token = user_world
    unknown = client.post("/notifications/424242/read", headers=_bearer(token))
    other = client.post("/notifications/1/read", headers=_bearer(TOK_B))
    assert unknown.status_code == other.status_code == 404
    assert unknown.json() == other.json()
