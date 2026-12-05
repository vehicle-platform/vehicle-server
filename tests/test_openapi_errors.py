"""Every non-2xx status a route can return is documented in `app.openapi()` (server 4xx bodies).

`EXPECTED` is the explicit table of statuses per operation. Three cross-checks tie it to
reality: (1) the documented non-2xx statuses of each operation equal the table, (2) each table
entry is triggered through the real app and must return that status, (3) the real body must
validate against the documented model (`ErrorDetail`, or FastAPI's `ValidationErrorDetail`
for a validation 422) and a 429 must carry `Retry-After`. 401 and 503 are checked on every
protected route, derived from the schema.
"""

from __future__ import annotations

import io
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from vehicle_server.accounts import AccountStore
from vehicle_server.api import create_app
from vehicle_server.auth import parse_device_entries
from vehicle_server.chat.llm import LlmError
from vehicle_server.chat.service import ChatService
from vehicle_server.config import Settings
from vehicle_server.errors import ErrorDetail, ValidationErrorDetail

from .conftest import zip_fixture
from .test_chat import FakeLlm, FakeRunner

OP, DEV, RDR = "op-token-0123456789", "tok-dev-a-0123456789", "tok-reader-0123456789"
PUBLIC = {"/health", "/auth/register", "/auth/login"}
UNKNOWN_SID = "20260101-000000-abcd"
PASSWORD = "a long enough pass"
FIXTURE = "v4_session"

# method + path -> documented error statuses (401/503 are added for protected routes below).
EXPECTED: dict[tuple[str, str], set[int]] = {
    ("get", "/health"): set(),
    ("post", "/auth/register"): {400, 403, 409, 422, 429},
    ("post", "/auth/login"): {400, 401, 422, 429},
    ("post", "/auth/logout"): {401, 403, 503},
    ("get", "/auth/me"): {401, 403, 503},
    ("get", "/vehicles"): {401, 403, 503},
    ("post", "/vehicles/claim"): {400, 401, 403, 422, 429, 503},
    ("get", "/assistant/providers"): {401, 403, 422, 503},
    ("get", "/assistant/provider"): {401, 403, 503},
    ("get", "/assistant/active"): {401, 403, 422, 503},
    ("put", "/assistant/provider"): {400, 401, 403, 404, 422, 503},
    ("get", "/assistant/models"): {401, 403, 429, 502, 503},
    ("post", "/assistant/provider/test"): {401, 403, 422, 429, 503},
    ("get", "/alerts/stream"): {401, 422, 429, 503},
    ("get", "/notifications"): {401, 422, 503},
    ("post", "/notifications/read-all"): {401, 503},
    ("post", "/notifications/{notification_id}/read"): {401, 404, 422, 503},
    ("post", "/sessions"): {400, 401, 403, 409, 413, 422, 503},
    ("get", "/sessions"): {401, 503},
    ("get", "/sessions/{session_id}/report"): {401, 404, 422, 503},
    ("get", "/sessions/{session_id}/bringup"): {401, 404, 422, 503},
    ("get", "/sessions/{session_id}/series"): {401, 404, 422, 503},
    ("get", "/sessions/{session_id}/track"): {401, 404, 422, 503},
    ("get", "/sessions/{session_id}/summary"): {401, 404, 422, 503},
    ("get", "/sessions/{session_id}/stats"): {401, 404, 422, 503},
    ("get", "/rides"): {401, 422, 503},
    ("post", "/app-releases/android"): {400, 401, 403, 409, 413, 422, 503},
    ("get", "/app-releases/android/latest"): {401, 404, 503},
    ("get", "/app-releases/android/{version_code}.apk"): {401, 404, 422, 503},
    ("post", "/chat"): {400, 401, 403, 404, 422, 429, 503},
    ("post", "/chat/stream"): {400, 401, 403, 404, 422, 429, 503},
    ("get", "/conversations"): {401, 403, 422, 503},
    ("delete", "/conversations"): {401, 403, 503},
    ("get", "/conversations/export"): {401, 403, 503},
    ("get", "/conversations/search"): {401, 403, 422, 503},
    ("get", "/conversations/{conversation_id}"): {401, 403, 404, 422, 503},
    ("patch", "/conversations/{conversation_id}"): {400, 401, 403, 404, 422, 503},
    ("delete", "/conversations/{conversation_id}"): {401, 403, 404, 422, 503},
    ("get", "/assistant/memory"): {401, 403, 503},
    ("put", "/assistant/memory"): {400, 401, 403, 409, 422, 503},
    ("delete", "/assistant/memory"): {401, 403, 503},
    ("put", "/assistant/memory/{key}"): {400, 401, 403, 409, 422, 503},
    ("delete", "/assistant/memory/{key}"): {401, 403, 404, 422, 503},
    ("get", "/faults"): {401, 422, 503},
    ("get", "/faults/{fault_id}"): {401, 404, 422, 503},
    ("get", "/kg/related"): {401, 404, 422, 503},
    ("post", "/marks"): {400, 401, 409, 422, 503},
    ("get", "/rides/{ride_id}/marks"): {401, 404, 422, 503},
    ("delete", "/marks/{mark_id}"): {401, 404, 422, 503},
}


# FastAPI documents a 422 for any route with a parameter; on these the only parameter is a
# `str` path id, which cannot fail validation, so there is nothing to trigger.
UNREACHABLE_422 = {
    ("get", "/sessions/{session_id}/report"),
    ("get", "/sessions/{session_id}/summary"),
    ("get", "/rides/{ride_id}/marks"),
    ("delete", "/marks/{mark_id}"),
}


class World:
    """The real app with every caller kind, plus factories for the odd configurations."""

    def __init__(self, tmp_path: Path, fixtures: Path) -> None:
        self.tmp, self.fixtures = tmp_path, fixtures
        entries, readers = parse_device_entries(f"dev-a = {DEV}\nreader-1 = {RDR} reader\n")
        self.base = {
            "api_token": OP,
            "device_tokens": entries,
            "reader_ids": readers,
            "max_upload_mb": 1,
            "max_apk_mb": 1,
        }
        self.client = self.make("main")
        self.zip = zip_fixture(fixtures / FIXTURE, tmp_path / "s.zip").read_bytes()
        resp = self.client.post("/sessions", headers=bearer(DEV), files=self._files(self.zip))
        assert resp.status_code == 201
        self.sid = resp.json()["session_id"]
        store: AccountStore = self.client.app.state.accounts  # type: ignore[attr-defined]
        self.vehicle, self.code = store.create_vehicle("Bike", ("dev-a",))
        self.user = self.register("rider", self.client).json()["token"]
        self.second_code = store.new_claim_code(self.vehicle)

    def make(self, name: str, chat: Any = None, **kw: Any) -> TestClient:
        settings = Settings(data_dir=self.tmp / name, **{**self.base, **kw})
        return TestClient(create_app(settings, chat_service=chat))

    @staticmethod
    def _files(blob: bytes) -> dict[str, Any]:
        return {"archive": ("s.zip", io.BytesIO(blob), "application/zip")}

    def register(self, username: str, client: TestClient):
        return client.post(
            "/auth/register",
            json={
                "username": username,
                "password": PASSWORD,
                "vehicle_id": self.vehicle,
                "claim_code": self.code,
            },
        )

    def conflicting_zip(self) -> bytes:
        mutated = self.tmp / "mutated"
        shutil.copytree(self.fixtures / FIXTURE, mutated)
        events = mutated / "events.csv"
        events.write_text(events.read_text() + "2026-01-15T13:00:05.000Z,5500,note,changed\n")
        return zip_fixture(mutated, self.tmp / "mutated.zip").read_bytes()


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return World(tmp_path_factory.mktemp("openapi-errors"), Path(__file__).parent / "fixtures")


Trigger = Callable[[World], Any]


def _get(path: str, who: str = OP, **params: Any) -> Trigger:
    return lambda w: w.client.get(path.format(sid=w.sid), headers=bearer(who), params=params)


def _post(path: str, who: str = OP, **kw: Any) -> Trigger:
    return lambda w: w.client.post(path, headers=bearer(who), **kw)


def _limited(path: str, body: Callable[[World], dict], user: bool = False) -> Trigger:
    """Two calls on a fresh app with a 1/min limit; the second is rate limited."""

    def run(w: World):
        client = w.make("limited-" + path.strip("/").replace("/", "-"), auth_rate_per_min=1)
        store: AccountStore = client.app.state.accounts  # type: ignore[attr-defined]
        vid, code = store.create_vehicle("Bike", ("dev-a",))
        headers = {}
        if user:
            token = client.post(
                "/auth/register",
                json={
                    "username": "u" + vid[:8],
                    "password": PASSWORD,
                    "vehicle_id": vid,
                    "claim_code": code,
                },
            ).json()["token"]
            headers = bearer(token)
            code = store.new_claim_code(vid)
        payload = body(w) | {"vehicle_id": vid, "claim_code": code}
        for _ in range(3):  # the per-vehicle limit is twice the per-minute rate
            resp = client.post(path, headers=headers, json=payload)
        return resp

    return run


def _bad_json(path: str, user: bool = False, method: str = "post") -> Trigger:
    """A body that is not decodable JSON: Starlette answers 400 before validation."""

    def run(w: World):
        headers = {**bearer(w.user if user else OP), "Content-Type": "application/json"}
        return w.client.request(method, path, headers=headers, content=b"\xff\x13")

    return run


def _login_429(w: World):
    client = w.make("login-limited", auth_rate_per_min=1)
    for _ in range(2):
        resp = client.post("/auth/login", json={"username": "nobody", "password": "x"})
    return resp


def _alerts_429(w: World):
    service = w.client.app.state.alert_service
    while service.subscribe(None) is not None:
        pass
    return w.client.get("/alerts/stream", headers=bearer(OP))


def _chat_429(w: World, path: str = "/chat"):
    service = ChatService(FakeLlm(LlmError("down"), LlmError("down")), lambda _t: FakeRunner())
    client = w.make("chat", chat=service, chat_enabled=True, chat_rate_per_min=1)
    for _ in range(2):
        resp = client.post(path, headers=bearer(OP), json={"message": "hello"})
    return resp


def _chat_scope(w: World, who: str, path: str = "/chat") -> Any:
    """`/chat` with a conversation id on a chat-enabled app: operator -> 403, user -> 404."""
    service = ChatService(FakeLlm(LlmError("down"), LlmError("down")), lambda _t: FakeRunner())
    client = w.make("chat-scope-" + who + path.replace("/", "-"), chat=service, chat_enabled=True)
    store: AccountStore = client.app.state.accounts  # type: ignore[attr-defined]
    vid, code = store.create_vehicle("Bike", ("dev-a",))
    token = client.post(
        "/auth/register",
        json={"username": "rider", "password": PASSWORD, "vehicle_id": vid, "claim_code": code},
    ).json()["token"]
    headers = bearer(OP if who == "op" else token)
    return client.post(
        path, headers=headers, json={"message": "hello", "conversation_id": "a" * 32}
    )


def _memory_full(name: str) -> Trigger:
    return lambda w: _fill_memory(w, name)


def _fill_memory(w: World, name: str) -> Any:
    client, token = _assistant_client(w, name)
    for i in range(50):
        client.put(f"/assistant/memory/k{i}", headers=bearer(token), json={"value": "v"})
    return client.put("/assistant/memory/extra", headers=bearer(token), json={"value": "v"})


def _assistant_client(w: World, name: str, **kw: Any):
    """A fresh app with a master key file and one registered user; returns (client, token)."""
    from vehicle_server import secretbox

    key = w.tmp / name / "master.key"
    secretbox.init_key_file(key)
    client = w.make(name, secret_key_file=key, **kw)
    store: AccountStore = client.app.state.accounts  # type: ignore[attr-defined]
    vid, code = store.create_vehicle("Bike", ("dev-a",))
    token = client.post(
        "/auth/register",
        json={"username": "rider", "password": PASSWORD, "vehicle_id": vid, "claim_code": code},
    ).json()["token"]
    return client, token


def _put_provider(**payload: Any) -> Trigger:
    body = {"provider": "anthropic", "consent_cloud": True, "allow_position": False} | payload
    return lambda w: w.client.put("/assistant/provider", headers=bearer(w.user), json=body)


def _models_502(w: World):
    client, token = _assistant_client(w, "assist-502")
    body = {"provider": "anthropic", "consent_cloud": True, "allow_position": False}
    assert client.put("/assistant/provider", headers=bearer(token), json=body).status_code == 200
    return client.get("/assistant/models", headers=bearer(token))  # cloud choice, no key stored


def _assistant_429(path: str, method: str = "get") -> Trigger:
    def run(w: World):
        client, token = _assistant_client(
            w, "assist-429" + path.replace("/", "-"), chat_rate_per_min=1
        )
        for _ in range(2):
            resp = client.request(method, path, headers=bearer(token))
        return resp

    return run


def _apk_upload(w: World, who: str, blob: bytes = b"PK\x03\x04x", code: str = "1") -> Any:
    return w.client.post(
        "/app-releases/android",
        headers=bearer(who),
        data={"version_code": code, "version_name": "1.0"},
        files={"apk": ("a.apk", io.BytesIO(blob))},
    )


def _apk_conflict(w: World) -> Any:
    _apk_upload(w, OP, b"PK\x03\x04one", code="77")
    return _apk_upload(w, OP, b"PK\x03\x04two", code="77")


# (method, path, status) -> trigger. 401 and 503 are covered generically below.
CASES: dict[tuple[str, str, int], Trigger] = {
    ("post", "/auth/register", 400): _bad_json("/auth/register"),
    ("post", "/auth/login", 400): _bad_json("/auth/login"),
    ("post", "/vehicles/claim", 400): _bad_json("/vehicles/claim", user=True),
    ("post", "/chat", 400): _bad_json("/chat"),
    ("post", "/chat/stream", 400): _bad_json("/chat/stream"),
    ("patch", "/conversations/{conversation_id}", 400): _bad_json(
        "/conversations/" + "a" * 32, user=True, method="patch"
    ),
    ("put", "/assistant/memory", 400): _bad_json("/assistant/memory", user=True, method="put"),
    ("put", "/assistant/memory/{key}", 400): _bad_json(
        "/assistant/memory/k", user=True, method="put"
    ),
    ("post", "/auth/register", 403): lambda w: w.client.post(
        "/auth/register",
        json={
            "username": "other",
            "password": PASSWORD,
            "vehicle_id": w.vehicle,
            "claim_code": "AAAA-AAAA-AAAA-AAAA",
        },
    ),
    ("post", "/auth/register", 409): lambda w: w.client.post(
        "/auth/register",
        json={
            "username": "rider",
            "password": PASSWORD,
            "vehicle_id": w.vehicle,
            "claim_code": w.second_code,
        },
    ),
    ("post", "/auth/register", 422): lambda w: w.client.post("/auth/register", json={}),
    ("post", "/auth/register", 429): _limited(
        "/auth/register", lambda w: {"username": "limited", "password": PASSWORD}
    ),
    ("post", "/auth/login", 401): lambda w: w.client.post(
        "/auth/login", json={"username": "rider", "password": "wrong"}
    ),
    ("post", "/auth/login", 422): lambda w: w.client.post("/auth/login", json={}),
    ("post", "/auth/login", 429): _login_429,
    ("post", "/auth/logout", 403): _post("/auth/logout", OP),
    ("get", "/auth/me", 403): _get("/auth/me", DEV),
    ("get", "/vehicles", 403): _get("/vehicles", RDR),
    ("post", "/vehicles/claim", 403): lambda w: w.client.post(
        "/vehicles/claim",
        headers=bearer(w.user),
        json={"vehicle_id": w.vehicle, "claim_code": "AAAA-AAAA-AAAA-AAAA"},
    ),
    ("post", "/vehicles/claim", 422): lambda w: w.client.post(
        "/vehicles/claim", headers=bearer(w.user), json={}
    ),
    ("post", "/vehicles/claim", 429): _limited("/vehicles/claim", lambda w: {}, user=True),
    ("get", "/assistant/providers", 403): _get("/assistant/providers", OP),
    ("get", "/assistant/providers", 422): lambda w: w.client.get(
        "/assistant/providers", headers=bearer(w.user), params={"locale": "zz"}
    ),
    ("get", "/assistant/provider", 403): _get("/assistant/provider", DEV),
    ("get", "/assistant/active", 403): _get("/assistant/active", DEV),
    ("get", "/assistant/active", 422): lambda w: w.client.get(
        "/assistant/active", headers=bearer(w.user), params={"locale": "zz"}
    ),
    ("put", "/assistant/provider", 400): lambda w: w.client.put(
        "/assistant/provider",
        headers={**bearer(w.user), "Content-Type": "application/json"},
        content=b"\xff\x13",
    ),
    ("put", "/assistant/provider", 403): lambda w: w.client.put(
        "/assistant/provider", headers=bearer(OP), json={}
    ),
    ("put", "/assistant/provider", 404): _put_provider(provider="nope"),
    ("put", "/assistant/provider", 422): lambda w: w.client.put(
        "/assistant/provider", headers=bearer(w.user), json={}
    ),
    ("get", "/assistant/models", 403): _get("/assistant/models", RDR),
    ("get", "/assistant/models", 429): _assistant_429("/assistant/models"),
    ("get", "/assistant/models", 502): _models_502,
    ("post", "/assistant/provider/test", 403): _post("/assistant/provider/test", DEV),
    ("post", "/assistant/provider/test", 422): lambda w: w.client.post(
        "/assistant/provider/test", headers=bearer(w.user), params={"locale": "zz"}
    ),
    ("post", "/assistant/provider/test", 429): _assistant_429("/assistant/provider/test", "post"),
    ("get", "/alerts/stream", 422): _get("/alerts/stream", locale="zz"),
    ("get", "/alerts/stream", 429): _alerts_429,
    ("get", "/notifications", 422): _get("/notifications", limit=0),
    ("post", "/notifications/{notification_id}/read", 404): _post("/notifications/999999/read"),
    ("post", "/notifications/{notification_id}/read", 422): _post("/notifications/abc/read"),
    ("post", "/sessions", 400): lambda w: w.client.post(
        "/sessions",
        headers={**bearer(OP), "Content-Type": "multipart/form-data"},
        content=b"x",
    ),
    ("post", "/sessions", 403): lambda w: w.client.post(
        "/sessions", headers=bearer(RDR), files=w._files(w.zip)
    ),
    ("post", "/sessions", 409): lambda w: w.client.post(
        "/sessions", headers=bearer(DEV), files=w._files(w.conflicting_zip())
    ),
    ("post", "/sessions", 413): lambda w: w.client.post(
        "/sessions", headers=bearer(OP), files=w._files(b"0" * (1024 * 1024 + 70 * 1024))
    ),
    ("post", "/sessions", 422): lambda w: w.client.post(
        "/sessions", headers=bearer(OP), files=w._files(b"not a zip")
    ),
    ("get", "/sessions/{session_id}/report", 404): _get(f"/sessions/{UNKNOWN_SID}/report"),
    ("get", "/sessions/{session_id}/bringup", 404): _get(f"/sessions/{UNKNOWN_SID}/bringup"),
    ("get", "/sessions/{session_id}/bringup", 422): _get("/sessions/{sid}/bringup"),
    ("get", "/sessions/{session_id}/series", 404): _get(f"/sessions/{UNKNOWN_SID}/series"),
    ("get", "/sessions/{session_id}/series", 422): _get("/sessions/{sid}/series", signals="zz"),
    ("get", "/sessions/{session_id}/track", 404): _get(f"/sessions/{UNKNOWN_SID}/track"),
    ("get", "/sessions/{session_id}/track", 422): _get("/sessions/{sid}/track", max_points=1),
    ("get", "/sessions/{session_id}/summary", 404): _get(f"/sessions/{UNKNOWN_SID}/summary"),
    ("get", "/sessions/{session_id}/stats", 404): _get(f"/sessions/{UNKNOWN_SID}/stats"),
    ("get", "/sessions/{session_id}/stats", 422): _get("/sessions/{sid}/stats", start_ms="x"),
    ("get", "/rides", 422): _get("/rides", names="zz"),
    ("post", "/app-releases/android", 400): lambda w: w.client.post(
        "/app-releases/android",
        headers={**bearer(OP), "Content-Type": "multipart/form-data"},
        content=b"x",
    ),
    ("post", "/app-releases/android", 403): lambda w: _apk_upload(w, DEV),
    ("post", "/app-releases/android", 409): _apk_conflict,
    ("post", "/app-releases/android", 413): lambda w: _apk_upload(
        w, OP, b"PK\x03\x04" + b"0" * (1024 * 1024 + 70 * 1024)
    ),
    ("post", "/app-releases/android", 422): lambda w: _apk_upload(w, OP, b"not a zip"),
    ("get", "/app-releases/android/latest", 404): lambda w: w.make("apk-empty").get(
        "/app-releases/android/latest", headers=bearer(OP)
    ),
    ("get", "/app-releases/android/{version_code}.apk", 404): _get("/app-releases/android/9.apk"),
    ("get", "/app-releases/android/{version_code}.apk", 422): _get("/app-releases/android/abc.apk"),
    ("post", "/chat", 403): lambda w: _chat_scope(w, "op"),
    ("post", "/chat", 404): lambda w: _chat_scope(w, "user"),
    ("post", "/chat", 422): _post("/chat", json={}),
    ("post", "/chat/stream", 403): lambda w: _chat_scope(w, "op", "/chat/stream"),
    ("post", "/chat/stream", 404): lambda w: _chat_scope(w, "user", "/chat/stream"),
    ("post", "/chat/stream", 422): _post("/chat/stream", json={}),
    ("get", "/conversations", 403): _get("/conversations"),
    ("get", "/conversations", 422): lambda w: w.client.get(
        "/conversations", headers=bearer(w.user), params={"limit": 0}
    ),
    ("delete", "/conversations", 403): lambda w: w.client.delete(
        "/conversations", headers=bearer(OP)
    ),
    ("get", "/conversations/export", 403): _get("/conversations/export"),
    ("get", "/conversations/search", 403): _get("/conversations/search", q="a"),
    ("get", "/conversations/search", 422): lambda w: w.client.get(
        "/conversations/search", headers=bearer(w.user), params={"q": ""}
    ),
    ("get", "/conversations/{conversation_id}", 403): _get("/conversations/" + "a" * 32),
    ("get", "/conversations/{conversation_id}", 404): lambda w: w.client.get(
        "/conversations/" + "a" * 32, headers=bearer(w.user)
    ),
    ("get", "/conversations/{conversation_id}", 422): lambda w: w.client.get(
        "/conversations/nope", headers=bearer(w.user)
    ),
    ("patch", "/conversations/{conversation_id}", 403): lambda w: w.client.patch(
        "/conversations/" + "a" * 32, headers=bearer(OP), json={"title": "x"}
    ),
    ("patch", "/conversations/{conversation_id}", 404): lambda w: w.client.patch(
        "/conversations/" + "a" * 32, headers=bearer(w.user), json={"title": "x"}
    ),
    ("patch", "/conversations/{conversation_id}", 422): lambda w: w.client.patch(
        "/conversations/" + "a" * 32, headers=bearer(w.user), json={}
    ),
    ("delete", "/conversations/{conversation_id}", 403): lambda w: w.client.delete(
        "/conversations/" + "a" * 32, headers=bearer(OP)
    ),
    ("delete", "/conversations/{conversation_id}", 404): lambda w: w.client.delete(
        "/conversations/" + "a" * 32, headers=bearer(w.user)
    ),
    ("delete", "/conversations/{conversation_id}", 422): lambda w: w.client.delete(
        "/conversations/nope", headers=bearer(w.user)
    ),
    ("get", "/assistant/memory", 403): _get("/assistant/memory"),
    ("put", "/assistant/memory", 403): lambda w: w.client.put(
        "/assistant/memory", headers=bearer(OP), json={"key": "k", "value": "v"}
    ),
    ("put", "/assistant/memory", 409): _memory_full("memory-full-a"),
    ("put", "/assistant/memory", 422): lambda w: w.client.put(
        "/assistant/memory", headers=bearer(w.user), json={}
    ),
    ("delete", "/assistant/memory", 403): lambda w: w.client.delete(
        "/assistant/memory", headers=bearer(OP)
    ),
    ("put", "/assistant/memory/{key}", 403): lambda w: w.client.put(
        "/assistant/memory/k", headers=bearer(OP), json={"value": "v"}
    ),
    ("put", "/assistant/memory/{key}", 409): _memory_full("memory-full-b"),
    ("put", "/assistant/memory/{key}", 422): lambda w: w.client.put(
        "/assistant/memory/k", headers=bearer(w.user), json={}
    ),
    ("delete", "/assistant/memory/{key}", 403): lambda w: w.client.delete(
        "/assistant/memory/k", headers=bearer(OP)
    ),
    ("delete", "/assistant/memory/{key}", 404): lambda w: w.client.delete(
        "/assistant/memory/k", headers=bearer(w.user)
    ),
    ("delete", "/assistant/memory/{key}", 422): lambda w: w.client.delete(
        "/assistant/memory/Bad-Key", headers=bearer(w.user)
    ),
    ("post", "/chat", 429): _chat_429,
    ("post", "/chat/stream", 429): lambda w: _chat_429(w, "/chat/stream"),
    ("get", "/faults", 422): _get("/faults", subsystem="zz"),
    ("get", "/kg/related", 404): _get("/kg/related", kind="fault", id="NOPE"),
    ("get", "/kg/related", 422): _get("/kg/related", kind="zz", id="NOPE"),
    ("get", "/faults/{fault_id}", 404): _get("/faults/NOPE"),
    ("get", "/faults/{fault_id}", 422): _get("/faults/NOPE", include_unconfirmed="zz"),
    ("post", "/marks", 400): lambda w: w.client.post(
        "/marks",
        headers={**bearer(OP), "Content-Type": "application/json"},
        content=b"\xff",
    ),
    ("post", "/marks", 409): lambda w: (
        w.client.post(
            "/marks",
            headers=bearer(OP),
            json={"id": "openapi-conflict", "t_utc": 1700000000000, "kind": "noise"},
        ),
        w.client.post(
            "/marks",
            headers=bearer(OP),
            json={"id": "openapi-conflict", "t_utc": 1700000000000, "kind": "misfire"},
        ),
    )[1],
    ("post", "/marks", 422): lambda w: w.client.post("/marks", headers=bearer(OP), json={}),
    ("get", "/rides/{ride_id}/marks", 404): _get("/rides/NOPE/marks"),
    ("delete", "/marks/{mark_id}", 404): lambda w: w.client.delete(
        "/marks/unknown", headers=bearer(OP)
    ),
}


def _schema_names(schema: dict) -> set[str]:
    refs = [schema] + schema.get("anyOf", [])
    return {r["$ref"].rsplit("/", 1)[-1] for r in refs if "$ref" in r}


def _operations(spec: dict) -> dict[tuple[str, str], dict]:
    return {
        (m, p): op
        for p, item in spec["paths"].items()
        for m, op in item.items()
        if m in ("get", "post", "put", "patch", "delete")
    }


def _documented_errors(op: dict) -> set[int]:
    return {int(s) for s in op["responses"] if s.isdigit() and int(s) >= 400}


def _expected(method: str, path: str) -> set[int]:
    return EXPECTED[(method, path)]


def test_table_covers_every_route(world: World):
    ops = _operations(world.client.app.openapi())  # type: ignore[attr-defined]
    assert set(ops) == set(EXPECTED)


def test_documented_error_statuses_match_the_table(world: World):
    ops = _operations(world.client.app.openapi())  # type: ignore[attr-defined]
    for (method, path), op in ops.items():
        assert _documented_errors(op) == _expected(method, path), (method, path)
        if path not in PUBLIC:
            assert {401, 503} <= _documented_errors(op), (method, path)


def test_every_table_status_has_a_trigger():
    """Everything but the generic 401/503 needs a real trigger case."""
    for (method, path), statuses in EXPECTED.items():
        for status in statuses - {401, 503} | ({401} if path == "/auth/login" else set()):
            if (method, path) in UNREACHABLE_422 and status == 422:
                continue
            assert (method, path, status) in CASES, (method, path, status)
    assert all((m, p) in EXPECTED and s in EXPECTED[(m, p)] for m, p, s in CASES)


def test_error_models_and_headers_are_documented(world: World):
    spec = world.client.app.openapi()  # type: ignore[attr-defined]
    for (method, path), op in _operations(spec).items():
        for status in _documented_errors(op):
            response = op["responses"][str(status)]
            schema = response["content"]["application/json"]["schema"]
            names = _schema_names(schema)
            if status == 422:
                assert names in (
                    {"ValidationErrorDetail"},
                    {"ErrorDetail", "ValidationErrorDetail"},
                )
            else:
                assert names == {"ErrorDetail"}, (method, path, status)
            if status == 429:
                assert "Retry-After" in response["headers"], (method, path)
    assert spec["components"]["schemas"]["ErrorDetail"]["required"] == ["detail"]


def _check_body(method: str, path: str, status: int, resp: Any, op: dict) -> None:
    assert resp.status_code == status, (method, path, status, resp.text[:200])
    body = resp.json()
    names = _schema_names(op["responses"][str(status)]["content"]["application/json"]["schema"])
    models = {"ErrorDetail": ErrorDetail, "ValidationErrorDetail": ValidationErrorDetail}
    for name in names:
        try:
            models[name].model_validate(body)
            break
        except ValidationError:
            continue
    else:
        pytest.fail(f"{method} {path} {status}: body {body!r} matches none of {names}")
    if status == 429:
        assert int(resp.headers["Retry-After"]) >= 1


@pytest.mark.parametrize(("method", "path", "status"), sorted(CASES))
def test_real_error_matches_documentation(world: World, method: str, path: str, status: int):
    ops = _operations(world.client.app.openapi())  # type: ignore[attr-defined]
    _check_body(method, path, status, CASES[(method, path, status)](world), ops[(method, path)])


def _concrete(world: World, path: str) -> str:
    return (
        path.replace("{session_id}", world.sid)
        .replace("{ride_id}", world.sid)
        .replace("{notification_id}", "1")
        .replace("{fault_id}", "x")
        .replace("{mark_id}", "x")
        .replace("{version_code}", "1")
    )


def test_401_and_503_on_every_protected_route(world: World):
    ops = _operations(world.client.app.openapi())  # type: ignore[attr-defined]
    unconfigured = world.make(
        "unconfigured", api_token=None, device_tokens=(), reader_ids=frozenset()
    )
    for (method, path), op in ops.items():
        if path in PUBLIC:
            continue
        url = _concrete(world, path)
        _check_body(method, path, 401, world.client.request(method, url), op)
        _check_body(method, path, 503, unconfigured.request(method, url), op)


def test_chat_503_when_disabled(world: World):
    op = _operations(world.client.app.openapi())[("post", "/chat")]  # type: ignore[attr-defined]
    resp = world.client.post("/chat", headers=bearer(OP), json={"message": "hi"})
    _check_body("post", "/chat", 503, resp, op)
