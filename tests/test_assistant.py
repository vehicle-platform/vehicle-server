"""D-124: per-user assistant providers, encrypted keys, transport rule, chat fallback."""

from __future__ import annotations

import json
import logging
import sqlite3
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from vehicle_server import cli, secretbox
from vehicle_server.accounts import AccountStore
from vehicle_server.api import create_app
from vehicle_server.chat import policy
from vehicle_server.chat.llm import OpenAiCompatLlm
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.providers import presets
from vehicle_server.chat.providers.anthropic_provider import AnthropicProvider, choice_schema
from vehicle_server.chat.providers.base import ModelInfo, ProviderError
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
from vehicle_server.chat.service import ChatService
from vehicle_server.config import Settings, parse_trusted_proxies
from vehicle_server.llm_settings import LlmSettings, LlmSettingsStore

from .chat_fakes import FakeSdk
from .test_chat import SID, SUMMARY, TOOLS, FakeLlm, FakeRunner, choice

OP = "op-token-0123456789"
PASSWORD = "a long enough pass"
KEY = "fake-provider-key-for-tests-abcd"
LOOPBACK = ("127.0.0.1", 50000)
LAN = ("192.168.1.20", 50000)
PROXY = ("10.0.0.2", 50000)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class FakeProvider:
    """Scripted provider; `error` makes every call fail."""

    def __init__(
        self,
        plan: Plan | None = None,
        text: str = "Sürüş yaklaşık 12,3 km sürdü.",
        error: ProviderError | None = None,
        models: list[ModelInfo] | None = None,
    ) -> None:
        self.plan, self.text, self.error = plan, text, error
        self.models = models or [ModelInfo("m1", "Model 1")]
        self.tools_seen: list[list[str]] = []
        self.closed = False

    async def choose_tool(self, tools: Any, question: str, session_id: str | None) -> Plan | None:
        self.tools_seen.append([t.name for t in tools])
        if self.error:
            raise self.error
        return self.plan

    async def phrase(self, messages: Any, max_tokens: int = 1024) -> str:
        if self.error:
            raise self.error
        return self.text

    async def list_models(self) -> list[ModelInfo]:
        if self.error:
            raise self.error
        return self.models

    async def aclose(self) -> None:
        self.closed = True


class Factory:
    """Records what the production factory would have been asked to build."""

    def __init__(self, provider: FakeProvider) -> None:
        self.provider = provider
        self.calls: list[tuple[str, str | None, str | None, str | None]] = []

    def __call__(self, preset: Any, model: Any, base_url: Any, api_key: Any, settings: Any) -> Any:
        self.calls.append((preset.id, model, base_url, api_key))
        return self.provider


class World:
    def __init__(
        self,
        tmp_path: Path,
        provider: FakeProvider | None = None,
        key_file: bool = True,
        chat: ChatService | None = None,
        **kw: Any,
    ) -> None:
        self.tmp = tmp_path
        self.key_path = tmp_path / "secret" / "master.key"
        if key_file:
            secretbox.init_key_file(self.key_path)
        self.factory = Factory(provider or FakeProvider())
        self.settings = Settings(
            data_dir=tmp_path / "data",
            api_token=OP,
            max_upload_mb=1,
            chat_enabled=chat is not None,
            secret_key_file=self.key_path if key_file else None,
            **kw,
        )
        self.app = create_app(self.settings, chat_service=chat, provider_factory=self.factory)
        self.store: AccountStore = self.app.state.accounts
        self.vehicle, self.code = self.store.create_vehicle("Bike", ("dev-a",))

    def client(self, peer: tuple[str, int] = LOOPBACK) -> TestClient:
        return TestClient(self.app, client=peer)

    def user(self, name: str = "rider") -> str:
        code = self.code if name == "rider" else self.store.new_claim_code(self.vehicle)
        resp = self.client().post(
            "/auth/register",
            json={
                "username": name,
                "password": PASSWORD,
                "vehicle_id": self.vehicle,
                "claim_code": code,
            },
        )
        assert resp.status_code == 201, resp.text
        return str(resp.json()["token"])


def body(provider: str = "anthropic", **kw: Any) -> dict[str, Any]:
    return {"provider": provider, "consent_cloud": True, "allow_position": False, **kw}


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


# --- presets and plumbing ------------------------------------------------------------------


def test_presets_are_well_formed() -> None:
    ids = [p.id for p in presets.PRESETS]
    assert len(ids) == len(set(ids))
    assert {"local", "anthropic", "openrouter", "google-gemini", "openai", "deepseek"} <= set(ids)
    assert "custom" in ids and "ollama" in ids
    for p in presets.PRESETS:
        if p.cloud and p.base_url:
            assert p.base_url.startswith("https://") and not p.base_url.endswith("/")
        assert p.data_note
    assert presets.get_preset("anthropic").default_model == "claude-opus-5-5"  # type: ignore[union-attr]
    assert not presets.get_preset("ollama").cloud  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://llm.example.com/v1", True),
        ("http://127.0.0.1:8080/v1", True),
        ("http://192.168.1.5:8080/v1", True),
        ("http://localhost:8080/v1/", True),
        ("http://llm.example.com/v1", False),
        ("http://8.8.8.8/v1", False),
        ("ftp://x/v1", False),
        ("https://user:pw@llm.example.com/v1", False),
        ("https://llm.example.com/v1?x=1", False),
        ("not a url", False),
        ("https://llm.example.com:80a/v1", False),
        ("https://llm.example.com:99999/v1", False),
        ("https://[::1", False),
        ("https://llm.exa mple.com/v1", False),
        ("https://llm.example.com/v1\x01x", False),
    ],
)
def test_custom_url_rule(url: str, ok: bool) -> None:
    if ok:
        assert presets.check_custom_url(url) == url.rstrip("/")
    else:
        with pytest.raises(presets.InvalidBaseUrl):
            presets.check_custom_url(url)


def test_trusted_proxies_parse() -> None:
    assert parse_trusted_proxies("") == frozenset()
    assert parse_trusted_proxies("10.0.0.2, ::1") == {"10.0.0.2", "::1"}
    with pytest.raises(ValueError):
        parse_trusted_proxies("proxy.local")


def test_secretbox_round_trip_and_wrong_key(tmp_path: Path) -> None:
    one, two = tmp_path / "one.key", tmp_path / "two.key"
    secretbox.init_key_file(one)
    secretbox.init_key_file(two)
    assert stat.S_IMODE(one.stat().st_mode) == 0o600
    box = secretbox.load_secretbox(one)
    token = box.encrypt(KEY)
    assert KEY not in token and box.decrypt(token) == KEY
    assert secretbox.load_secretbox(two).decrypt(token) is None
    assert box.decrypt("not a token") is None
    with pytest.raises(secretbox.SecretKeyError):
        secretbox.init_key_file(one)  # never overwrites
    with pytest.raises(secretbox.SecretKeyError):
        secretbox.load_secretbox(None)
    with pytest.raises(secretbox.SecretKeyError):
        secretbox.load_secretbox(tmp_path / "missing.key")
    (tmp_path / "bad.key").write_text("garbage")
    with pytest.raises(secretbox.SecretKeyError) as err:
        secretbox.load_secretbox(tmp_path / "bad.key")
    assert "garbage" not in str(err.value)


# --- the settings API ----------------------------------------------------------------------


def test_providers_list_and_availability(tmp_path: Path) -> None:
    on = World(tmp_path / "on")
    rows = {
        p["id"]: p
        for p in on.client()
        .get("/assistant/providers", headers=bearer(on.user()))
        .json()["providers"]
    }
    assert set(rows["anthropic"]) == {
        "id",
        "label",
        "kind",
        "cloud",
        "base_url",
        "default_model",
        "has_models_endpoint",
        "data_note",
        "available",
        "unavailable_reason",
    }
    assert rows["anthropic"]["available"] and rows["anthropic"]["unavailable_reason"] is None
    off = World(tmp_path / "off", key_file=False)
    rows = {
        p["id"]: p
        for p in off.client()
        .get("/assistant/providers", headers=bearer(off.user()))
        .json()["providers"]
    }
    assert not rows["anthropic"]["available"] and rows["anthropic"]["unavailable_reason"]
    assert rows["local"]["available"] and rows["ollama"]["available"]


def test_unreadable_key_file_disables_cloud(tmp_path: Path) -> None:
    w = World(tmp_path, key_file=False, trusted_proxies=frozenset())
    w.key_path.parent.mkdir(parents=True)
    w.key_path.write_text("garbage")
    settings = Settings(
        data_dir=tmp_path / "d2", api_token=OP, max_upload_mb=1, secret_key_file=w.key_path
    )
    app = create_app(settings)
    assert app.state.secretbox is None and "valid" in app.state.secret_reason


def test_default_settings(world: World) -> None:
    resp = world.client().get("/assistant/provider", headers=bearer(world.user()))
    assert resp.status_code == 200
    assert resp.json() == {
        "provider": "local",
        "model": None,
        "base_url": None,
        "has_key": False,
        "key_hint": None,
        "consent_cloud": False,
        "allow_position": False,
        "updated_utc": None,
        "consent_web_research": False,
        "cloud_general": False,
        "full_numbers": False,
    }


def test_put_stores_encrypted_key_write_only(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    token = world.user()
    client = world.client()
    resp = client.put(
        "/assistant/provider",
        headers=bearer(token),
        json=body(model="claude-opus-5-5", api_key=KEY),
    )
    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert out["provider"] == "anthropic" and out["model"] == "claude-opus-5-5"
    assert out["has_key"] is True and out["key_hint"] == KEY[-4:]
    assert out["consent_cloud"] is True and out["allow_position"] is False
    assert out["updated_utc"]
    assert KEY not in resp.text
    again = client.get("/assistant/provider", headers=bearer(token))
    assert KEY not in again.text and again.json() == out
    raw = (world.settings.auth_db_path).read_bytes()
    assert KEY.encode() not in raw
    row = (
        sqlite3.connect(world.settings.auth_db_path)
        .execute("SELECT api_key_enc, key_hint FROM user_llm_settings")
        .fetchone()
    )
    assert row[1] == KEY[-4:] and row[0] and KEY not in row[0]
    assert KEY not in caplog.text


def test_key_keep_delete_and_never_carried_to_another_target(world: World) -> None:
    token, client = world.user(), world.client()

    def put(**kw: Any) -> dict[str, Any]:
        resp = client.put("/assistant/provider", headers=bearer(token), json=body(**kw))
        assert resp.status_code == 200, resp.text
        return dict(resp.json())

    assert put(api_key=KEY)["has_key"]
    assert put(model="claude-sonnet-5-5")["key_hint"] == KEY[-4:]  # omitted = keep
    assert put(provider="openai", api_key="fake-openai-key-for-tests-6789")["key_hint"] == "6789"
    assert put(provider="anthropic")["has_key"] is False  # new target: the old key is not reused
    assert put(api_key=KEY)["has_key"]
    deleted = put(api_key="")
    assert deleted["has_key"] is False and deleted["key_hint"] is None


def test_validation_errors(world: World, tmp_path: Path) -> None:
    token, client = world.user(), world.client()

    def put(**kw: Any) -> Any:
        return client.put("/assistant/provider", headers=bearer(token), json=body(**kw))

    assert put(provider="nope").status_code == 404
    consent = client.put(
        "/assistant/provider",
        headers=bearer(token),
        json={**body(), "consent_cloud": False},
    )
    assert (consent.status_code, consent.json()) == (400, {"detail": "consent required"})
    assert client.put("/assistant/provider", headers=bearer(token), json={}).status_code == 422
    assert put(api_key="short").status_code == 422
    assert put(base_url="https://x.example.com").status_code == 422  # not custom
    assert put(provider="custom").status_code == 422  # no URL
    assert put(provider="custom", base_url="http://llm.example.com/v1").status_code == 422
    for bad in ("https://llm.example.com:80a/v1", "https://[::1"):  # a typo, not a server error
        assert put(provider="custom", base_url=bad).status_code == 422
    assert put(provider="local", model="x").status_code == 422
    assert put(provider="local", consent_cloud=False).status_code == 200
    # A private-LAN custom endpoint is not cloud: no consent needed, http allowed.
    lan = client.put(
        "/assistant/provider",
        headers=bearer(token),
        json={
            "provider": "custom",
            "base_url": "http://192.168.1.9:8080/v1/",
            "consent_cloud": False,
            "allow_position": False,
        },
    )
    assert lan.status_code == 200 and lan.json()["base_url"] == "http://192.168.1.9:8080/v1"
    # A public custom endpoint is cloud.
    pub = client.put(
        "/assistant/provider",
        headers=bearer(token),
        json={
            "provider": "custom",
            "base_url": "https://llm.example.com/v1",
            "consent_cloud": False,
            "allow_position": False,
        },
    )
    assert pub.status_code == 400


def test_cloud_disabled_without_master_key(tmp_path: Path) -> None:
    w = World(tmp_path, key_file=False)
    token, client = w.user(), w.client()
    for payload in (body(), body(provider="custom", base_url="http://127.0.0.1:1/v1", api_key=KEY)):
        resp = client.put("/assistant/provider", headers=bearer(token), json=payload)
        assert (resp.status_code, resp.json()) == (503, {"detail": "cloud providers disabled"})
    ok = client.put("/assistant/provider", headers=bearer(token), json=body("local"))
    assert ok.status_code == 200 and ok.json()["provider"] == "local"
    assert client.get("/assistant/models", headers=bearer(token)).status_code == 200


def test_transport_rule(tmp_path: Path) -> None:
    w = World(tmp_path, trusted_proxies=frozenset({PROXY[0]}))
    token = w.user()
    payload = body(api_key=KEY)

    def put(peer: tuple[str, int], base: str = "http://testserver", **headers: str) -> Any:
        with TestClient(w.app, client=peer, base_url=base) as c:
            return c.put("/assistant/provider", headers={**bearer(token), **headers}, json=payload)

    assert put(LOOPBACK).status_code == 200
    refused = put(LAN)
    assert (refused.status_code, refused.json()) == (403, {"detail": "insecure transport"})
    assert put(LAN, "https://testserver").status_code == 200
    # A forged forwarded header from an untrusted peer is ignored.
    assert put(LAN, **{"X-Forwarded-Proto": "https"}).status_code == 403
    assert put(PROXY, **{"X-Forwarded-Proto": "https"}).status_code == 200
    assert put(PROXY, **{"X-Forwarded-Proto": "http"}).status_code == 403
    assert put(PROXY).status_code == 403
    # Without a key, any transport is fine (nothing secret travels).
    with TestClient(w.app, client=LAN) as c:
        plain = c.put("/assistant/provider", headers=bearer(token), json=body())
    assert plain.status_code == 200


def test_user_token_only(world: World) -> None:
    world.user()
    client = world.client()
    for method, path in (
        ("get", "/assistant/providers"),
        ("get", "/assistant/provider"),
        ("put", "/assistant/provider"),
        ("get", "/assistant/models"),
        ("post", "/assistant/provider/test"),
    ):
        kw = {"json": body()} if method == "put" else {}
        resp = getattr(client, method)(path, headers=bearer(OP), **kw)
        assert resp.status_code == 403, (method, path)
        assert getattr(client, method)(path, **kw).status_code == 401


def test_models_and_probe_use_the_stored_choice(world: World) -> None:
    token, client = world.user(), world.client()
    client.put("/assistant/provider", headers=bearer(token), json=body(api_key=KEY, model="m1"))
    models = client.get("/assistant/models", headers=bearer(token))
    assert models.json() == {"models": [{"id": "m1", "label": "Model 1"}]}
    assert world.factory.calls[-1] == ("anthropic", "m1", None, KEY)  # decrypted in memory only
    probe = client.post("/assistant/provider/test", headers=bearer(token)).json()
    assert probe["ok"] is True and probe["detail"] == "ok" and probe["latency_ms"] >= 0
    assert world.factory.provider.closed


def test_models_and_probe_failures_leak_nothing(tmp_path: Path) -> None:
    bad = FakeProvider(error=ProviderError("upstream said: secret fake-upstream-key", "auth"))
    w = World(tmp_path, provider=bad)
    token, client = w.user(), w.client()
    client.put("/assistant/provider", headers=bearer(token), json=body(api_key=KEY))
    models = client.get("/assistant/models", headers=bearer(token))
    assert (models.status_code, models.json()) == (502, {"detail": "provider error"})
    probe = client.post("/assistant/provider/test", headers=bearer(token))
    assert probe.status_code == 200 and probe.json()["ok"] is False
    assert "secret" not in probe.text and "fake-upstream-key" not in probe.text


def test_models_without_a_stored_key_is_502(world: World) -> None:
    token, client = world.user(), world.client()
    client.put("/assistant/provider", headers=bearer(token), json=body())  # cloud, no key yet
    assert client.get("/assistant/models", headers=bearer(token)).status_code == 502


def test_local_models_is_the_llama_server_model(tmp_path: Path) -> None:
    from vehicle_server.chat.providers.factory import build_provider

    w = World(tmp_path, llm_model="qwen-local")
    provider = build_provider(presets.get_preset("local"), None, None, None, w.settings)  # type: ignore[arg-type]
    import asyncio

    assert asyncio.run(provider.list_models()) == [ModelInfo("qwen-local", "qwen-local")]
    asyncio.run(provider.aclose())


def test_local_preset_uses_the_default_client_settings(tmp_path: Path) -> None:
    """Choosing "local" explicitly keeps prompt caching and the URL check of the default path."""
    import asyncio
    import dataclasses

    from vehicle_server.chat.providers.base import ProviderError
    from vehicle_server.chat.providers.factory import build_provider

    w = World(tmp_path)
    provider = build_provider(presets.get_preset("local"), None, None, None, w.settings)  # type: ignore[arg-type]
    assert provider._llm._cache_prompt is True  # type: ignore[attr-defined]
    asyncio.run(provider.aclose())

    insecure = dataclasses.replace(w.settings, llm_url="http://192.0.2.10:8081")
    with pytest.raises(ProviderError):
        build_provider(presets.get_preset("local"), None, None, None, insecure)  # type: ignore[arg-type]


def test_models_probe_rate_limit(tmp_path: Path) -> None:
    w = World(tmp_path, chat_rate_per_min=1)
    token, client = w.user(), w.client()
    assert client.get("/assistant/models", headers=bearer(token)).status_code == 200
    limited = client.get("/assistant/models", headers=bearer(token))
    assert limited.status_code == 429 and limited.headers["Retry-After"]


# --- /chat with the caller's provider -------------------------------------------------------


def make_chat(tmp_path: Path, default: FakeLlm, user_provider: FakeProvider, **kw: Any) -> World:
    runner = FakeRunner()
    service = ChatService(default, lambda _t: runner)
    w = World(tmp_path, provider=user_provider, chat=service, **kw)
    w.runner = runner  # type: ignore[attr-defined]
    return w


def ask(
    w: World, token: str, message: str = "bana motorum için yardımcı ol lütfen"
) -> dict[str, Any]:
    resp = w.client().post("/chat", headers=bearer(token), json={"message": message})
    assert resp.status_code == 200, resp.text
    return dict(resp.json())


def configure(w: World, token: str, **kw: Any) -> None:
    resp = w.client().put(
        "/assistant/provider", headers=bearer(token), json=body(api_key=KEY, **kw)
    )
    assert resp.status_code == 200, resp.text


PLAN = Plan("get_ride_summary", {"session_id": SID})


def test_chat_uses_the_users_provider(tmp_path: Path) -> None:
    default = FakeLlm(choice("get_ride_summary", session_id=SID), "from the local model")
    user = FakeProvider(PLAN, "Sürüş yaklaşık 12,3 km sürdü.")
    w = make_chat(tmp_path, default, user)
    token = w.user()
    configure(w, token)
    out = ask(w, token)
    assert out["answer"] == "Sürüş yaklaşık 12,3 km sürdü." and out["source"] == "llm"
    assert set(out) == {
        "answer",
        "source",
        "model",
        "tool",
        "result",
        "elapsed_ms",
        "timings",
        "tool_choice",
        "conversation_id",
        "cached",
        "chips",
        "sources",
    }
    assert out["model"] == {
        "provider_id": "anthropic",
        "label": "Anthropic Claude",
        "model": "claude-opus-5-5",
    }
    assert out["result"] == SUMMARY and default.calls == []
    assert user.closed


def test_chat_operator_and_other_users_keep_the_default(tmp_path: Path) -> None:
    default = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş 900 saniye sürdü.")
    user = FakeProvider(PLAN, "from the cloud")
    w = make_chat(tmp_path, default, user)
    first, second = w.user(), w.user("second")
    configure(w, first)
    assert ask(w, first)["answer"] == "from the cloud"
    assert ask(w, second)["answer"] == "Sürüş 900 saniye sürdü."  # per-user isolation
    resp = w.client().post("/chat", headers=bearer(OP), json={"message": "bana yardımcı ol lütfen"})
    assert resp.json()["answer"] == "Sürüş 900 saniye sürdü."


@pytest.mark.parametrize("kind", ["refusal", "timeout", "auth", "upstream"])
def test_chat_falls_back_to_local_on_provider_error(tmp_path: Path, kind: str) -> None:
    default = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş 900 saniye sürdü.")
    user = FakeProvider(error=ProviderError("x", kind))
    w = make_chat(tmp_path, default, user)
    token = w.user()
    configure(w, token)
    out = ask(w, token)
    assert out["source"] == "llm" and out["answer"] == "Sürüş 900 saniye sürdü."
    assert len(default.calls) == 2  # tool choice + phrasing both fell back
    # the model field names the provider that really answered: the local model, not the cloud
    assert out["model"] == {"provider_id": "local", "label": "Local model", "model": None}


def test_chat_falls_back_to_keywords_and_template_when_both_fail(tmp_path: Path) -> None:
    default = FakeLlm(ProviderError("down"), ProviderError("down"))
    user = FakeProvider(error=ProviderError("x", "refusal"))
    w = make_chat(tmp_path, default, user)
    token = w.user()
    configure(w, token)
    out = ask(w, token, "oturumlar")
    assert out["source"] == "template" and w.runner.calls[0][0] == "list_sessions"  # type: ignore[attr-defined]


def test_chat_number_guard_still_applies_to_cloud_answers(tmp_path: Path) -> None:
    default = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş 900 saniye sürdü.")
    user = FakeProvider(PLAN, "Sürüş 777 km sürdü.")  # 777 is not in the result
    w = make_chat(tmp_path, default, user)
    token = w.user()
    configure(w, token)
    assert ask(w, token)["answer"] == "Sürüş 900 saniye sürdü."


def test_cloud_without_consent_or_key_uses_the_default(tmp_path: Path) -> None:
    default = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş 900 saniye sürdü.")
    user = FakeProvider(PLAN, "from the cloud")
    w = make_chat(tmp_path, default, user)
    token = w.user()
    w.client().put("/assistant/provider", headers=bearer(token), json=body())  # no key stored
    assert ask(w, token)["answer"] == "Sürüş 900 saniye sürdü."
    assert w.factory.calls == []


def test_position_tools_are_withheld_from_cloud_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(policy, "POSITION_TOOLS", frozenset({"get_fault"}))
    assert policy.withheld_tools(True, False) == {"get_fault"}
    assert policy.withheld_tools(True, True) == frozenset()
    assert policy.withheld_tools(False, False) == frozenset()
    default = FakeLlm(choice("get_ride_summary", session_id=SID), "x")
    user = FakeProvider(PLAN)
    w = make_chat(tmp_path, default, user)
    token = w.user()
    configure(w, token)
    ask(w, token)
    assert "get_fault" not in user.tools_seen[0]
    assert {t.name for t in TOOLS} - {"get_fault"} == set(user.tools_seen[0])
    w.client().put(
        "/assistant/provider",
        headers=bearer(token),
        json=body(api_key=KEY, allow_position=True),
    )
    ask(w, token)
    assert "get_fault" in user.tools_seen[1]
    w.client().put("/assistant/provider", headers=bearer(token), json=body("local"))
    ask(w, token)  # local: the default model sees every tool
    assert "get_fault" in default.calls[0]["messages"][0]["content"]


def test_key_never_in_logs_during_chat(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    default = FakeLlm(choice(None), "x")
    user = FakeProvider(error=ProviderError("boom", "auth"))
    w = make_chat(tmp_path, default, user)
    token = w.user()
    configure(w, token)
    ask(w, token)
    assert KEY not in caplog.text


# --- the adapters --------------------------------------------------------------------------


def msg(text: str, stop: str = "end_turn") -> Any:
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


def run(coro: Any) -> Any:
    import asyncio

    return asyncio.run(coro)


def test_anthropic_choose_tool_uses_structured_outputs_and_fallback() -> None:
    reply = json.dumps(
        {"tool": "get_ride_summary", "arguments_json": json.dumps({"session_id": SID})}
    )
    sdk = FakeSdk(msg(reply))
    provider = AnthropicProvider("k", client=sdk)
    plan = run(provider.choose_tool(TOOLS, "son sürüş", None))
    assert plan == Plan("get_ride_summary", {"session_id": SID})
    route, kw = sdk.calls[0]
    assert route == "beta"
    assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"]["effort"] == "low"
    fmt = kw["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
    assert fmt["schema"]["properties"]["tool"]["enum"][-1] == "none"
    assert "tool_choice" not in kw and kw["max_tokens"] == 1024
    assert "get_ride_summary" in kw["system"]


def test_anthropic_none_and_unusable_choices() -> None:
    none = msg(json.dumps({"tool": "none", "arguments_json": "{}"}))
    assert run(AnthropicProvider("k", client=FakeSdk(none)).choose_tool(TOOLS, "q", None)) is None
    for bad in (
        "not json",
        json.dumps({"tool": "rm_rf", "arguments_json": "{}"}),
        json.dumps({"tool": "get_fault", "arguments_json": "{}"}),  # required arg missing
        json.dumps({"tool": "get_fault", "arguments_json": "[1"}),
    ):
        with pytest.raises(ProviderError) as err:
            run(AnthropicProvider("k", client=FakeSdk(msg(bad))).choose_tool(TOOLS, "q", None))
        assert err.value.kind == "bad_response"


def test_anthropic_other_models_use_the_plain_endpoint() -> None:
    sdk = FakeSdk(msg("tamam"))
    assert (
        run(
            AnthropicProvider("k", "claude-haiku-4-5", client=sdk).phrase(
                [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                ]
            )
        )
        == "tamam"
    )
    route, kw = sdk.calls[0]
    assert route == "plain" and "output_config" not in kw and "fallbacks" not in kw
    assert kw["system"] == "s" and kw["messages"] == [{"role": "user", "content": "u"}]


def test_anthropic_refusal_is_a_provider_failure() -> None:
    sdk = FakeSdk(msg("", stop="refusal"), msg("x", stop="refusal"))
    provider = AnthropicProvider("k", client=sdk)
    for call in (
        provider.phrase([{"role": "user", "content": "u"}]),
        provider.choose_tool(TOOLS, "q", None),
    ):
        with pytest.raises(ProviderError) as err:
            run(call)
        assert err.value.kind == "refusal"


def test_anthropic_empty_answer_is_a_failure() -> None:
    with pytest.raises(ProviderError):
        run(AnthropicProvider("k", client=FakeSdk(msg("  "))).phrase([]))


def _status_error(cls: type[anthropic.APIStatusError], status: int) -> Exception:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request, text="SECRET-UPSTREAM-BODY")
    return cls("SECRET-UPSTREAM-BODY", response=response, body={"error": "SECRET-UPSTREAM-BODY"})


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (_status_error(anthropic.AuthenticationError, 401), "auth"),
        (_status_error(anthropic.PermissionDeniedError, 403), "auth"),
        (_status_error(anthropic.RateLimitError, 429), "rate_limit"),
        (_status_error(anthropic.InternalServerError, 500), "upstream"),
        (_status_error(anthropic.BadRequestError, 400), "upstream"),
        (
            anthropic.APITimeoutError(request=httpx2.Request("POST", "https://x.example.com")),
            "timeout",
        ),
        (
            anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x.example.com")),
            "network",
        ),
    ],
)
def test_anthropic_typed_errors(exc: Exception, kind: str) -> None:
    provider = AnthropicProvider("k", client=FakeSdk(exc))
    with pytest.raises(ProviderError) as err:
        run(provider.phrase([{"role": "user", "content": "u"}]))
    assert err.value.kind == kind and "SECRET" not in str(err.value)


def test_anthropic_models_and_close() -> None:
    sdk = FakeSdk()
    provider = AnthropicProvider("k", client=sdk)
    assert run(provider.list_models()) == [ModelInfo("claude-a", "Claude A")]
    run(provider.aclose())
    assert sdk.closed


def test_anthropic_through_the_real_sdk_and_a_mock_transport() -> None:
    """The request the SDK really sends: beta fallback route, structured output, no key leak."""
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"tool": "none", "arguments_json": "{}"}),
                    }
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = anthropic.AsyncAnthropic(
        api_key=KEY, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    provider = AnthropicProvider(KEY, client=client)
    assert run(provider.choose_tool(TOOLS, "q", None)) is None
    request = seen[0]
    sent = json.loads(request.content)
    assert request.url.path == "/v1/messages"
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
    assert sent["fallbacks"] == "default" and sent["output_config"]["effort"] == "low"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert "tool_choice" not in sent
    run(provider.aclose())


def test_choice_schema_is_closed() -> None:
    schema = choice_schema(["a", "b"])
    assert schema["required"] == ["tool", "arguments_json"]
    assert schema["properties"]["tool"]["enum"] == ["a", "b", "none"]


def _llm(handler: Any, api_key: str | None = None) -> OpenAiCompatLlm:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAiCompatLlm("https://llm.example.com/v1", "m", 5, client, api_key)


def _ok(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_openai_compat_sends_bearer_and_falls_back_from_json_schema() -> None:
    formats: list[Any] = []
    auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        formats.append(sent.get("response_format", {}).get("type"))
        auth.append(request.headers.get("authorization"))
        if sent.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, json={"error": "response_format unsupported"})
        return _ok(choice("get_ride_summary", session_id=SID))

    provider = OpenAICompatibleProvider(_llm(handler, "fake-cli-key-for-tests-6789"))
    plan = run(provider.choose_tool(TOOLS, "q", None))
    assert plan == Plan("get_ride_summary", {"session_id": SID})
    assert formats == ["json_schema", "json_object"]
    assert set(auth) == {"Bearer fake-cli-key-for-tests-6789"}
    run(provider.choose_tool(TOOLS, "q", None))
    assert formats[2:] == ["json_object"]  # the working mode is remembered


def test_openai_compat_keeps_the_schema_after_a_request_no_mode_could_answer() -> None:
    formats: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        formats.append(sent.get("response_format", {}).get("type"))
        if "too long" in sent["messages"][-1]["content"]:
            return httpx.Response(400, json={"error": "exceeds the context size"})
        return _ok(choice("get_ride_summary", session_id=SID))

    provider = OpenAICompatibleProvider(_llm(handler))
    with pytest.raises(ProviderError):
        run(provider.choose_tool(TOOLS, "too long", None))
    formats.clear()
    run(provider.choose_tool(TOOLS, "q", None))
    assert formats == ["json_schema"]


def test_openai_compat_validates_json_mode_output_and_goes_without_format() -> None:
    modes: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        modes.append(sent.get("response_format", {}).get("type"))
        if "response_format" in sent:
            return httpx.Response(422)
        return _ok('{"tool": "rm_rf", "arguments": {}}')

    with pytest.raises(ProviderError) as err:
        run(OpenAICompatibleProvider(_llm(handler)).choose_tool(TOOLS, "q", None))
    assert modes == ["json_schema", "json_object", None] and err.value.kind == "bad_response"


@pytest.mark.parametrize(
    ("status", "kind"), [(401, "auth"), (403, "auth"), (429, "rate_limit"), (500, "upstream")]
)
def test_openai_compat_error_kinds_and_no_key_in_errors(status: int, kind: str) -> None:
    key = "fake-cli-key-for-tests-6789"
    provider = OpenAICompatibleProvider(
        _llm(lambda r: httpx.Response(status, text=f"echo {key}"), key)
    )
    with pytest.raises(ProviderError) as err:
        run(provider.phrase([{"role": "user", "content": "u"}]))
    assert err.value.kind == kind and key not in str(err.value)


def test_openai_compat_timeout_and_models() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ProviderError) as err:
        run(OpenAICompatibleProvider(_llm(boom)).phrase([]))
    assert err.value.kind == "timeout"

    def models(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "a"}, {"id": "b"}, {"nope": 1}]})

    assert run(OpenAICompatibleProvider(_llm(models)).list_models()) == [
        ModelInfo("a", "a"),
        ModelInfo("b", "b"),
    ]
    with pytest.raises(ProviderError):
        run(OpenAICompatibleProvider(_llm(lambda r: httpx.Response(200, json={}))).list_models())


# --- the CLI --------------------------------------------------------------------------------


def test_cli_secret_init_and_user_set_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key_file = tmp_path / "keys" / "master.key"
    monkeypatch.setenv("VEHICLE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VEHICLE_SECRET_KEY_FILE", str(key_file))
    with pytest.raises(SystemExit) as done:
        cli.main(["secret", "init", "--file", str(key_file)])
    assert done.value.code == 0 and stat.S_IMODE(key_file.stat().st_mode) == 0o600
    with pytest.raises(SystemExit) as again:
        cli.main(["secret", "init", "--file", str(key_file)])
    assert again.value.code == 1

    store = AccountStore(tmp_path / "data" / "auth.sqlite")
    vehicle, code = store.create_vehicle("Bike")
    store.register("rider", PASSWORD, vehicle, code)

    class Stdin:
        def isatty(self) -> bool:
            return False

        def readline(self) -> str:
            return KEY + "\n"

    monkeypatch.setattr("sys.stdin", Stdin())
    with pytest.raises(SystemExit) as ok:
        cli.main(["user", "set-llm", "rider", "--provider", "anthropic", "--consent"])
    assert ok.value.code == 0
    out = capsys.readouterr().out
    assert KEY not in out and KEY[-4:] in out
    from vehicle_server.llm_settings import LlmSettingsStore

    saved = LlmSettingsStore(store).get("rider")
    assert saved.provider == "anthropic" and saved.key_hint == KEY[-4:] and saved.consent_cloud
    box = secretbox.load_secretbox(key_file)
    assert saved.api_key_enc and box.decrypt(saved.api_key_enc) == KEY
    with pytest.raises(SystemExit) as nocons:
        cli.main(["user", "set-llm", "rider", "--provider", "anthropic"])
    assert nocons.value.code == 1 and "consent required" in capsys.readouterr().err


def test_chat_model_is_null_without_an_llm_answer(tmp_path: Path) -> None:
    default = FakeLlm(ProviderError("down"), ProviderError("down"))
    user = FakeProvider(error=ProviderError("x", "refusal"))
    w = make_chat(tmp_path, default, user)
    token = w.user()
    configure(w, token)
    out = ask(w, token, "oturumlar")
    assert out["source"] == "template" and out["model"] is None
    out = ask(w, token, "merhaba")
    assert out["source"] == "unsupported" and out["model"] is None


def test_chat_model_for_the_operator_is_the_local_default(tmp_path: Path) -> None:
    default = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş 900 saniye sürdü.")
    w = make_chat(tmp_path, default, FakeProvider(PLAN, "unused"))
    resp = w.client().post("/chat", headers=bearer(OP), json={"message": "bana yardımcı ol lütfen"})
    assert resp.json()["model"] == {"provider_id": "local", "label": "Local model", "model": None}


def test_active_provider_follows_the_selection(tmp_path: Path) -> None:
    w = World(tmp_path)
    token, client = w.user(), w.client()
    url = "/assistant/active"
    assert client.get(url).status_code == 401
    assert client.get(url, headers=bearer(OP)).status_code == 403
    out = client.get(url, headers=bearer(token))
    assert out.status_code == 200
    assert out.json() == {
        "provider_id": "local",
        "label": "Local model",
        "model": "local",
        "cloud": False,
        "selected_provider_id": "local",
        "cloud_general_available": False,
        "fallback_reason": None,
    }
    configure(w, token, model="claude-x")
    assert client.get(url, headers=bearer(token)).json() == {
        "provider_id": "anthropic",
        "label": "Anthropic Claude",
        "model": "claude-x",
        "cloud": True,
        "selected_provider_id": "anthropic",
        "cloud_general_available": False,
        "fallback_reason": None,
    }


@pytest.mark.parametrize(
    ("key_file", "consent", "reason"),
    [(True, False, "consent_required"), (False, True, "cloud_disabled")],
)
def test_active_provider_reports_the_local_fallback(
    tmp_path: Path, key_file: bool, consent: bool, reason: str
) -> None:
    w = World(tmp_path, key_file=key_file)
    token = w.user()
    LlmSettingsStore(w.store).put(
        "rider", LlmSettings(provider="anthropic", model="claude-x", consent_cloud=consent)
    )
    out = w.client().get("/assistant/active", headers=bearer(token)).json()
    assert out["provider_id"] == "local" and out["cloud"] is False
    assert out["selected_provider_id"] == "anthropic" and out["fallback_reason"] == reason


def test_assistant_endpoints_localize_labels_and_notes(tmp_path: Path) -> None:
    w = World(tmp_path)
    token, client = w.user(), w.client()
    provs_tr = client.get(
        "/assistant/providers", headers=bearer(token), params={"locale": "tr"}
    ).json()["providers"]
    local_tr = next(p for p in provs_tr if p["id"] == "local")
    assert local_tr["label"] == "Yerel model"
    assert "kendi sunucularının dışına" in local_tr["data_note"]
    active_tr = client.get(
        "/assistant/active", headers=bearer(token), params={"locale": "tr"}
    ).json()
    assert active_tr["label"] == "Yerel model"
    probe_tr = client.post(
        "/assistant/provider/test", headers=bearer(token), params={"locale": "tr"}
    ).json()
    assert probe_tr["ok"] is True and probe_tr["detail"] == "tamam"


def test_general_switches_default_off_round_trip_and_reset_when_omitted(world: World) -> None:
    token, client = world.user(), world.client()
    on = {"provider": "local", "consent_cloud": False, "allow_position": False}
    put = client.put(
        "/assistant/provider",
        headers=bearer(token),
        json={**on, "cloud_general": True, "full_numbers": True},
    )
    assert put.status_code == 200 and put.json()["cloud_general"] is True
    got = client.get("/assistant/provider", headers=bearer(token)).json()
    assert got["cloud_general"] is True and got["full_numbers"] is True
    # an older client that omits the fields switches both back off (never on by omission)
    client.put("/assistant/provider", headers=bearer(token), json=on)
    got = client.get("/assistant/provider", headers=bearer(token)).json()
    assert got["cloud_general"] is False and got["full_numbers"] is False
