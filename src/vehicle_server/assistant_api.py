"""HTTP routes of the per-user assistant provider settings (D-124).

User tokens only (operator and device tokens get 403). The API key is write-only: it is
encrypted with the master key (`secretbox.py`) before it is stored and never returned, logged or
put in an error; reads show `has_key` and the last four characters. A key is accepted only over
HTTPS or from loopback (else 403 `insecure transport`); the CLI `user set-llm` is the path for a
plain-http LAN.

No `from __future__ import annotations` here: FastAPI resolves the route annotations, which
use the `Annotated` dependency aliases built inside `build_router`.
"""

import ipaddress
import logging
import math
import time
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from vehicle_server import i18n
from vehicle_server.accounts import AccountStore
from vehicle_server.auth import is_user, username_of
from vehicle_server.chat.models import ModelUsed
from vehicle_server.chat.policy import withheld_tools
from vehicle_server.chat.providers.base import Provider, ProviderError, WebResearcher
from vehicle_server.chat.providers.presets import (
    PRESETS,
    InvalidBaseUrl,
    Preset,
    check_custom_url,
    get_preset,
    is_cloud,
)
from vehicle_server.chat.providers.redacting import gate
from vehicle_server.chat.ratelimit import SlidingWindowLimiter
from vehicle_server.config import Settings
from vehicle_server.errors import AUTHED, error_responses
from vehicle_server.llm_settings import LlmSettings, LlmSettingsStore
from vehicle_server.secretbox import SecretBox

log = logging.getLogger(__name__)

MIN_KEY_CHARS = 8
CLOUD_DISABLED = "cloud providers disabled"
PROBE = [{"role": "user", "content": "Reply with the single word: ok"}]
PROBE_MAX_TOKENS = 256

# (preset, model, base_url, api_key, settings) -> Provider; tests replace it (app.state).
ProviderFactory = Callable[[Preset, str | None, str | None, str | None, Settings], Provider]


def default_factory(
    preset: Preset, model: str | None, base_url: str | None, api_key: str | None, settings: Settings
) -> Provider:
    """The production factory; imports the `chat` extra only when a provider is built."""
    try:
        from vehicle_server.chat.providers.factory import build_provider
    except ImportError:
        raise ProviderError("the chat extra is not installed", "upstream") from None
    return build_provider(preset, model, base_url, api_key, settings)


class ProviderInfo(BaseModel):
    id: str
    label: str
    kind: str
    cloud: bool
    base_url: str | None
    default_model: str | None
    has_models_endpoint: bool
    data_note: str
    available: bool
    unavailable_reason: str | None


class ProvidersOut(BaseModel):
    providers: list[ProviderInfo]


class ProviderOut(BaseModel):
    provider: str
    model: str | None
    base_url: str | None
    has_key: bool
    key_hint: str | None
    consent_cloud: bool
    allow_position: bool
    updated_utc: str | None
    consent_web_research: bool
    cloud_general: bool
    full_numbers: bool


class ProviderIn(BaseModel):
    provider: str = Field(min_length=1, max_length=64)
    model: str | None = Field(default=None, max_length=200)
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: str | None = Field(default=None, max_length=512)
    consent_cloud: bool
    allow_position: bool
    consent_web_research: bool = Field(
        default=False,
        description=(
            "Explain answers may use the provider's own web search and cite it (D-131 item 4). "
            "Anthropic only; off by default and whenever a client omits it."
        ),
    )
    cloud_general: bool = Field(
        default=False,
        description=(
            "General-knowledge questions (no bike or ride data) may be sent to this user's "
            "cloud provider (D-149). Works only while the server flag VEHICLE_CHAT_CLOUD_GENERAL "
            "is on too (see `cloud_general_available` of /assistant/active) and a cloud provider "
            "with consent is in use. Off by default and whenever a client omits it."
        ),
    )
    full_numbers: bool = Field(
        default=False,
        description=(
            "Cloud general questions keep lone decimal numbers with 4+ places (the strict "
            "default removes them). Positions, coordinates in any format, addresses, traces, "
            "VIN and ids are removed in both modes. Off by default and whenever omitted."
        ),
    )


class ActiveOut(BaseModel):
    """What `/chat` uses for this user right now, before the first message (D-127 item 1)."""

    provider_id: str
    label: str
    model: str | None
    cloud: bool
    selected_provider_id: str
    cloud_general_available: bool = Field(
        default=False,
        description="The server's master switch VEHICLE_CHAT_CLOUD_GENERAL is on (D-149).",
    )
    fallback_reason: str | None = Field(
        description=(
            "Null when the selected provider is the one in use; else why the local model is: "
            "`consent_required`, `cloud_disabled`, `no_key`, `unknown_provider`."
        )
    )


class ModelOut(BaseModel):
    id: str
    label: str


class ModelsOut(BaseModel):
    models: list[ModelOut]


class TestOut(BaseModel):
    ok: bool
    latency_ms: int
    detail: str


def _out(row: LlmSettings) -> ProviderOut:
    return ProviderOut(
        provider=row.provider,
        model=row.model,
        base_url=row.base_url,
        has_key=row.api_key_enc is not None,
        key_hint=row.key_hint,
        consent_cloud=row.consent_cloud,
        allow_position=row.allow_position,
        updated_utc=row.updated_utc,
        consent_web_research=row.consent_web_research,
        cloud_general=row.cloud_general,
        full_numbers=row.full_numbers,
    )


def _is_loopback_peer(peer: str | None) -> bool:
    try:
        return peer is not None and ipaddress.ip_address(peer).is_loopback
    except ValueError:
        return False


def is_secure_transport(request: Request, trusted_proxies: frozenset[str]) -> bool:
    """Loopback peer, an https request, or `X-Forwarded-Proto: https` from a trusted proxy.

    The forwarded header from any other peer is ignored: a LAN client could forge it.
    """
    peer = request.client.host if request.client else None
    if _is_loopback_peer(peer) or request.url.scheme == "https":
        return True
    if peer in trusted_proxies:
        proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        return proto == "https"
    return False


def _unprocessable(detail: str) -> HTTPException:
    return HTTPException(status_code=422, detail=detail)


def validate_choice(body: ProviderIn) -> tuple[Preset, str | None, str | None]:
    """The preset, the cleaned model and base URL; 404 / 422 otherwise."""
    preset = get_preset(body.provider)
    if preset is None:
        raise HTTPException(status_code=404, detail="unknown provider")
    model = (body.model or "").strip() or None
    base_url = (body.base_url or "").strip() or None
    if base_url is not None and preset.id != "custom":
        raise _unprocessable("base_url is only for the custom provider")
    if preset.id == "custom":
        try:
            base_url = check_custom_url(base_url or "")
        except InvalidBaseUrl as exc:
            raise _unprocessable(str(exc)) from None
    if preset.kind == "local" and (model or body.api_key):
        raise _unprocessable("the local provider takes no model or key")
    if body.consent_web_research and preset.kind != "anthropic":
        raise _unprocessable("web research needs the anthropic provider")
    return preset, model, base_url


def save_provider(
    store: LlmSettingsStore, box: SecretBox | None, user: str, body: ProviderIn, secure: bool
) -> LlmSettings:
    """Validates and stores a provider choice; raises HTTPException (the route's statuses).

    `secure` says whether an API key may be accepted on this transport (HTTPS, loopback, or the
    server CLI). A stored key belongs to the provider and URL it was saved for: it is never
    carried over to another target.
    """
    preset, model, base_url = validate_choice(body)
    cloud = is_cloud(preset, base_url)
    key = None if body.api_key is None else body.api_key.strip()
    if (cloud or key) and box is None:
        raise HTTPException(status_code=503, detail=CLOUD_DISABLED)
    if cloud and not body.consent_cloud:
        raise HTTPException(status_code=400, detail="consent required")
    if key and not secure:
        raise HTTPException(status_code=403, detail="insecure transport")
    if key and len(key) < MIN_KEY_CHARS:
        raise _unprocessable("api_key is too short")
    old = store.get(user)
    new = LlmSettings(
        provider=preset.id,
        model=model,
        base_url=base_url,
        consent_cloud=body.consent_cloud,
        allow_position=body.allow_position,
        consent_web_research=body.consent_web_research,
        cloud_general=body.cloud_general,
        full_numbers=body.full_numbers,
    )
    same_target = (old.provider, old.base_url) == (preset.id, base_url)
    if key is None and same_target:
        return store.put(user, new)
    if key and box is not None:
        return store.put(user, new, box.encrypt(key), key[-4:])
    return store.put(user, new, None)  # "" deletes the key; a new target starts without one


def _provider_text(preset: Preset, locale: i18n.Locale) -> tuple[str, str]:
    entries = i18n.load(locale)["assistant"]["providers"]
    entry = entries.get(preset.id)
    if isinstance(entry, dict):
        return str(entry.get("label", preset.label)), str(entry.get("data_note", preset.data_note))
    return preset.label, preset.data_note


def provider_infos(
    box: SecretBox | None, reason: str | None, locale: i18n.Locale = i18n.DEFAULT_LOCALE
) -> list[ProviderInfo]:
    out = []
    for p in PRESETS:
        usable = box is not None or not p.cloud or p.id == "custom"
        label, data_note = _provider_text(p, locale)
        out.append(
            ProviderInfo(
                id=p.id,
                label=label,
                kind=p.kind,
                cloud=p.cloud,
                base_url=p.base_url,
                default_model=p.default_model,
                has_models_endpoint=p.has_models_endpoint,
                data_note=data_note,
                available=usable,
                unavailable_reason=None if usable else reason,
            )
        )
    return out


def build_router(require_token: Callable[..., str], settings: Settings) -> APIRouter:
    router = APIRouter(tags=["assistant"])

    def require_user(caller: str = Depends(require_token)) -> str:
        if not is_user(caller):
            raise HTTPException(status_code=403, detail="a user token is required")
        return username_of(caller)

    UserDep = Annotated[str, Depends(require_user)]

    def store_of(request: Request) -> LlmSettingsStore:
        accounts: AccountStore = request.app.state.accounts
        return LlmSettingsStore(accounts)

    StoreDep = Annotated[LlmSettingsStore, Depends(store_of)]

    @router.get(
        "/assistant/providers",
        response_model=ProvidersOut,
        responses=error_responses(*AUTHED, 403, 422),
    )
    def providers(
        request: Request,
        _user: UserDep,
        locale: Annotated[i18n.Locale, Query()] = i18n.DEFAULT_LOCALE,
    ) -> ProvidersOut:
        box: SecretBox | None = request.app.state.secretbox
        reason: str | None = None if box is not None else request.app.state.secret_reason
        out = provider_infos(box, reason, locale=locale)
        return ProvidersOut(providers=out)

    @router.get(
        "/assistant/provider", response_model=ProviderOut, responses=error_responses(*AUTHED, 403)
    )
    def get_provider(store: StoreDep, user: UserDep) -> ProviderOut:
        return _out(store.get(user))

    @router.put(
        "/assistant/provider",
        response_model=ProviderOut,
        responses=error_responses(*AUTHED, 400, 403, 404, 422, 503, handler_422=True),
    )
    def put_provider(
        body: ProviderIn, request: Request, store: StoreDep, user: UserDep
    ) -> ProviderOut:
        box: SecretBox | None = request.app.state.secretbox
        secure = is_secure_transport(request, settings.trusted_proxies)
        return _out(save_provider(store, box, user, body, secure))

    @router.get(
        "/assistant/active",
        response_model=ActiveOut,
        responses=error_responses(*AUTHED, 403, 422),
    )
    def get_active(
        request: Request,
        store: StoreDep,
        user: UserDep,
        locale: Annotated[i18n.Locale, Query()] = i18n.DEFAULT_LOCALE,
    ) -> ActiveOut:
        return active_choice(request.app, settings, store.get(user), locale=locale)

    _probe_routes(router, settings, StoreDep, UserDep)
    return router


def _probe_routes(router: APIRouter, settings: Settings, StoreDep: Any, UserDep: Any) -> None:
    limiter = SlidingWindowLimiter(settings.chat_rate_per_min)

    def resolve(request: Request, store: LlmSettingsStore, user: str) -> Provider:
        row = store.get(user)
        preset = get_preset(row.provider) or PRESETS[0]
        built = build_for_user(request.app, settings, preset, row)
        if built is None:
            raise ProviderError("provider unavailable", "auth")
        return built

    def throttle(user: str) -> None:
        wait = limiter.check(user)
        if wait is not None:
            raise HTTPException(
                status_code=429,
                detail="rate limited",
                headers={"Retry-After": str(max(1, math.ceil(wait)))},
            )

    @router.get(
        "/assistant/models",
        response_model=ModelsOut,
        responses=error_responses(*AUTHED, 403, 429, 502, 503),
    )
    async def models(request: Request, store: StoreDep, user: UserDep) -> ModelsOut:
        throttle(user)
        _require_cloud_ready(request, store.get(user))
        provider: Provider | None = None
        try:
            provider = resolve(request, store, user)
            listed = await provider.list_models()
        except ProviderError as exc:
            log.info("assistant models failed for a user (%s)", exc.kind)
            raise HTTPException(status_code=502, detail="provider error") from None
        finally:
            if provider is not None:
                await provider.aclose()
        return ModelsOut(models=[ModelOut(id=m.id, label=m.label) for m in listed])

    @router.post(
        "/assistant/provider/test",
        response_model=TestOut,
        responses=error_responses(*AUTHED, 403, 422, 429),
    )
    async def test_provider(
        request: Request,
        store: StoreDep,
        user: UserDep,
        locale: Annotated[i18n.Locale, Query()] = i18n.DEFAULT_LOCALE,
    ) -> TestOut:
        throttle(user)
        started = time.monotonic()
        provider: Provider | None = None
        texts = i18n.load(locale)["assistant"]
        try:
            provider = resolve(request, store, user)
            await provider.phrase(PROBE, max_tokens=PROBE_MAX_TOKENS)
            ok, detail = True, str(texts["test_ok"])
        except ProviderError as exc:
            ok, detail = False, str(texts["test_failed"]).format(kind=exc.kind)
        finally:
            if provider is not None:
                await provider.aclose()
        return TestOut(ok=ok, latency_ms=int((time.monotonic() - started) * 1000), detail=detail)


def _require_cloud_ready(request: Request, row: LlmSettings) -> None:
    preset = get_preset(row.provider)
    if (
        preset is not None
        and is_cloud(preset, row.base_url)
        and request.app.state.secretbox is None
    ):
        raise HTTPException(status_code=503, detail=CLOUD_DISABLED)


def build_for_user(
    app: Any, settings: Settings, preset: Preset, row: LlmSettings
) -> Provider | None:
    """The provider of a stored choice, or None when it cannot be built (no key, bad key file).

    Decrypts the key only here, in memory, for the one request.
    """
    box: SecretBox | None = app.state.secretbox
    key: str | None = None
    if row.api_key_enc is not None:
        key = box.decrypt(row.api_key_enc) if box is not None else None
        if key is None:
            return None
    elif preset.kind == "anthropic":
        return None
    factory: ProviderFactory = app.state.provider_factory
    try:
        built = factory(preset, row.model, row.base_url, key, settings)
    except ProviderError:
        return None
    # D-149 item 3: every cloud request passes the redaction gate, whatever the call site.
    return gate(built) if is_cloud(preset, row.base_url) else built


def _model_ref(
    preset: Preset, row: LlmSettings, settings: Settings, locale: i18n.Locale = i18n.DEFAULT_LOCALE
) -> ModelUsed:
    label, _ = _provider_text(preset, locale)
    if preset.kind == "local":
        return ModelUsed(provider_id=preset.id, label=label, model=settings.llm_model)
    return ModelUsed(provider_id=preset.id, label=label, model=row.model or preset.default_model)


def _fallback_reason(app: Any, preset: Preset, row: LlmSettings) -> str | None:
    """Why a non-local choice cannot be used (None when it can); same checks as `/chat`."""
    cloud = is_cloud(preset, row.base_url)
    if cloud and not row.consent_cloud:
        return "consent_required"
    if cloud and app.state.secretbox is None:
        return "cloud_disabled"
    if row.api_key_enc is None and preset.kind == "anthropic":
        return "no_key"
    return None


def active_choice(
    app: Any, settings: Settings, row: LlmSettings, locale: i18n.Locale = i18n.DEFAULT_LOCALE
) -> ActiveOut:
    """The provider and model `/chat` would use for these settings (no provider is built)."""
    local = PRESETS[0]
    preset = get_preset(row.provider)
    if preset is None or preset.kind == "local":
        ref = _model_ref(local, row, settings, locale)
        return ActiveOut(
            provider_id=ref.provider_id,
            label=ref.label,
            model=ref.model,
            cloud=False,
            selected_provider_id=local.id if preset is None else preset.id,
            cloud_general_available=settings.chat_cloud_general,
            fallback_reason=None if preset is not None else "unknown_provider",
        )
    reason = _fallback_reason(app, preset, row)
    if reason is not None:
        ref = _model_ref(local, row, settings, locale)
        return ActiveOut(
            provider_id=ref.provider_id,
            label=ref.label,
            model=ref.model,
            cloud=False,
            selected_provider_id=preset.id,
            cloud_general_available=settings.chat_cloud_general,
            fallback_reason=reason,
        )
    ref = _model_ref(preset, row, settings, locale)
    return ActiveOut(
        provider_id=ref.provider_id,
        label=ref.label,
        model=ref.model,
        cloud=is_cloud(preset, row.base_url),
        selected_provider_id=preset.id,
        cloud_general_available=settings.chat_cloud_general,
        fallback_reason=None,
    )


def chat_provider(
    app: Any, settings: Settings, caller: str
) -> tuple[Provider | None, frozenset[str], ModelUsed | None]:
    """The caller's own provider for /chat, the tool names to withhold from it and its label.

    (None, (), None) means: use the server default (operator, device, local choice, or a cloud
    choice that lacks consent, the master key or a usable key).
    """
    if not is_user(caller):
        return None, frozenset(), None
    accounts: AccountStore = app.state.accounts
    row = LlmSettingsStore(accounts).get(username_of(caller))
    preset = get_preset(row.provider)
    if preset is None or preset.kind == "local":
        return None, frozenset(), None
    cloud = is_cloud(preset, row.base_url)
    if cloud and not row.consent_cloud:
        return None, frozenset(), None
    if cloud and app.state.secretbox is None:
        return None, frozenset(), None
    provider = build_for_user(app, settings, preset, row)
    if provider is None:
        return None, frozenset(), None
    return provider, withheld_tools(cloud, row.allow_position), _model_ref(preset, row, settings)


def chat_researcher(app: Any, caller: str, primary: Provider | None) -> WebResearcher | None:
    """The caller's provider as the explain-mode web researcher (D-131 item 4), else None.

    Only for a user whose own Anthropic provider is in use for this request (`primary`, built by
    `chat_provider`) and who turned `consent_web_research` on. Every other case (operator or
    device token, local model, any other provider, consent off) keeps today's requests.
    """
    if primary is None or not is_user(caller) or not isinstance(primary, WebResearcher):
        return None
    accounts: AccountStore = app.state.accounts
    row = LlmSettingsStore(accounts).get(username_of(caller))
    preset = get_preset(row.provider)
    if preset is None or preset.kind != "anthropic" or not row.consent_web_research:
        return None
    return primary


def chat_general_prefs(app: Any, caller: str) -> tuple[bool, bool]:
    """(cloud_general, full_numbers) of the caller's own settings; (False, False) for any other
    principal. The server flag `chat_cloud_general` is the master switch, applied by the chat
    service: both must be on before a general question leaves the server (D-149)."""
    if not is_user(caller):
        return False, False
    accounts: AccountStore = app.state.accounts
    row = LlmSettingsStore(accounts).get(username_of(caller))
    return row.cloud_general, row.full_numbers
