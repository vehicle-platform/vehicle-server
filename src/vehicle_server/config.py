"""Runtime configuration, read from the environment (12-factor style)."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from vehicle_server.auth import OPERATOR, load_device_entries

ToolGrammarMode = Literal["auto", "on", "off"]
TOOL_GRAMMAR_MODES: tuple[ToolGrammarMode, ...] = ("auto", "on", "off")


def tool_grammar_flag(mode: ToolGrammarMode) -> bool | None:
    """`auto` -> None (llama-server only), `on` -> True, `off` -> False."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    return None


def _parse_tool_grammar(raw: str) -> ToolGrammarMode:
    value = raw.strip().lower() or "auto"
    for mode in TOOL_GRAMMAR_MODES:
        if value == mode:
            return mode
    raise ValueError("VEHICLE_LLM_TOOL_GRAMMAR must be one of auto, on, off")


@dataclass(frozen=True)
class MqttEndpoint:
    host: str
    port: int
    tls: bool


def parse_mqtt_url(url: str) -> MqttEndpoint:
    """`mqtt://host[:1883]` (plain) or `mqtts://host[:8883]` (TLS)."""
    parts = urlsplit(url)
    if parts.scheme not in ("mqtt", "mqtts") or not parts.hostname:
        raise ValueError("VEHICLE_MQTT_URL must look like mqtt://host:1883 or mqtts://host:8883")
    tls = parts.scheme == "mqtts"
    return MqttEndpoint(parts.hostname, parts.port or (8883 if tls else 1883), tls)


def check_llm_url(url: str, allow_insecure_http: bool = False) -> str:
    """The LLM base URL: https, or plain http only to a loopback host (D-121).

    Mirrors vehicle-mcp's insecure-http rule. Plain http to another host needs the explicit
    `VEHICLE_LLM_ALLOW_INSECURE_HTTP=1`, because the ride questions and results travel in it.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("VEHICLE_LLM_URL must be a valid http:// or https:// URL")
    if parts.scheme == "http" and not allow_insecure_http and not _is_loopback(parts.hostname):
        raise ValueError(
            "VEHICLE_LLM_URL uses plain http:// to a non-loopback host; use https://, or set "
            "VEHICLE_LLM_ALLOW_INSECURE_HTTP=1 if the network path is trusted"
        )
    return url.strip().rstrip("/")


def parse_trusted_proxies(value: str) -> frozenset[str]:
    """`VEHICLE_TRUSTED_PROXIES`: comma-separated IP addresses (normalised); empty = none."""
    out: set[str] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            out.add(str(ipaddress.ip_address(item)))
        except ValueError:
            raise ValueError(
                "VEHICLE_TRUSTED_PROXIES must be comma-separated IP addresses"
            ) from None
    return frozenset(out)


def _is_loopback(host: str) -> bool:
    if host.lower() in {"localhost", "localhost."}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class BreakerConfig:
    """LLM circuit breaker (T82); see `chat/breaker.py`. `enabled=False` is a pass-through."""

    enabled: bool = True
    failures: int = 5  # consecutive failed calls that open the breaker
    window_s: float = 60.0  # error-rate window
    error_rate: float = 0.5  # open at this failure share of the window (0 = rule off)
    min_calls: int = 10  # calls in the window before the error rate counts
    cooldown_s: float = 30.0  # open time before one probe call is let through
    call_timeout_s: float = 30.0  # hard deadline of one provider call (a whole stream too)


@dataclass(frozen=True)
class AnswerCacheConfig:
    """Per-user cache of LLM-phrased answers (T81); see `chat/answercache.py`."""

    enabled: bool = True
    ride_ttl_s: float = 86400.0  # answers on a finished ride's stored data
    live_ttl_s: float = 30.0  # answers on live or changing data (listings, live values)
    live_stale_s: float = 5.0  # a live value older than this is never cached or served
    max_entries: int = 200  # per user, least recently used evicted first


@dataclass(frozen=True)
class IntentConfig:
    """Embedding intent stage (T53); see `chat/intent.py`. `enabled=False` (the default) leaves
    the routing path unchanged."""

    enabled: bool = False
    url: str = "http://127.0.0.1:8082"  # llama-server started with --embedding --pooling mean
    # Tuned on the dev set only (2026-12-16, embeddinggemma-300M Q8_0); never on the held-out set.
    threshold: float = 0.55  # minimum cosine similarity of the best intent
    margin: float = 0.02  # minimum lead of the best intent over the runner-up
    timeout_s: float = 2.0  # one question's embedding call; a slower server falls through
    # Task prefix of the default model (embeddinggemma); set it empty for a model without one.
    prefix: str = "task: classification | query: "


def _env_number(name: str, default: float, *, minimum: float, kind: type = float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        value = kind(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be a number") from None
    if not value >= minimum:
        raise ValueError(f"{name} must be at least {minimum:g}")
    return value


def _parse_breaker() -> BreakerConfig:
    d = BreakerConfig()
    rate = _env_number("VEHICLE_LLM_BREAKER_ERROR_RATE", d.error_rate, minimum=0.0)
    if rate > 1:
        raise ValueError("VEHICLE_LLM_BREAKER_ERROR_RATE must be at most 1")
    return BreakerConfig(
        enabled=os.environ.get("VEHICLE_LLM_BREAKER_ENABLED") != "0",
        failures=int(_env_number("VEHICLE_LLM_BREAKER_FAILURES", d.failures, minimum=1, kind=int)),
        window_s=_env_number("VEHICLE_LLM_BREAKER_WINDOW_S", d.window_s, minimum=1.0),
        error_rate=rate,
        min_calls=int(
            _env_number("VEHICLE_LLM_BREAKER_MIN_CALLS", d.min_calls, minimum=1, kind=int)
        ),
        cooldown_s=_env_number("VEHICLE_LLM_BREAKER_COOLDOWN_S", d.cooldown_s, minimum=1.0),
        call_timeout_s=_env_number(
            "VEHICLE_LLM_BREAKER_CALL_TIMEOUT_S", d.call_timeout_s, minimum=1.0
        ),
    )


def _parse_answer_cache() -> AnswerCacheConfig:
    d = AnswerCacheConfig()
    p = "VEHICLE_CHAT_ANSWER_CACHE_"
    return AnswerCacheConfig(
        enabled=os.environ.get(p + "ENABLED") != "0",
        ride_ttl_s=_env_number(p + "RIDE_TTL_S", d.ride_ttl_s, minimum=1.0),
        live_ttl_s=_env_number(p + "LIVE_TTL_S", d.live_ttl_s, minimum=1.0),
        live_stale_s=_env_number(p + "LIVE_STALE_S", d.live_stale_s, minimum=0.0),
        max_entries=int(_env_number(p + "MAX_ENTRIES", d.max_entries, minimum=1, kind=int)),
    )


def _parse_intent(allow_insecure: bool) -> IntentConfig:
    d = IntentConfig()
    p = "VEHICLE_CHAT_INTENT_"
    enabled = os.environ.get(p + "ENABLED") == "1"
    url = os.environ.get(p + "URL") or d.url
    if enabled:
        url = check_llm_url(url, allow_insecure)  # same rule as the LLM endpoints
    threshold = _env_number(p + "THRESHOLD", d.threshold, minimum=-1.0)
    if threshold > 1:
        raise ValueError(p + "THRESHOLD must be at most 1")
    return IntentConfig(
        enabled=enabled,
        url=url,
        threshold=threshold,
        margin=_env_number(p + "MARGIN", d.margin, minimum=0.0),
        timeout_s=_env_number(p + "TIMEOUT_S", d.timeout_s, minimum=0.05),
        prefix=os.environ.get(p + "PREFIX", d.prefix),
    )


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    api_token: str | None
    max_upload_mb: int
    live_source: str = "none"
    # Demo shaping of the mock live source (D-129): normal | overheat | weak-charging | dropout,
    # and the device id the mock's samples are attributed to (None: operator-only visibility).
    live_mock_scenario: str = "normal"
    live_mock_device_id: str | None = None
    cors_origins: tuple[str, ...] = ()
    # (device_id, token) pairs from VEHICLE_DEVICE_TOKENS_FILE, read once at startup (D-077).
    device_tokens: tuple[tuple[str, str], ...] = ()
    # Device ids with the `reader` role (read every device's data, never upload).
    reader_ids: frozenset[str] = frozenset()
    # D-109: live MQTT subscriber, off unless VEHICLE_MQTT_URL is set. The credential defaults
    # to the operator login (`operator` + VEHICLE_API_TOKEN) that mqtt-render puts in the ACL.
    mqtt_url: str | None = None
    mqtt_username: str | None = None
    mqtt_password: str | None = None
    # D-121: rider assistant POST /chat, off unless VEHICLE_CHAT_ENABLED=1 (needs the `chat` extra).
    chat_enabled: bool = False
    llm_url: str = "http://127.0.0.1:8081/v1"
    llm_model: str = "local"
    # T52: optional separate endpoint/model for LLM tool choice (default None = off, uses llm_url).
    llm_router_url: str | None = None
    llm_router_model: str | None = None
    llm_timeout_s: float = 20.0
    llm_allow_insecure_http: bool = False
    llm_tool_grammar: ToolGrammarMode = "auto"
    llm_breaker: BreakerConfig = BreakerConfig()
    chat_answer_cache: AnswerCacheConfig = AnswerCacheConfig()
    # T53: embedding intent stage between the keyword router and the LLM (default off).
    chat_intent: IntentConfig = IntentConfig()
    mcp_command: str = "vehicle-mcp"
    chat_self_url: str = "http://127.0.0.1:8000"
    chat_rate_per_min: int = 10
    # D-128 item 3: token budgets of the LLM prompt tiers, `key=value,...` overrides
    # (prefix, state, turns, memory, question_result, output, window, turn_count).
    chat_budget_local: str | None = None
    chat_budget_cloud: str | None = None
    # T72: send phrasing history as append-only user/assistant messages (default off).
    chat_history_messages: bool = False
    # D-131 item 3: smallest model (billions of parameters) that may write the explanation as
    # free prose; a smaller or unsized local model gets the fixed template (D-137).
    explain_prose_min_b: float = 4.0
    # D-149 item 2: general-knowledge questions go to the user's cloud provider. OFF by default
    # until Q-046 (the cloud host) is decided; every cloud request passes the redaction gate.
    chat_cloud_general: bool = False
    # D-149 item 2 (amended): the local model may answer a general question best-effort when the
    # cloud is unavailable, only through the guard (`chat/offline_general.py`). ON by default.
    chat_offline_general: bool = True
    chat_offline_general_max_chars: int = 400
    chat_offline_general_checks: str = "numbers,names"
    # D-122: login/register attempts per minute per username (per address: 4x, per vehicle: 2x).
    auth_rate_per_min: int = 5
    # D-124: master key file for the users' provider API keys (unset = cloud providers disabled)
    # and the proxy peer addresses whose `X-Forwarded-Proto: https` is believed.
    secret_key_file: Path | None = None
    trusted_proxies: frozenset[str] = frozenset()
    # Flutter web build served read-only at /app (no auth: static files hold no data).
    web_app_dir: Path | None = None
    # D-153: largest accepted Android release APK (`POST /app-releases/android`).
    max_apk_mb: int = 150

    @property
    def max_apk_bytes(self) -> int:
        return self.max_apk_mb * 1024 * 1024

    @property
    def app_releases_dir(self) -> Path:
        return self.data_dir / "app_releases"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def auth_db_path(self) -> Path:
        return self.data_dir / "auth.sqlite"

    @property
    def chat_db_path(self) -> Path:
        return self.data_dir / "chat.sqlite"

    @property
    def notifications_db_path(self) -> Path:
        return self.data_dir / "notifications.sqlite"

    @property
    def index_db_path(self) -> Path:
        return self.data_dir / "index.sqlite"


def load_settings() -> Settings:
    data_dir = Path(os.environ.get("VEHICLE_DATA_DIR", "./data")).resolve()
    api_token = os.environ.get("VEHICLE_API_TOKEN") or None
    max_upload_mb = int(os.environ.get("VEHICLE_MAX_UPLOAD_MB", "100"))
    live_source = os.environ.get("VEHICLE_LIVE_SOURCE", "none")
    mock_scenario = os.environ.get("VEHICLE_LIVE_MOCK_SCENARIO", "normal") or "normal"
    from vehicle_server.mock_stream import SCENARIOS

    if mock_scenario not in SCENARIOS:
        raise ValueError(f"VEHICLE_LIVE_MOCK_SCENARIO must be one of {', '.join(SCENARIOS)}")
    cors_origins = tuple(
        o.strip() for o in os.environ.get("VEHICLE_CORS_ORIGINS", "").split(",") if o.strip()
    )
    tokens_file = os.environ.get("VEHICLE_DEVICE_TOKENS_FILE") or None
    device_tokens, reader_ids = (
        load_device_entries(Path(tokens_file)) if tokens_file else ((), frozenset())
    )
    mqtt_url = os.environ.get("VEHICLE_MQTT_URL") or None
    if mqtt_url is not None:
        parse_mqtt_url(mqtt_url)  # fail at startup on a malformed URL
    mqtt_username = os.environ.get("VEHICLE_MQTT_USERNAME") or (OPERATOR if mqtt_url else None)
    mqtt_password = os.environ.get("VEHICLE_MQTT_PASSWORD") or (api_token if mqtt_url else None)
    chat_enabled = os.environ.get("VEHICLE_CHAT_ENABLED") == "1"
    raw_history = os.environ.get("VEHICLE_CHAT_HISTORY_MESSAGES", "").strip()
    if raw_history not in ("", "0", "1"):
        raise ValueError("VEHICLE_CHAT_HISTORY_MESSAGES must be '0' or '1'")
    chat_history_messages = raw_history == "1"
    allow_insecure = os.environ.get("VEHICLE_LLM_ALLOW_INSECURE_HTTP") == "1"
    llm_tool_grammar = _parse_tool_grammar(os.environ.get("VEHICLE_LLM_TOOL_GRAMMAR", "auto"))
    llm_url = os.environ.get("VEHICLE_LLM_URL") or Settings.llm_url
    llm_router_url = os.environ.get("VEHICLE_LLM_ROUTER_URL") or None
    llm_router_model = os.environ.get("VEHICLE_LLM_ROUTER_MODEL") or None
    if llm_router_model is not None and llm_router_url is None:
        raise ValueError("VEHICLE_LLM_ROUTER_MODEL needs VEHICLE_LLM_ROUTER_URL")
    if chat_enabled:
        llm_url = check_llm_url(llm_url, allow_insecure)  # fail at startup on an unsafe URL
        if llm_router_url is not None:
            llm_router_url = check_llm_url(llm_router_url, allow_insecure)
    rate = int(os.environ.get("VEHICLE_CHAT_RATE_PER_MIN", Settings.chat_rate_per_min))
    if rate < 1:
        raise ValueError("VEHICLE_CHAT_RATE_PER_MIN must be at least 1")
    explain_min_b = float(
        os.environ.get("VEHICLE_EXPLAIN_PROSE_MIN_B", Settings.explain_prose_min_b)
    )
    if not explain_min_b > 0:
        raise ValueError("VEHICLE_EXPLAIN_PROSE_MIN_B must be a positive number")
    auth_rate = int(os.environ.get("VEHICLE_AUTH_RATE_PER_MIN", Settings.auth_rate_per_min))
    if auth_rate < 1:
        raise ValueError("VEHICLE_AUTH_RATE_PER_MIN must be at least 1")
    max_apk_mb = int(os.environ.get("VEHICLE_MAX_APK_MB", Settings.max_apk_mb))
    if max_apk_mb < 1:
        raise ValueError("VEHICLE_MAX_APK_MB must be at least 1")
    web_dir = os.environ.get("VEHICLE_WEB_APP_DIR")
    secret_key_file = os.environ.get("VEHICLE_SECRET_KEY_FILE")
    trusted_proxies = parse_trusted_proxies(os.environ.get("VEHICLE_TRUSTED_PROXIES", ""))
    return Settings(
        data_dir=data_dir,
        api_token=api_token,
        max_upload_mb=max_upload_mb,
        live_source=live_source,
        live_mock_scenario=mock_scenario,
        live_mock_device_id=os.environ.get("VEHICLE_LIVE_MOCK_DEVICE_ID") or None,
        cors_origins=cors_origins,
        device_tokens=device_tokens,
        reader_ids=reader_ids,
        mqtt_url=mqtt_url,
        mqtt_username=mqtt_username,
        mqtt_password=mqtt_password,
        chat_enabled=chat_enabled,
        llm_url=llm_url,
        llm_model=os.environ.get("VEHICLE_LLM_MODEL") or Settings.llm_model,
        llm_router_url=llm_router_url,
        llm_router_model=llm_router_model,
        llm_timeout_s=float(os.environ.get("VEHICLE_LLM_TIMEOUT_S", Settings.llm_timeout_s)),
        llm_allow_insecure_http=allow_insecure,
        llm_tool_grammar=llm_tool_grammar,
        llm_breaker=_parse_breaker(),
        chat_answer_cache=_parse_answer_cache(),
        chat_intent=_parse_intent(allow_insecure),
        mcp_command=os.environ.get("VEHICLE_MCP_COMMAND") or Settings.mcp_command,
        chat_self_url=os.environ.get("VEHICLE_CHAT_SELF_URL") or Settings.chat_self_url,
        chat_rate_per_min=rate,
        chat_budget_local=os.environ.get("VEHICLE_CHAT_BUDGET_LOCAL") or None,
        chat_budget_cloud=os.environ.get("VEHICLE_CHAT_BUDGET_CLOUD") or None,
        chat_history_messages=chat_history_messages,
        chat_cloud_general=os.environ.get("VEHICLE_CHAT_CLOUD_GENERAL") == "1",
        chat_offline_general=os.environ.get("VEHICLE_CHAT_OFFLINE_GENERAL") != "0",
        chat_offline_general_max_chars=int(
            os.environ.get("VEHICLE_CHAT_OFFLINE_GENERAL_MAX_CHARS")
            or Settings.chat_offline_general_max_chars
        ),
        chat_offline_general_checks=os.environ.get("VEHICLE_CHAT_OFFLINE_GENERAL_CHECKS")
        or Settings.chat_offline_general_checks,
        explain_prose_min_b=explain_min_b,
        auth_rate_per_min=auth_rate,
        web_app_dir=Path(web_dir) if web_dir else None,
        max_apk_mb=max_apk_mb,
        secret_key_file=Path(secret_key_file) if secret_key_file else None,
        trusted_proxies=trusted_proxies,
    )
