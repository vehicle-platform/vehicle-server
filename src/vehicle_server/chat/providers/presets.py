"""Provider presets (D-124 item 2): they only fill the base URL; pure data, no imports.

Every base URL below was checked against the provider's official documentation on
2026-11-25. Default models are left empty unless the docs name a current general chat model
the platform may rely on: the rider picks one from the provider's models list instead.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

Kind = Literal["local", "anthropic", "openai_compatible"]


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    kind: Kind
    cloud: bool
    base_url: str | None
    default_model: str | None
    has_models_endpoint: bool
    data_note: str


def _cloud_note(who: str, where: str) -> str:
    return (
        f"The question and the ride data it needs (tool results, no position unless allowed) "
        f"are sent to {who} ({where}) with your own API key."
    )


PRESETS: tuple[Preset, ...] = (
    Preset(
        "local",
        "Local model",
        "local",
        False,
        None,
        None,
        True,
        "Runs on this server (llama-server); nothing leaves your own servers.",
    ),
    Preset(
        "anthropic",
        "Anthropic Claude",
        "anthropic",
        True,
        "https://api.anthropic.com",
        "claude-opus-5-5",
        True,
        _cloud_note("Anthropic", "USA"),
    ),
    Preset(
        "openrouter",
        "OpenRouter",
        "openai_compatible",
        True,
        "https://openrouter.ai/api/v1",
        None,
        True,
        _cloud_note("OpenRouter, which forwards it to the model's own host", "USA / varies"),
    ),
    Preset(
        "google-gemini",
        "Google Gemini",
        "openai_compatible",
        True,
        "https://generativelanguage.googleapis.com/v1beta/openai",
        None,
        True,
        _cloud_note("Google", "global"),
    ),
    Preset(
        "openai",
        "OpenAI",
        "openai_compatible",
        True,
        "https://api.openai.com/v1",
        None,
        True,
        _cloud_note("OpenAI", "USA"),
    ),
    Preset(
        "deepseek",
        "DeepSeek",
        "openai_compatible",
        True,
        "https://api.deepseek.com",
        None,
        True,
        _cloud_note("DeepSeek", "China"),
    ),
    Preset(
        "moonshot",
        "Moonshot Kimi",
        "openai_compatible",
        True,
        "https://api.moonshot.ai/v1",
        None,
        False,
        _cloud_note("Moonshot AI", "China / international endpoint"),
    ),
    Preset(
        "zhipu",
        "Zhipu Z.AI GLM",
        "openai_compatible",
        True,
        "https://api.z.ai/api/paas/v4",
        None,
        False,
        _cloud_note("Zhipu / Z.AI", "China / international endpoint"),
    ),
    Preset(
        "mistral",
        "Mistral",
        "openai_compatible",
        True,
        "https://api.mistral.ai/v1",
        None,
        True,
        _cloud_note("Mistral AI", "France / EU"),
    ),
    Preset(
        "groq",
        "Groq",
        "openai_compatible",
        True,
        "https://api.groq.com/openai/v1",
        None,
        True,
        _cloud_note("Groq", "USA"),
    ),
    Preset(
        "ollama",
        "Ollama (local network)",
        "openai_compatible",
        False,
        "http://127.0.0.1:11434/v1",
        None,
        True,
        "Runs on this server or your own network; nothing leaves your own servers.",
    ),
    Preset(
        "custom",
        "Custom OpenAI-compatible URL",
        "openai_compatible",
        True,
        None,
        None,
        True,
        "Sent to the URL you enter. A public host counts as a cloud provider; a loopback or "
        "private-network host does not.",
    ),
)

_BY_ID = {preset.id: preset for preset in PRESETS}


def get_preset(provider_id: str) -> Preset | None:
    return _BY_ID.get(provider_id)


def is_local_host(host: str) -> bool:
    """Loopback or private-LAN (RFC 1918 / link-local / ULA) host, or a bare `localhost`."""
    host = host.lower().rstrip(".")
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


class InvalidBaseUrl(ValueError):
    """The custom base URL is malformed or plain http to a public host."""


def check_custom_url(url: str) -> str:
    """https, or plain http only to a loopback / private-LAN host; returns it without slash."""
    url = url.strip()
    if any(c.isspace() or not c.isprintable() for c in url):
        raise InvalidBaseUrl("base_url must not contain spaces or control characters")
    try:
        parts = urlsplit(url)
        _ = parts.port  # parsed on access; the HTTP client would only fail at the first request
    except ValueError:
        raise InvalidBaseUrl("base_url has an invalid host or port") from None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
        raise InvalidBaseUrl("base_url must be an http(s) URL without credentials")
    if parts.query or parts.fragment:
        raise InvalidBaseUrl("base_url must not carry a query or fragment")
    if parts.scheme == "http" and not is_local_host(parts.hostname):
        raise InvalidBaseUrl("base_url must use https unless the host is loopback or private")
    return url.rstrip("/")


def is_cloud(preset: Preset, base_url: str | None) -> bool:
    """Whether data would leave the user's own network (custom: decided by the host)."""
    if preset.id != "custom":
        return preset.cloud
    host = urlsplit(base_url or "").hostname
    return not (host and is_local_host(host))
