"""The per-request conversation context (D-128); a light module so `session.py` stays free of
the optional `chat` extra."""

from __future__ import annotations

from dataclasses import dataclass, field

from vehicle_server.chat import memorycmd
from vehicle_server.chat import state as convstate


@dataclass
class Carry:
    """What one request knows about its conversation (D-128): built by the API layer from the
    store for a stored chat, left empty for a temporary chat or a non-user token."""

    state: convstate.ConvState = field(default_factory=convstate.ConvState)
    turns: list[tuple[str, str]] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    memory: memorycmd.StoreMemory | None = None  # None: facts cannot be saved
    temporary: bool = False
    user: str | None = None  # the signed-in user (answer cache owner, T81); None: no caching
    conversation_id: str | None = None  # the stored conversation this request continues
