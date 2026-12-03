"""Per-user assistant provider settings (D-124), stored in `auth.sqlite` (`user_llm_settings`).

The API key is held only as Fernet ciphertext plus its last four characters (`key_hint`); this
module never sees a plaintext key except in the `put` argument the caller encrypts first.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace

from vehicle_server.accounts import AccountStore, UnknownUserError

KEEP = object()  # sentinel for "leave the stored key as it is"


@dataclass(frozen=True)
class LlmSettings:
    provider: str = "local"
    model: str | None = None
    base_url: str | None = None
    api_key_enc: str | None = None
    key_hint: str | None = None
    consent_cloud: bool = False
    allow_position: bool = False
    updated_utc: str | None = None
    consent_web_research: bool = False  # D-131 item 4: cited web search, Anthropic only
    cloud_general: bool = False  # D-149: general questions may go to the cloud (default off)
    full_numbers: bool = False  # D-149: lone decimals are not redacted toward the cloud


class LlmSettingsStore:
    def __init__(self, accounts: AccountStore) -> None:
        self._accounts = accounts

    def get(self, username: str) -> LlmSettings:
        """The stored settings; the default (local, no key) when nothing was saved."""
        with self._accounts.reader() as conn:
            if conn is None:
                return LlmSettings()
            try:
                row = conn.execute(
                    "SELECT s.* FROM user_llm_settings s JOIN users u ON u.id = s.user_id "
                    "WHERE u.username = ?",
                    (username,),
                ).fetchone()
            except sqlite3.OperationalError:  # database from before D-124, never written since
                return LlmSettings()
        if row is None:
            return LlmSettings()
        return LlmSettings(
            provider=row["provider"],
            model=row["model"],
            base_url=row["base_url"],
            api_key_enc=row["api_key_enc"],
            key_hint=row["key_hint"],
            consent_cloud=bool(row["consent_cloud"]),
            allow_position=bool(row["allow_position"]),
            updated_utc=row["updated_utc"],
            # a database from before D-131 item 4 that no write has migrated yet: off
            consent_web_research=bool(row["consent_web_research"])
            if "consent_web_research" in row.keys()
            else False,
            cloud_general=bool(row["cloud_general"]) if "cloud_general" in row.keys() else False,
            full_numbers=bool(row["full_numbers"]) if "full_numbers" in row.keys() else False,
        )

    def put(
        self,
        username: str,
        settings: LlmSettings,
        api_key_enc: object = KEEP,
        key_hint: str | None = None,
    ) -> LlmSettings:
        """Replaces the row. `api_key_enc`: KEEP = unchanged, None = delete, str = ciphertext."""
        with self._accounts.transaction() as conn:
            found = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
            if found is None:
                raise UnknownUserError(f"no such user: {username}")
            old = conn.execute(
                "SELECT api_key_enc, key_hint FROM user_llm_settings WHERE user_id = ?",
                (found["id"],),
            ).fetchone()
            if api_key_enc is KEEP:
                enc = old["api_key_enc"] if old else None
                hint = old["key_hint"] if old else None
            else:
                enc = api_key_enc if isinstance(api_key_enc, str) else None
                hint = key_hint if enc else None
            now = self._accounts.now_iso()
            conn.execute(
                "INSERT INTO user_llm_settings (user_id, provider, model, base_url, api_key_enc, "
                "key_hint, consent_cloud, allow_position, updated_utc, consent_web_research, "
                "cloud_general, full_numbers) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET provider=excluded.provider, "
                "model=excluded.model, base_url=excluded.base_url, "
                "api_key_enc=excluded.api_key_enc, key_hint=excluded.key_hint, "
                "consent_cloud=excluded.consent_cloud, allow_position=excluded.allow_position, "
                "updated_utc=excluded.updated_utc, "
                "consent_web_research=excluded.consent_web_research, "
                "cloud_general=excluded.cloud_general, full_numbers=excluded.full_numbers",
                (
                    found["id"],
                    settings.provider,
                    settings.model,
                    settings.base_url,
                    enc,
                    hint,
                    int(settings.consent_cloud),
                    int(settings.allow_position),
                    now,
                    int(settings.consent_web_research),
                    int(settings.cloud_general),
                    int(settings.full_numbers),
                ),
            )
        return replace(settings, api_key_enc=enc, key_hint=hint, updated_utc=now)
