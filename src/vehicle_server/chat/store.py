"""Stored rider conversations (D-128 item 1): `chat.sqlite` under the data directory, 0600.

Tables: `conversations`, `messages`, `conversation_state`, `user_memory`, `answer_cache` (T81,
see `answercache.py`; cleared with the user's conversations and memory), plus an FTS5 index
over message text (a LIKE search when this SQLite build has no FTS5). Every query is scoped
to one user (D-122): a user never sees another user's rows. A temporary chat never reaches
this module. One short-lived connection per call, like `accounts.py`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vehicle_server.chat.policy import UNTRUSTED_TEXT_TOOLS, WITHHELD_ANSWER

TITLE_MAX = 80
MAX_RESULT_JSON = 8000  # a larger tool result is stored as a reference note instead
MAX_MEMORY_FACTS = 50
MAX_MEMORY_VALUE = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user TEXT NOT NULL,
    title TEXT NOT NULL,
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'normal' CHECK (mode IN ('normal', 'temporary'))
);
CREATE INDEX IF NOT EXISTS conversations_user ON conversations (user, updated DESC);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text TEXT NOT NULL,
    tool_name TEXT,
    tool_arguments TEXT,
    tool_result TEXT,
    model TEXT,
    source TEXT,
    elapsed_ms INTEGER,
    created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_conv ON messages (conversation_id, id);
CREATE TABLE IF NOT EXISTS conversation_state (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations (id) ON DELETE CASCADE,
    last_session_id TEXT,
    last_ride_date TEXT,
    last_signal TEXT,
    last_metric TEXT,
    last_topic TEXT,
    last_tool TEXT,
    last_arguments TEXT,
    last_range TEXT
);
CREATE TABLE IF NOT EXISTS user_memory (
    user TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    PRIMARY KEY (user, key)
);
CREATE TABLE IF NOT EXISTS answer_cache (
    user TEXT NOT NULL,
    key TEXT NOT NULL,
    answer TEXT NOT NULL,
    model TEXT,
    conversation_id TEXT REFERENCES conversations (id) ON DELETE CASCADE,
    created REAL NOT NULL,
    expires REAL NOT NULL,
    used REAL NOT NULL,
    PRIMARY KEY (user, key)
);
"""

_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    text, content='messages', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts (rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts (messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def make_title(question: str) -> str:
    """The first question, whitespace collapsed and trimmed."""
    text = " ".join(question.split())
    return text if len(text) <= TITLE_MAX else text[: TITLE_MAX - 1].rstrip() + "…"


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    created: str
    updated: str
    mode: str


@dataclass(frozen=True)
class StoredMessage:
    id: int
    role: str
    text: str
    tool_name: str | None
    tool_arguments: dict[str, Any] | None
    tool_result: Any
    model: dict[str, Any] | None
    source: str | None
    elapsed_ms: int | None
    created: str


@dataclass(frozen=True)
class MemoryFact:
    key: str
    value: str
    created: str
    updated: str


@dataclass(frozen=True)
class SearchHit:
    conversation_id: str
    title: str
    message_id: int | None
    role: str | None
    snippet: str
    created: str


class MemoryFullError(Exception):
    """The user already holds MAX_MEMORY_FACTS facts."""


class ChatStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fts: bool | None = None

    # -- connections

    def exists(self) -> bool:
        return self.path.is_file()

    def _create_file(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        os.chmod(self.path, 0o600)

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection | None]:
        if not self.exists():
            yield None
            return
        conn = self._open()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        if not self.exists():
            self._create_file()
        conn = self._open()
        try:
            conn.executescript(_SCHEMA)
            if self._fts is None:
                try:
                    conn.executescript(_FTS)
                    self._fts = True
                except sqlite3.OperationalError:
                    self._fts = False  # no FTS5 in this build: search degrades to LIKE
            elif self._fts:
                conn.executescript(_FTS)
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    @property
    def has_fts(self) -> bool:
        """True when the FTS5 index is in use (known after the first write or search)."""
        if self._fts is None:
            with self._read() as conn:
                if conn is None:
                    return False
                row = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'messages_fts'"
                ).fetchone()
                self._fts = row is not None
        return bool(self._fts)

    # -- conversations

    def create(self, user: str, title: str, mode: str = "normal") -> Conversation:
        now = _now()
        conv = Conversation(uuid.uuid4().hex, make_title(title), now, now, mode)
        with self._write() as conn:
            conn.execute(
                "INSERT INTO conversations (id, user, title, created, updated, mode) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (conv.id, user, conv.title, now, now, mode),
            )
        return conv

    def get(self, user: str, conversation_id: str) -> Conversation | None:
        with self._read() as conn:
            if conn is None:
                return None
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND user = ?", (conversation_id, user)
            ).fetchone()
        return _conv(row) if row else None

    def list_conversations(
        self, user: str, limit: int = 50, before: str | None = None
    ) -> list[Conversation]:
        """Newest first by `updated`; `before` is an `updated` timestamp (exclusive)."""
        with self._read() as conn:
            if conn is None:
                return []
            sql = "SELECT * FROM conversations WHERE user = ?"
            args: list[Any] = [user]
            if before is not None:
                sql += " AND updated < ?"
                args.append(before)
            rows = conn.execute(sql + " ORDER BY updated DESC, id DESC LIMIT ?", (*args, limit))
            return [_conv(r) for r in rows.fetchall()]

    def rename(self, user: str, conversation_id: str, title: str) -> Conversation | None:
        with self._write() as conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ? WHERE id = ? AND user = ?",
                (make_title(title), conversation_id, user),
            )
            if cur.rowcount == 0:
                return None
        return self.get(user, conversation_id)

    def delete(self, user: str, conversation_id: str) -> bool:
        if not self.exists():
            return False
        with self._write() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user = ?", (conversation_id, user)
            )
            return cur.rowcount > 0

    def delete_all(self, user: str) -> int:
        if not self.exists():
            return 0
        with self._write() as conn:
            conn.execute("DELETE FROM answer_cache WHERE user = ?", (user,))
            return conn.execute("DELETE FROM conversations WHERE user = ?", (user,)).rowcount

    # -- messages

    def add_message(
        self,
        conversation_id: str,
        role: str,
        text: str,
        *,
        tool_name: str | None = None,
        tool_arguments: dict[str, Any] | None = None,
        tool_result: Any = None,
        model: dict[str, Any] | None = None,
        source: str | None = None,
        elapsed_ms: int | None = None,
    ) -> int:
        result_json: str | None = None
        if tool_result is not None:
            raw = json.dumps(tool_result, ensure_ascii=False, default=str, separators=(",", ":"))
            result_json = (
                raw
                if len(raw) <= MAX_RESULT_JSON
                else json.dumps({"truncated": True, "chars": len(raw)})
            )
        now = _now()
        with self._write() as conn:
            cur = conn.execute(
                "INSERT INTO messages (conversation_id, role, text, tool_name, tool_arguments, "
                "tool_result, model, source, elapsed_ms, created) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    conversation_id,
                    role,
                    text,
                    tool_name,
                    None if tool_arguments is None else json.dumps(tool_arguments),
                    result_json,
                    None if model is None else json.dumps(model),
                    source,
                    elapsed_ms,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated = ? WHERE id = ?", (now, conversation_id)
            )
            return int(cur.lastrowid or 0)

    def messages(self, user: str, conversation_id: str) -> list[StoredMessage] | None:
        """None when the conversation is not this user's."""
        with self._read() as conn:
            if conn is None:
                return None
            if not conn.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND user = ?", (conversation_id, user)
            ).fetchone():
                return None
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
            ).fetchall()
        return [_message(r) for r in rows]

    def recent_pairs(self, conversation_id: str, count: int) -> list[tuple[str, str]]:
        """The last `count` (question, answer) exchanges, oldest first. An answer that quotes
        rider-written text (`policy.UNTRUSTED_TEXT_TOOLS`) comes back as a placeholder: these
        pairs feed later LLM prompts."""
        with self._read() as conn:
            if conn is None:
                return []
            rows = conn.execute(
                "SELECT role, text, tool_name FROM messages WHERE conversation_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (conversation_id, count * 2),
            ).fetchall()
        ordered = [
            (r["role"], WITHHELD_ANSWER if r["tool_name"] in UNTRUSTED_TEXT_TOOLS else r["text"])
            for r in reversed(rows)
        ]
        pairs: list[tuple[str, str]] = []
        pending: str | None = None
        for role, text in ordered:
            if role == "user":
                pending = text
            elif pending is not None:
                pairs.append((pending, text))
                pending = None
        return pairs

    # -- state

    def get_state(self, conversation_id: str) -> dict[str, Any]:
        with self._read() as conn:
            if conn is None:
                return {}
            row = conn.execute(
                "SELECT * FROM conversation_state WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
        return {k: row[k] for k in row.keys() if k != "conversation_id"} if row else {}

    def put_state(self, conversation_id: str, state: dict[str, Any]) -> None:
        columns = (
            "last_session_id",
            "last_ride_date",
            "last_signal",
            "last_metric",
            "last_topic",
            "last_tool",
            "last_arguments",
            "last_range",
        )
        with self._write() as conn:
            names = ", ".join(columns)
            conn.execute(
                f"INSERT OR REPLACE INTO conversation_state (conversation_id, {names}) "
                f"VALUES (?{', ?' * len(columns)})",
                (conversation_id, *(state.get(c) for c in columns)),
            )

    # -- search and export

    def search(self, user: str, query: str, limit: int = 20) -> list[SearchHit]:
        """Titles and message texts of this user's conversations that match `query`."""
        words = [w for w in "".join(c if c.isalnum() else " " for c in query).split() if w]
        if not words or not self.exists():
            return []
        hits: list[SearchHit] = []
        with self._read() as conn:
            if conn is None:
                return []
            if self.has_fts:
                match = " ".join(f'"{w}"*' for w in words)
                rows = conn.execute(
                    "SELECT m.id, m.conversation_id, m.role, m.created, c.title, "
                    "snippet(messages_fts, 0, '[', ']', '...', 12) AS snip "
                    "FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid "
                    "JOIN conversations c ON c.id = m.conversation_id "
                    "WHERE messages_fts MATCH ? AND c.user = ? ORDER BY m.id DESC LIMIT ?",
                    (match, user, limit),
                ).fetchall()
            else:
                clause = " AND ".join("m.text LIKE ? ESCAPE '\\'" for _ in words)
                like = [f"%{_escape(w)}%" for w in words]
                rows = conn.execute(
                    "SELECT m.id, m.conversation_id, m.role, m.created, c.title, m.text AS snip "
                    "FROM messages m JOIN conversations c ON c.id = m.conversation_id "
                    f"WHERE c.user = ? AND {clause} ORDER BY m.id DESC LIMIT ?",
                    (user, *like, limit),
                ).fetchall()
            for r in rows:
                hits.append(
                    SearchHit(
                        r["conversation_id"],
                        r["title"],
                        r["id"],
                        r["role"],
                        r["snip"][:200],
                        r["created"],
                    )
                )
            if len(hits) < limit:
                seen = {h.conversation_id for h in hits}
                clause = " AND ".join("title LIKE ? ESCAPE '\\'" for _ in words)
                like = [f"%{_escape(w)}%" for w in words]
                for r in conn.execute(
                    f"SELECT * FROM conversations WHERE user = ? AND {clause} "
                    "ORDER BY updated DESC LIMIT ?",
                    (user, *like, limit),
                ).fetchall():
                    if r["id"] not in seen and len(hits) < limit:
                        hits.append(
                            SearchHit(r["id"], r["title"], None, None, r["title"], r["updated"])
                        )
        return hits

    def export(self, user: str) -> dict[str, Any]:
        convs = self.list_conversations(user, limit=100000)
        out: list[dict[str, Any]] = []
        for conv in convs:
            msgs = self.messages(user, conv.id) or []
            out.append(
                {
                    "id": conv.id,
                    "title": conv.title,
                    "created": conv.created,
                    "updated": conv.updated,
                    "mode": conv.mode,
                    "messages": [_message_dict(m) for m in msgs],
                }
            )
        return {
            "exported": _now(),
            "conversations": out,
            "memory": [m.__dict__ for m in self.memory(user)],
        }

    # -- user memory

    def memory(self, user: str) -> list[MemoryFact]:
        with self._read() as conn:
            if conn is None:
                return []
            rows = conn.execute(
                "SELECT key, value, created, updated FROM user_memory WHERE user = ? ORDER BY key",
                (user,),
            ).fetchall()
        return [MemoryFact(r["key"], r["value"], r["created"], r["updated"]) for r in rows]

    def put_memory(self, user: str, key: str, value: str) -> MemoryFact:
        now = _now()
        with self._write() as conn:
            old = conn.execute(
                "SELECT created FROM user_memory WHERE user = ? AND key = ?", (user, key)
            ).fetchone()
            if old is None:
                count = conn.execute(
                    "SELECT COUNT(*) FROM user_memory WHERE user = ?", (user,)
                ).fetchone()[0]
                if count >= MAX_MEMORY_FACTS:
                    raise MemoryFullError
            created = old["created"] if old else now
            conn.execute(
                "INSERT OR REPLACE INTO user_memory (user, key, value, created, updated) "
                "VALUES (?,?,?,?,?)",
                (user, key, value[:MAX_MEMORY_VALUE], created, now),
            )
        return MemoryFact(key, value[:MAX_MEMORY_VALUE], created, now)

    def add_note(self, user: str, value: str) -> MemoryFact:
        """A fact saved by "remember that ..." under the next free `note_<n>` key."""
        taken = {m.key for m in self.memory(user)}
        n = 1
        while f"note_{n}" in taken:
            n += 1
        return self.put_memory(user, f"note_{n}", value)

    def delete_memory(self, user: str, key: str) -> bool:
        if not self.exists():
            return False
        with self._write() as conn:
            removed = conn.execute(
                "DELETE FROM user_memory WHERE user = ? AND key = ?", (user, key)
            ).rowcount
            if removed:
                conn.execute("DELETE FROM answer_cache WHERE user = ?", (user,))
            return removed > 0

    def clear_memory(self, user: str) -> int:
        if not self.exists():
            return 0
        with self._write() as conn:
            conn.execute("DELETE FROM answer_cache WHERE user = ?", (user,))
            return conn.execute("DELETE FROM user_memory WHERE user = ?", (user,)).rowcount

    # -- answer cache (T81)

    def answer_get(
        self, user: str, key: str, now: float
    ) -> tuple[str, dict[str, Any] | None] | None:
        """The unexpired cached answer and its model reference; refreshes its recency."""
        if not self.exists():
            return None
        with self._write() as conn:
            row = conn.execute(
                "SELECT answer, model, expires FROM answer_cache WHERE user = ? AND key = ?",
                (user, key),
            ).fetchone()
            if row is None:
                return None
            if row["expires"] <= now:
                conn.execute("DELETE FROM answer_cache WHERE user = ? AND key = ?", (user, key))
                return None
            conn.execute(
                "UPDATE answer_cache SET used = ? WHERE user = ? AND key = ?", (now, user, key)
            )
        return row["answer"], _loads(row["model"])

    def answer_put(
        self,
        user: str,
        key: str,
        answer: str,
        model: dict[str, Any] | None,
        *,
        now: float,
        ttl_s: float,
        max_entries: int,
        conversation_id: str | None = None,
    ) -> None:
        """Stores one answer, drops this user's expired rows, then evicts the least recently
        used rows beyond `max_entries`."""
        with self._write() as conn:
            exists = (
                conversation_id is not None
                and conn.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND user = ?", (conversation_id, user)
                ).fetchone()
                is not None
            )
            conn.execute(
                "INSERT OR REPLACE INTO answer_cache "
                "(user, key, answer, model, conversation_id, created, expires, used) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    user,
                    key,
                    answer,
                    None if model is None else json.dumps(model),
                    conversation_id if exists else None,
                    now,
                    now + ttl_s,
                    now,
                ),
            )
            conn.execute("DELETE FROM answer_cache WHERE user = ? AND expires <= ?", (user, now))
            conn.execute(
                "DELETE FROM answer_cache WHERE user = ? AND key NOT IN ("
                "SELECT key FROM answer_cache WHERE user = ? ORDER BY used DESC, rowid DESC "
                "LIMIT ?)",
                (user, user, max_entries),
            )

    def answer_count(self, user: str) -> int:
        with self._read() as conn:
            if conn is None:
                return 0
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM answer_cache WHERE user = ?", (user,)
                ).fetchone()
            except sqlite3.OperationalError:  # the table is created by the first write
                return 0
        return int(row["n"])


def _escape(word: str) -> str:
    return word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _conv(row: sqlite3.Row) -> Conversation:
    return Conversation(row["id"], row["title"], row["created"], row["updated"], row["mode"])


def _loads(raw: str | None) -> Any:
    return None if raw is None else json.loads(raw)


def _message(row: sqlite3.Row) -> StoredMessage:
    return StoredMessage(
        id=row["id"],
        role=row["role"],
        text=row["text"],
        tool_name=row["tool_name"],
        tool_arguments=_loads(row["tool_arguments"]),
        tool_result=_loads(row["tool_result"]),
        model=_loads(row["model"]),
        source=row["source"],
        elapsed_ms=row["elapsed_ms"],
        created=row["created"],
    )


def _message_dict(m: StoredMessage) -> dict[str, Any]:
    return {
        "id": m.id,
        "role": m.role,
        "text": m.text,
        "tool_name": m.tool_name,
        "tool_arguments": m.tool_arguments,
        "tool_result": m.tool_result,
        "model": m.model,
        "source": m.source,
        "elapsed_ms": m.elapsed_ms,
        "created": m.created,
    }
