"""HTTP routes of the stored rider conversations and the user memory (D-128).

User tokens only: operator and device tokens get 403, and every query is scoped to the calling
user (D-122), so another user's conversation is a 404, never a leak. The conversation store is
`chat/store.py` (`chat.sqlite`). The chat itself is `POST /chat` (`api.py`).

No `from __future__ import annotations` here: FastAPI resolves the route annotations, which use
the `Annotated` dependency aliases built inside `build_router`.
"""

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, StringConstraints

from vehicle_server.auth import is_user, username_of
from vehicle_server.chat.store import (
    MAX_MEMORY_VALUE,
    TITLE_MAX,
    ChatStore,
    Conversation,
    MemoryFact,
    MemoryFullError,
    StoredMessage,
)
from vehicle_server.config import Settings
from vehicle_server.errors import AUTHED, error_responses

ID_PATTERN = r"^[0-9a-f]{32}$"
KEY_PATTERN = r"^[a-z][a-z0-9_]{0,39}$"
MAX_LIMIT = 100


class ConversationOut(BaseModel):
    id: str
    title: str
    created: str
    updated: str
    mode: str = Field(description="`normal` (a temporary chat is never stored).")


class ConversationsOut(BaseModel):
    conversations: list[ConversationOut]
    next_before: str | None = Field(
        description="Pass as `before` for the next page; null on the last page."
    )


class ToolOut(BaseModel):
    name: str
    arguments: dict[str, Any]


class MessageOut(BaseModel):
    id: int
    role: str
    text: str
    tool: ToolOut | None
    result: Any = None
    model: dict[str, Any] | None
    source: str | None
    elapsed_ms: int | None
    created: str


class ConversationDetailOut(BaseModel):
    conversation: ConversationOut
    messages: list[MessageOut]


class RenameIn(BaseModel):
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=TITLE_MAX)
    ]


class DeletedOut(BaseModel):
    deleted: int


class HitOut(BaseModel):
    conversation_id: str
    title: str
    message_id: int | None
    role: str | None
    snippet: str
    created: str


class SearchOut(BaseModel):
    hits: list[HitOut]
    engine: str = Field(description="`fts5`, or `like` when this SQLite build has no FTS5.")


class ExportOut(BaseModel):
    exported: str
    conversations: list[dict[str, Any]]
    memory: list[dict[str, Any]]


class FactOut(BaseModel):
    key: str
    value: str
    created: str
    updated: str


class MemoryOut(BaseModel):
    facts: list[FactOut]


MemoryValue = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MEMORY_VALUE)
]


class FactValueIn(BaseModel):
    value: MemoryValue


class FactIn(BaseModel):
    key: str = Field(pattern=KEY_PATTERN)
    value: MemoryValue


def conv_out(conv: Conversation) -> ConversationOut:
    return ConversationOut(
        id=conv.id, title=conv.title, created=conv.created, updated=conv.updated, mode=conv.mode
    )


def message_out(m: StoredMessage) -> MessageOut:
    tool = ToolOut(name=m.tool_name, arguments=m.tool_arguments or {}) if m.tool_name else None
    return MessageOut(
        id=m.id,
        role=m.role,
        text=m.text,
        tool=tool,
        result=m.tool_result,
        model=m.model,
        source=m.source,
        elapsed_ms=m.elapsed_ms,
        created=m.created,
    )


def fact_out(f: MemoryFact) -> FactOut:
    return FactOut(key=f.key, value=f.value, created=f.created, updated=f.updated)


def build_router(require_token: Callable[..., str], settings: Settings) -> APIRouter:
    router = APIRouter()
    router.include_router(_conversation_routes(require_token))
    router.include_router(_memory_routes(require_token))
    return router


def _user_dependency(require_token: Callable[..., str]) -> Callable[..., str]:
    def require_user(caller: str = Depends(require_token)) -> str:
        if not is_user(caller):
            raise HTTPException(status_code=403, detail="a user token is required")
        return username_of(caller)

    return require_user


def _store_of(request: Request) -> ChatStore:
    store: ChatStore = request.app.state.chat_store
    return store


def _conversation_routes(require_token: Callable[..., str]) -> APIRouter:
    router = APIRouter(tags=["conversations"])
    UserDep = Annotated[str, Depends(_user_dependency(require_token))]
    StoreDep = Annotated[ChatStore, Depends(_store_of)]
    ConvId = Annotated[str, Field(pattern=ID_PATTERN)]
    errors = error_responses(*AUTHED, 403)
    errors_404 = error_responses(*AUTHED, 403, 404, 422, handler_422=True)
    errors_body = error_responses(*AUTHED, 400, 403, 404, 422, handler_422=True)

    @router.get(
        "/conversations",
        response_model=ConversationsOut,
        responses=error_responses(*AUTHED, 403, 422, handler_422=True),
    )
    def list_conversations(
        store: StoreDep,
        user: UserDep,
        limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 50,
        before: Annotated[str | None, Query(max_length=40)] = None,
    ) -> ConversationsOut:
        rows = store.list_conversations(user, limit, before)
        more = len(rows) == limit
        return ConversationsOut(
            conversations=[conv_out(c) for c in rows],
            next_before=rows[-1].updated if rows and more else None,
        )

    @router.delete("/conversations", response_model=DeletedOut, responses=errors)
    def delete_all(store: StoreDep, user: UserDep) -> DeletedOut:
        return DeletedOut(deleted=store.delete_all(user))

    @router.get("/conversations/export", response_model=ExportOut, responses=errors)
    def export(store: StoreDep, user: UserDep) -> ExportOut:
        return ExportOut(**store.export(user))

    @router.get(
        "/conversations/search",
        response_model=SearchOut,
        responses=error_responses(*AUTHED, 403, 422, handler_422=True),
    )
    def search(
        store: StoreDep,
        user: UserDep,
        q: Annotated[str, Query(min_length=1, max_length=100)],
        limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 20,
    ) -> SearchOut:
        hits = store.search(user, q, limit)
        return SearchOut(
            hits=[HitOut(**h.__dict__) for h in hits],
            engine="fts5" if store.has_fts else "like",
        )

    @router.get(
        "/conversations/{conversation_id}",
        response_model=ConversationDetailOut,
        responses=errors_404,
    )
    def get_conversation(
        conversation_id: ConvId, store: StoreDep, user: UserDep
    ) -> ConversationDetailOut:
        conv = store.get(user, conversation_id)
        messages = store.messages(user, conversation_id)
        if conv is None or messages is None:
            raise HTTPException(status_code=404, detail="unknown conversation")
        return ConversationDetailOut(
            conversation=conv_out(conv), messages=[message_out(m) for m in messages]
        )

    @router.patch(
        "/conversations/{conversation_id}",
        response_model=ConversationOut,
        responses=errors_body,
    )
    def rename(
        conversation_id: ConvId, body: RenameIn, store: StoreDep, user: UserDep
    ) -> ConversationOut:
        conv = store.rename(user, conversation_id, body.title)
        if conv is None:
            raise HTTPException(status_code=404, detail="unknown conversation")
        return conv_out(conv)

    @router.delete("/conversations/{conversation_id}", status_code=204, responses=errors_404)
    def delete_one(conversation_id: ConvId, store: StoreDep, user: UserDep) -> Response:
        if not store.delete(user, conversation_id):
            raise HTTPException(status_code=404, detail="unknown conversation")
        return Response(status_code=204)

    return router


def _memory_routes(require_token: Callable[..., str]) -> APIRouter:
    router = APIRouter(tags=["assistant"])
    UserDep = Annotated[str, Depends(_user_dependency(require_token))]
    StoreDep = Annotated[ChatStore, Depends(_store_of)]
    errors = error_responses(*AUTHED, 403)

    @router.get("/assistant/memory", response_model=MemoryOut, responses=errors)
    def get_memory(store: StoreDep, user: UserDep) -> MemoryOut:
        return MemoryOut(facts=[fact_out(f) for f in store.memory(user)])

    def _save(store: ChatStore, user: str, key: str, value: str) -> FactOut:
        try:
            return fact_out(store.put_memory(user, key, value))
        except MemoryFullError:
            raise HTTPException(status_code=409, detail="memory is full") from None

    @router.put(
        "/assistant/memory",
        response_model=FactOut,
        responses=error_responses(*AUTHED, 400, 403, 409, 422, handler_422=True),
    )
    def put_fact(body: FactIn, store: StoreDep, user: UserDep) -> FactOut:
        return _save(store, user, body.key, body.value)

    @router.delete("/assistant/memory", response_model=DeletedOut, responses=errors)
    def clear_memory(store: StoreDep, user: UserDep) -> DeletedOut:
        return DeletedOut(deleted=store.clear_memory(user))

    @router.put(
        "/assistant/memory/{key}",
        response_model=FactOut,
        responses=error_responses(*AUTHED, 400, 403, 409, 422, handler_422=True),
    )
    def put_fact_by_key(
        key: Annotated[str, Field(pattern=KEY_PATTERN)],
        body: FactValueIn,
        store: StoreDep,
        user: UserDep,
    ) -> FactOut:
        return _save(store, user, key, body.value)

    @router.delete(
        "/assistant/memory/{key}",
        status_code=204,
        responses=error_responses(*AUTHED, 403, 404, 422, handler_422=True),
    )
    def delete_fact(
        key: Annotated[str, Field(pattern=KEY_PATTERN)], store: StoreDep, user: UserDep
    ) -> Response:
        if not store.delete_memory(user, key):
            raise HTTPException(status_code=404, detail="unknown fact")
        return Response(status_code=204)

    return router
