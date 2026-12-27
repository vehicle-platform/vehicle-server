"""Glue between `POST /chat` and the conversation store (D-128): load the carried context
before the answer, persist the exchange after it. Blocking SQLite work; the route runs it in
the thread pool. A temporary chat reads the user's memory facts but writes nothing."""

from __future__ import annotations

import sqlite3

from vehicle_server.chat.carry import Carry
from vehicle_server.chat.memorycmd import StoreMemory
from vehicle_server.chat.models import ChatRequest, ChatResponse
from vehicle_server.chat.state import ConvState
from vehicle_server.chat.store import ChatStore, Conversation

RECENT_EXCHANGES = 8  # the cloud window; the local budget keeps fewer of them


class UnknownConversationError(LookupError):
    """The conversation id is not one of this user's."""


def load(
    store: ChatStore, user: str | None, request: ChatRequest
) -> tuple[Conversation | None, Carry]:
    """The conversation being continued (None: a new or temporary chat) and its context."""
    if user is None:
        return None, Carry(temporary=request.temporary)
    memory = StoreMemory(store, user)
    carry = Carry(facts=memory.facts(), memory=memory, temporary=request.temporary, user=user)
    if request.conversation_id is None:
        return None, carry
    conv = store.get(user, request.conversation_id)
    if conv is None:
        raise UnknownConversationError(request.conversation_id)
    if not request.temporary:
        carry.conversation_id = conv.id
        carry.state = ConvState.from_row(store.get_state(conv.id))
        carry.turns = store.recent_pairs(conv.id, RECENT_EXCHANGES)
    return conv, carry


def save(
    store: ChatStore,
    user: str | None,
    conv: Conversation | None,
    request: ChatRequest,
    response: ChatResponse,
) -> None:
    """Stores the exchange (creating the conversation) and the new state; sets
    `response.conversation_id`. Nothing happens for a temporary chat or a non-user token.

    An answer can take many seconds. When the rider deleted the conversation meanwhile, the
    deletion wins: nothing is stored, the id stays None and the answer is still returned."""
    if user is None or request.temporary:
        return
    if conv is None:
        conv = store.create(user, request.message)
    try:
        _store_exchange(store, conv, request, response)
    except sqlite3.IntegrityError:  # the foreign key: the conversation is gone
        if store.get(user, conv.id) is not None:
            raise
        return
    response.conversation_id = conv.id


def _store_exchange(
    store: ChatStore, conv: Conversation, request: ChatRequest, response: ChatResponse
) -> None:
    store.add_message(conv.id, "user", request.message)
    call = response.tool
    result = response.result
    store.add_message(
        conv.id,
        "assistant",
        response.answer,
        tool_name=call.name if call else None,
        tool_arguments=call.arguments if call else None,
        tool_result=result,
        model=response.model.model_dump() if response.model else None,
        source=response.source,
        elapsed_ms=response.elapsed_ms,
    )
    if response.new_state is not None:
        store.put_state(conv.id, response.new_state.to_row())
