"""D-128 items 1-3 and 6: stored conversations, user memory, carried state, follow-ups."""

from __future__ import annotations

import asyncio
import sqlite3
import stat
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.chat import answers, budget, chips, followup, memorycmd
from vehicle_server.chat.carry import Carry
from vehicle_server.chat.models import ChatRequest, ModelUsed
from vehicle_server.chat.planner import Plan
from vehicle_server.chat.runner import ToolError, ToolSpec, TransportError
from vehicle_server.chat.service import ChatService, _Turn
from vehicle_server.chat.state import ConvState, date_of_session
from vehicle_server.chat.store import ChatStore
from vehicle_server.config import Settings

OP = "operator-token"
PASSWORD = "a long enough pass"
NEWEST, MIDDLE, OLDEST = "20261124-100000-aaaa", "20261123-100000-bbbb", "20261122-100000-cccc"
# Import order differs from ride start order: MIDDLE was imported last.
ROWS = [
    {"session_id": MIDDLE, "created_utc": "2026-11-23T10:00:00+00:00"},
    {"session_id": NEWEST, "created_utc": "2026-11-24T10:00:00+00:00"},
    {"session_id": OLDEST, "created_utc": "2026-11-22T10:00:00+00:00"},
]
PROPS = {"session_id": {"type": "string"}}
TOOLS = [
    ToolSpec("list_sessions", "List.", {"properties": {"limit": {"type": "integer"}}}),
    ToolSpec("get_ride_summary", "Summary.", {"properties": PROPS, "required": ["session_id"]}),
    ToolSpec(
        "compute_signal_stats",
        "Stats.",
        {
            "properties": {"signal": {"type": "string"}, "session_id": {"type": "string"}},
            "required": ["signal", "session_id"],
        },
    ),
    ToolSpec(
        "compare_sessions",
        "Compare.",
        {
            "properties": {
                "session_a": {"type": "string"},
                "session_b": {"type": "string"},
                "signal": {"type": "string"},
            },
            "required": ["session_a", "session_b", "signal"],
        },
    ),
    ToolSpec(
        "check_symptom",
        "Symptom.",
        {"properties": {"complaint": {"type": "string"}, "locale": {"type": "string"}}},
    ),
    ToolSpec(
        "get_data_card",
        "Card.",
        {"properties": {"topic": {"type": "string"}, "session_id": {"type": "string"}}},
    ),
]


_NONE = {"name": "n_samples", "value": 0, "unit": "count"}


def stats_result(signal: str, sid: str) -> dict[str, Any]:
    name = signal.split(".", 1)[-1].lower()
    return {
        "signal": signal,
        "session_id": sid,
        "values": [
            {"name": f"{name}_max", "value": 95.5, "unit": "degC"},
            {"name": f"{name}_min", "value": 20.0, "unit": "degC"},
            {"name": f"{name}_mean", "value": 80.0, "unit": "degC"},
        ],
    }


class Runner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.symptom: dict[str, Any] = {"matched": []}
        self.no_signal: set[str] = set()  # rides without the asked signal
        self.empty_window = False

    async def list_tools(self) -> list[ToolSpec]:
        return TOOLS

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        if name == "list_sessions":
            return {"sessions": ROWS, "total": 3, "truncated": False}
        if name == "compute_signal_stats":
            if arguments["session_id"] in self.no_signal:
                raise ToolError("unknown signal")
            if self.empty_window and "start_ms" in arguments:
                return {**stats_result(arguments["signal"], ""), "values": [], "samples": _NONE}
            return stats_result(arguments["signal"], arguments["session_id"])
        if name == "get_ride_summary":
            return {
                "session_id": arguments["session_id"],
                "signals": [{"name": "ride_distance", "kind": "scalar", "unit": "km", "value": 5}],
            }
        if name == "check_symptom":
            return self.symptom
        if name == "compare_sessions":
            sig = arguments["signal"].split(".", 1)[-1].lower()
            vals = [
                {"name": f"{sig}_{f}_{s}", "value": v, "unit": "degC"}
                for s, base in (("a", 90), ("b", 80))
                for f, v in (("mean", base), ("max", base + 5))
            ]
            return {
                "signal": arguments["signal"],
                "session_a": {"session_id": arguments["session_a"]},
                "session_b": {"session_id": arguments["session_b"]},
                "values": vals,
            }
        if name == "get_data_card":
            return {"available": True, "topic": arguments["topic"], "signals": []}
        raise ToolError(f"unexpected {name}")

    async def aclose(self) -> None:
        pass


class Llm:
    """An LLM that always chooses no tool."""

    async def complete(self, messages, *, schema=None, max_tokens=300) -> str:  # type: ignore[no-untyped-def]
        return '{"tool": null, "arguments": {}}' if schema is not None else "x"

    async def aclose(self) -> None:
        pass


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.runner = Runner()
        self.settings = Settings(
            data_dir=tmp_path / "data", api_token=OP, max_upload_mb=1, chat_enabled=True
        )
        service = ChatService(Llm(), lambda _t: self.runner)
        self.app = create_app(self.settings, chat_service=service)
        self.client = TestClient(self.app)
        self.accounts = self.app.state.accounts
        self.vehicle, self.code = self.accounts.create_vehicle("Bike", ("dev-a",))

    def user(self, name: str = "rider") -> dict[str, str]:
        code = self.code if name == "rider" else self.accounts.new_claim_code(self.vehicle)
        resp = self.client.post(
            "/auth/register",
            json={
                "username": name,
                "password": PASSWORD,
                "vehicle_id": self.vehicle,
                "claim_code": code,
            },
        )
        assert resp.status_code == 201, resp.text
        return {"Authorization": f"Bearer {resp.json()['token']}"}

    def chat(self, headers: dict[str, str], message: str, **extra: Any) -> dict[str, Any]:
        resp = self.client.post(
            "/chat", json={"message": message, "locale": "en", **extra}, headers=headers
        )
        assert resp.status_code == 200, resp.text
        return dict(resp.json())


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


# --- store ------------------------------------------------------------------------------


def test_store_file_mode_and_cascade(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "chat.sqlite")
    conv = store.create("ann", "  How was\n my ride? ")
    assert conv.title == "How was my ride?"
    store.add_message(conv.id, "user", "hello coolant")
    store.put_state(conv.id, {"last_session_id": NEWEST})
    assert stat.S_IMODE((tmp_path / "chat.sqlite").stat().st_mode) == 0o600
    assert store.delete("bob", conv.id) is False  # another user's
    assert store.delete("ann", conv.id) is True
    with sqlite3.connect(tmp_path / "chat.sqlite") as db:
        for table in ("messages", "conversation_state"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_store_search_scoped_and_like_fallback(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "chat.sqlite")
    a = store.create("ann", "first")
    b = store.create("bob", "second")
    store.add_message(a.id, "user", "the coolant temperature")
    store.add_message(b.id, "user", "the coolant secret")
    assert [h.conversation_id for h in store.search("ann", "coolant")] == [a.id]
    assert [h.conversation_id for h in store.search("ann", "cool")] == [a.id]  # prefix
    store._fts = False  # a build without FTS5
    assert [h.conversation_id for h in store.search("ann", "coolant")] == [a.id]
    assert store.search("ann", "%") == []


def test_memory_limit_and_note_keys(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "chat.sqlite")
    assert store.add_note("ann", "a").key == "note_1"
    assert store.add_note("ann", "b").key == "note_2"
    store.delete_memory("ann", "note_1")
    assert store.add_note("ann", "c").key == "note_1"


# --- API --------------------------------------------------------------------------------


def test_chat_creates_and_continues_a_conversation(w: World) -> None:
    h = w.user()
    first = w.chat(h, "What was the highest coolant temperature?")
    cid = first["conversation_id"]
    assert cid and 2 <= len(first["chips"]) <= 4
    second = w.chat(h, "What about the battery?", conversation_id=cid)
    assert second["conversation_id"] == cid
    detail = w.client.get(f"/conversations/{cid}", headers=h).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"] * 2
    assert detail["conversation"]["title"].startswith("What was the highest coolant")
    listing = w.client.get("/conversations", headers=h).json()
    assert [c["id"] for c in listing["conversations"]] == [cid]


def test_conversation_deleted_while_the_answer_is_made(w: World) -> None:
    h = w.user()
    cid = w.chat(h, "What was the highest coolant temperature?")["conversation_id"]
    store: ChatStore = w.app.state.chat_store
    call_tool = w.runner.call_tool

    async def delete_then_call(name: str, arguments: dict[str, Any]) -> Any:
        store.delete("rider", cid)
        return await call_tool(name, arguments)

    w.runner.call_tool = delete_then_call  # type: ignore[method-assign]
    late = w.chat(h, "What was the lowest coolant temperature?", conversation_id=cid)
    assert "20" in late["answer"]
    assert late["conversation_id"] is None
    assert w.client.get("/conversations", headers=h).json()["conversations"] == []
    assert store.search("rider", "coolant") == []


def test_temporary_chat_writes_nothing(w: World) -> None:
    h = w.user()
    out = w.chat(h, "What was the highest coolant temperature?", temporary=True)
    assert out["conversation_id"] is None and out["chips"]
    assert w.client.get("/conversations", headers=h).json()["conversations"] == []
    assert not w.settings.chat_db_path.exists()


def test_scope_per_user_and_token_kinds(w: World) -> None:
    ann, bob = w.user(), w.user("bob")
    cid = w.chat(ann, "How was my last ride?")["conversation_id"]
    assert w.client.get(f"/conversations/{cid}", headers=bob).status_code == 404
    assert w.client.delete(f"/conversations/{cid}", headers=bob).status_code == 404
    assert (
        w.client.patch(f"/conversations/{cid}", json={"title": "x"}, headers=bob).status_code == 404
    )
    bad = w.client.post("/chat", json={"message": "hi", "conversation_id": cid}, headers=bob)
    assert bad.status_code == 404
    assert w.client.get("/conversations", headers=bob).json()["conversations"] == []
    operator = {"Authorization": f"Bearer {OP}"}
    for path in (
        "/conversations",
        "/conversations/export",
        "/conversations/search?q=a",
        "/assistant/memory",
    ):
        assert w.client.get(path, headers=operator).status_code == 403, path
    forbidden = w.client.post(
        "/chat", json={"message": "hi", "conversation_id": cid}, headers=operator
    )
    assert forbidden.status_code == 403
    assert (
        w.client.post("/chat", json={"message": "How was my last ride?"}, headers=operator).json()[
            "conversation_id"
        ]
        is None
    )


def test_rename_delete_export_search(w: World) -> None:
    h = w.user()
    cid = w.chat(h, "highest coolant temperature")["conversation_id"]
    renamed = w.client.patch(f"/conversations/{cid}", json={"title": " Hot day "}, headers=h)
    assert renamed.json()["title"] == "Hot day"
    hits = w.client.get("/conversations/search", params={"q": "coolant"}, headers=h).json()
    assert hits["hits"] and hits["engine"] in ("fts5", "like")
    hits = w.client.get("/conversations/search", params={"q": "hot"}, headers=h).json()
    assert [x["conversation_id"] for x in hits["hits"]] == [cid]  # by title
    export = w.client.get("/conversations/export", headers=h).json()
    assert export["conversations"][0]["messages"][0]["text"] == "highest coolant temperature"
    assert w.client.delete(f"/conversations/{cid}", headers=h).status_code == 204
    assert w.client.get(f"/conversations/{cid}", headers=h).status_code == 404
    w.chat(h, "How was my last ride?")
    assert w.client.delete("/conversations", headers=h).json() == {"deleted": 1}


def test_pagination(w: World) -> None:
    h = w.user()
    ids = [w.chat(h, f"How was my last ride? {i}")["conversation_id"] for i in range(3)]
    page = w.client.get("/conversations", params={"limit": 2}, headers=h).json()
    assert [c["id"] for c in page["conversations"]] == ids[::-1][:2]
    rest = w.client.get(
        "/conversations", params={"limit": 2, "before": page["next_before"]}, headers=h
    ).json()
    assert [c["id"] for c in rest["conversations"]] == [ids[0]]
    assert rest["next_before"] is None


def test_memory_routes_and_chat_commands(w: World) -> None:
    h = w.user()
    put = w.client.put(
        "/assistant/memory/exhaust", json={"value": "aftermarket exhaust"}, headers=h
    )
    assert put.status_code == 200
    assert (
        w.client.put("/assistant/memory/Bad-Key", json={"value": "x"}, headers=h).status_code == 422
    )
    said = w.chat(h, "Remember that I prefer miles")
    assert said["answer"].startswith("Okay, I will remember") and said["tool"] is None
    facts = w.client.get("/assistant/memory", headers=h).json()["facts"]
    assert {f["key"] for f in facts} == {"exhaust", "note_1"}
    gone = w.chat(h, "forget that aftermarket exhaust")
    assert "1 saved fact" in gone["answer"]
    assert w.chat(h, "forget something unknown")["answer"].startswith("I found no saved fact")
    assert w.client.delete("/assistant/memory/note_1", headers=h).status_code == 204
    assert w.client.delete("/assistant/memory/note_1", headers=h).status_code == 404
    w.chat(h, "remember that a")
    assert w.client.delete("/assistant/memory", headers=h).json() == {"deleted": 1}
    temp = w.chat(h, "remember that x", temporary=True)
    assert "temporary" in temp["answer"]


def test_memory_command_phrases() -> None:
    assert memorycmd.parse("I remember that ride") is None
    cmd = memorycmd.parse("Remember that my bike has a red tank.")
    assert cmd and cmd.kind == "remember" and cmd.text == "my bike has a red tank."
    tr = memorycmd.parse("Şunu hatırla: egzozum sonradan takıldı")
    assert tr and tr.kind == "remember" and tr.text == "egzozum sonradan takıldı"
    assert memorycmd.parse("unutma bu soruyu") is None  # "do not forget": not a command
    forget = memorycmd.parse("unut egzoz")
    assert forget and forget.kind == "forget" and forget.text == "egzoz"
    assert memorycmd.parse("forget everything").kind == "forget_all"  # type: ignore[union-attr]


def test_memory_command_spacing_and_decomposed_letters() -> None:
    spaced = memorycmd.parse(" remember  that\nmy tank is red")
    assert spaced and spaced.kind == "remember" and spaced.text == "my tank is red"
    text = unicodedata.normalize("NFD", "Şunu hatırla: egzozum takıldı")
    decomposed = memorycmd.parse(text)
    assert decomposed and decomposed.text == "egzozum takıldı"


@pytest.mark.parametrize(
    ("needle", "found"),
    [
        ("sister", True),
        ("my sister.", True),
        ("sis", True),
        ("it", False),
        ("ride kit", False),
        ("...", False),
    ],
)
def test_forget_matches_words_not_letters_inside_them(needle: str, found: bool) -> None:
    assert memorycmd.matches("I ride with my sister", needle) is found


# --- ride order and follow-ups -----------------------------------------------------------


def test_last_ride_is_newest_by_start_not_import(w: World) -> None:
    h = w.user()
    out = w.chat(h, "How was my last ride?")
    assert out["tool"]["arguments"]["session_id"] == NEWEST


def test_follow_up_previous_ride_names_the_ride(w: World) -> None:
    h = w.user()
    first = w.chat(h, "What was the highest coolant temperature?")
    assert first["tool"]["arguments"]["session_id"] == NEWEST
    cid = first["conversation_id"]
    second = w.chat(h, "And the one before?", conversation_id=cid)
    assert second["tool"]["name"] == "compute_signal_stats"
    assert second["tool"]["arguments"]["session_id"] == MIDDLE
    assert second["answer"].startswith("On your 23 Nov ride:")
    third = w.chat(h, "and the one before?", conversation_id=cid)
    assert third["tool"]["arguments"]["session_id"] == OLDEST
    fourth = w.chat(h, "and the one before?", conversation_id=cid)
    assert fourth["answer"].startswith("There is no other ride")


@pytest.mark.parametrize(
    ("message", "tool", "ride", "signal"),
    [
        # the topic of the message itself wins over the carried one (coolant)
        (
            "What about the battery on the previous ride?",
            "compute_signal_stats",
            MIDDLE,
            "did.BATTERY_VOLTAGE",
        ),
        (
            "What was the highest battery voltage on the previous ride?",
            "compute_signal_stats",
            MIDDLE,
            "did.BATTERY_VOLTAGE",
        ),
        ("And the lowest one before that?", "compute_signal_stats", MIDDLE, "did.COOLANT_TEMP"),
        (
            "Compare my battery voltage with the previous ride",
            "compare_sessions",
            NEWEST,
            "did.BATTERY_VOLTAGE",
        ),
        (
            "Compare it with the previous ride",
            "compare_sessions",
            NEWEST,
            "did.COOLANT_TEMP",
        ),
    ],
)
def test_follow_up_on_another_ride_keeps_the_topic_of_the_message(
    message: str, tool: str, ride: str, signal: str
) -> None:
    async def rides() -> list[tuple[str, str]]:
        return followup.ride_order(ROWS)

    carried = ConvState(
        session_id=NEWEST,
        ride_date="2026-11-24",
        topic="coolant",
        metric="max",
        tool="compute_signal_stats",
        arguments={"signal": "did.COOLANT_TEMP", "session_id": NEWEST},
    )
    names = {"compute_signal_stats", "compare_sessions", "get_ride_summary"}
    out = asyncio.run(followup.resolve(message, carried, names, rides))
    assert out is not None and out.plan is not None and out.plan.tool == tool
    args = out.plan.arguments
    assert (args.get("session_id") or args["session_a"], args["signal"]) == (ride, signal)
    if "lowest" in message:
        assert out.plan.parts == ("min",)


def test_follow_up_new_topic_same_ride(w: World) -> None:
    h = w.user()
    cid = w.chat(h, "What was the highest coolant temperature?")["conversation_id"]
    out = w.chat(h, "What about the battery?", conversation_id=cid)
    assert out["tool"]["arguments"]["signal"] == "did.BATTERY_VOLTAGE"
    assert out["tool"]["arguments"]["session_id"] == NEWEST
    assert out["answer"].startswith("On your 24 Nov ride:")


def test_follow_up_statistic_part(w: World) -> None:
    h = w.user()
    cid = w.chat(h, "What was the highest coolant temperature?")["conversation_id"]
    out = w.chat(h, "and the lowest?", conversation_id=cid)
    assert out["tool"]["name"] == "compute_signal_stats"
    assert "lowest" in out["answer"] and "highest" not in out["answer"]


def test_follow_up_compare_with_previous(w: World) -> None:
    h = w.user()
    cid = w.chat(h, "What was the highest coolant temperature?")["conversation_id"]
    out = w.chat(h, "compare it with the last one", conversation_id=cid)
    args = out["tool"]["arguments"]
    assert out["tool"]["name"] == "compare_sessions"
    assert (args["session_a"], args["session_b"]) == (NEWEST, MIDDLE)
    yesterday = w.chat(h, "compare it with yesterday", conversation_id=cid)
    assert yesterday["tool"]["arguments"]["session_b"] == MIDDLE


def test_unresolved_reference_falls_through(w: World) -> None:
    h = w.user()
    out = w.chat(h, "And the one before?")  # nothing carried
    assert out["source"] == "unsupported"
    assert out["chips"]


def test_state_survives_between_requests_and_dates() -> None:
    row = ConvState(session_id=NEWEST, tool="x").to_row()
    assert ConvState.from_row(row).session_id == NEWEST
    assert ConvState.from_row({}).empty
    assert date_of_session(NEWEST) == "2026-11-24"


# --- symptom fallback --------------------------------------------------------------------


def test_symptom_checked_before_unsupported(w: World) -> None:
    h = w.user()
    w.runner.symptom = {
        "matched": [{"id": "ENG-001", "root_cause": "valve clearance", "advise_stop": False}]
    }
    out = w.chat(h, "Something sounds odd near the top of the engine", temporary=True)
    assert out["tool"]["name"] == "check_symptom"
    assert out["result"]["matched"][0]["id"] == "ENG-001"
    assert [c[0] for c in w.runner.calls].count("check_symptom") == 1


def test_symptom_without_match_is_unsupported(w: World) -> None:
    out = w.chat(w.user(), "blah blah blah")
    assert out["source"] == "unsupported"


# --- no-dead-end ladder, rung 1 (D-128 item 5) --------------------------------------------


def test_a_ride_without_the_signal_answers_from_another_ride_and_says_so(w: World) -> None:
    w.runner.no_signal = {NEWEST}
    out = w.chat(w.user(), "What was the highest coolant temperature?")
    assert out["tool"]["arguments"]["session_id"] == MIDDLE  # the next newest ride start
    assert out["answer"].startswith("That ride has no such data. On your")
    assert "95.5" in out["answer"]


def test_no_ride_with_the_signal_stays_an_error_after_a_bounded_search(w: World) -> None:
    w.runner.no_signal = {NEWEST, MIDDLE, OLDEST}
    out = w.chat(w.user(), "What was the highest coolant temperature?")
    assert out["source"] == "error" and out["chips"]
    assert [c[0] for c in w.runner.calls].count("compute_signal_stats") == 3


def test_an_empty_window_falls_back_to_the_whole_ride(w: World) -> None:
    w.runner.empty_window = True
    service = ChatService(Llm(), lambda _t: w.runner)
    args = {"signal": "ENGINE.COOLANT", "session_id": NEWEST, "start_ms": 0, "end_ms": 5}
    turn = _Turn(ChatRequest(message="x"), w.runner, Carry())
    plan, result = asyncio.run(
        service._call_relaxed(turn, Plan("compute_signal_stats", args, "coolant"))
    )
    assert plan.arguments == {"signal": "ENGINE.COOLANT", "session_id": NEWEST}
    assert turn.relaxed == "whole_ride" and result["values"]


def test_a_dead_tool_process_is_never_retried(w: World) -> None:
    class Dead(Runner):
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            self.calls.append((name, arguments))
            raise TransportError("pipe closed")

    runner = Dead()
    turn = _Turn(ChatRequest(message="x"), runner, Carry())
    plan = Plan("compute_signal_stats", {"signal": "A.B", "session_id": NEWEST}, None)
    with pytest.raises(TransportError):
        asyncio.run(ChatService(Llm(), lambda _t: runner)._call_relaxed(turn, plan))
    assert len(runner.calls) == 1


def test_data_only_entries_never_invent_a_cause() -> None:
    result = {
        "matched": [
            {"kind": "data_only", "values": [{"name": "coolant_temp", "value": 91, "unit": "degC"}]}
        ]
    }
    plan = Plan("check_symptom", {}, "symptom")
    assert answers.uses_llm(plan, result) is False
    text = answers.render(plan, result, "en")
    assert text and "Coolant temperature 91 °C" in text and "not a diagnosis" in text


def test_turkish_symptom_keywords_route() -> None:
    from vehicle_server.chat.router import route

    names = {"check_symptom"}
    for text in (
        "Subaplarımdan ses geliyor, bir sıkıntı var mı?",
        "tıkırtı var",
        "zincirde vınlama",
    ):
        plan = route(text, names, None, "tr")
        assert plan is not None and plan.tool == "check_symptom", text
    assert route("valve noise", names, None, "en") is not None


# --- chips, budgets, follow-up internals ----------------------------------------------------


def test_chips_count_and_locale() -> None:
    for plan in (
        None,
        Plan("compute_signal_stats", {}, "coolant"),
        Plan("check_symptom", {}, "symptom"),
    ):
        for locale in ("en", "tr"):
            assert 2 <= len(chips.make_chips(plan, locale, True)) <= 4
    assert "And the one before?" not in chips.make_chips(None, "en", False)


def test_ride_order_uses_start_time() -> None:
    assert [s for s, _ in followup.ride_order(ROWS)] == [NEWEST, MIDDLE, OLDEST]


def test_budget_tiers_and_drop_order() -> None:
    b = budget.Budgets(window=300, output=50)
    turns = [("q " * 40, "a " * 40)] * 3
    full = budget.assemble(b, 100, "state line", ["fact"], turns, "Q " * 100)
    assert not full.dropped and full.tokens["turns"] <= b.turns
    tight = budget.assemble(
        budget.Budgets(window=200, output=50), 100, "s", ["f"], turns, "Q " * 100
    )
    assert tight.dropped[0] == "turns" and "Recent turns" not in tight.context
    assert tight.tokens["question_result"] <= budget.LOCAL.question_result
    assert budget.estimate_tokens("abcd") == 1 and budget.estimate_tokens("abcde") == 2
    assert budget.parse("prefix=800,turns=300", budget.LOCAL).turns == 300
    with pytest.raises(ValueError):
        budget.parse("nope=1", budget.LOCAL)


def test_context_reaches_the_llm_within_budgets(tmp_path: Path) -> None:
    class Spy(Llm):
        def __init__(self) -> None:
            self.seen: list[list[dict[str, str]]] = []

        async def complete(self, messages, *, schema=None, max_tokens=300) -> str:  # type: ignore[no-untyped-def]
            self.seen.append(messages)
            return await super().complete(messages, schema=schema, max_tokens=max_tokens)

    spy = Spy()
    runner = Runner()
    service = ChatService(spy, lambda _t: runner, ModelUsed(provider_id="local", label="L"))
    app = create_app(
        Settings(data_dir=tmp_path / "d", api_token=OP, max_upload_mb=1, chat_enabled=True),
        chat_service=service,
    )
    client = TestClient(app)
    accounts = app.state.accounts
    vehicle, code = accounts.create_vehicle("B", ("d",))
    token = client.post(
        "/auth/register",
        json={
            "username": "rider1",
            "password": PASSWORD,
            "vehicle_id": vehicle,
            "claim_code": code,
        },
    ).json()["token"]
    h = {"Authorization": f"Bearer {token}"}
    client.put("/assistant/memory/note", json={"value": "aftermarket exhaust"}, headers=h)
    r = client.post("/chat", json={"message": "How was my last ride?", "locale": "en"}, headers=h)
    cid = r.json()["conversation_id"]
    client.post(
        "/chat",
        json={"message": "something odd happens", "locale": "en", "conversation_id": cid},
        headers=h,
    )
    choose = [m for m in spy.seen if "Rider facts" in m[1]["content"]]
    assert choose and "aftermarket exhaust" in choose[-1][1]["content"]
    assert "Recent turns" in choose[-1][1]["content"]
    assert "Conversation state" in choose[-1][1]["content"]


def test_part_follow_up_without_a_cue_word(w: World) -> None:
    h = w.user()
    cid = w.chat(h, "What was the highest coolant temperature?")["conversation_id"]
    resp = w.client.post(
        "/chat",
        json={"message": "Ya en düşüğü?", "locale": "tr", "conversation_id": cid},
        headers=h,
    )
    assert resp.json()["tool"]["name"] == "compute_signal_stats"
