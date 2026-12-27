"""D-121 rider assistant: POST /chat with a fake LLM (httpx.MockTransport) and a fake runner."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.chat import numbers, templates
from vehicle_server.chat.keywords import match_keywords, normalize
from vehicle_server.chat.llm import LlmError, OpenAiCompatLlm
from vehicle_server.chat.ratelimit import SlidingWindowLimiter
from vehicle_server.chat.runner import McpToolRunner, ToolError, ToolSpec, parse_tool_result
from vehicle_server.chat.service import ChatService
from vehicle_server.config import Settings, check_llm_url, load_settings

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SID = "20260101-120000-abcd"

SESSION_PROPS = {"session_id": {"type": "string"}}
TOOLS = [
    ToolSpec("list_sessions", "List sessions.", {"properties": {"limit": {"type": "integer"}}}),
    ToolSpec(
        "get_ride_summary",
        "Read the ride summary.",
        {"properties": SESSION_PROPS, "required": ["session_id"]},
    ),
    ToolSpec(
        "list_fault_catalog", "Fault catalog.", {"properties": {"subsystem": {"type": "string"}}}
    ),
    ToolSpec(
        "get_fault",
        "One fault.",
        {"properties": {"fault_id": {"type": "string"}}, "required": ["fault_id"]},
    ),
]

SUMMARY = {
    "session_id": SID,
    "signals": [
        {"name": "ride_distance", "kind": "scalar", "unit": "km", "value": 12.3456},
        {"name": "ride_time", "kind": "scalar", "unit": "s", "value": 900},
    ],
}
SESSIONS = {
    "sessions": [
        {"session_id": SID, "created_utc": "2026-01-01T12:00:00+00:00", "loss_percent": 0.5}
    ],
    "total": 1,
    "truncated": False,
}
FAULTS = {
    "available": True,
    "count": 1,
    "entries": [{"id": "F-001", "root_cause": "weak battery", "advise_stop": True}],
}


class FakeRunner:
    def __init__(self, results: dict[str, Any] | None = None, fail: bool = False) -> None:
        self.results = results or {
            "get_ride_summary": SUMMARY,
            "list_sessions": SESSIONS,
            "list_fault_catalog": FAULTS,
        }
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    async def list_tools(self) -> list[ToolSpec]:
        if self.fail:
            raise ToolError("boom with secret test-token")
        return TOOLS

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        if self.fail:
            raise ToolError("boom")
        return self.results[name]

    async def aclose(self) -> None:
        self.closed = True


class FakeLlm:
    """Scripted LLM: `choice` for the schema call, `phrase` for the free-text call."""

    def __init__(self, choice: str | Exception, phrase: str | Exception = "") -> None:
        self.choice, self.phrase = choice, phrase
        self.calls: list[dict[str, Any]] = []

    async def complete(self, messages, *, schema=None, max_tokens=300) -> str:  # type: ignore[no-untyped-def]
        self.calls.append({"messages": messages, "schema": schema})
        out = self.choice if schema is not None else self.phrase
        if isinstance(out, Exception):
            raise out
        return out

    async def aclose(self) -> None:
        pass


def make_client(
    tmp_path: Path, llm: FakeLlm, runner: FakeRunner | None = None, **kw: Any
) -> tuple[TestClient, FakeRunner]:
    runner = runner or FakeRunner()
    settings = Settings(
        data_dir=tmp_path / "data", api_token=TOKEN, max_upload_mb=1, chat_enabled=True, **kw
    )
    service = ChatService(llm, lambda _token: runner)
    return TestClient(create_app(settings, chat_service=service)), runner


def ask(client: TestClient, message: str = "bana yardımcı ol lütfen", **extra: Any):
    return client.post("/chat", json={"message": message, "locale": "tr", **extra}, headers=AUTH)


def choice(tool: str | None, **arguments: Any) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


# --- pipeline ----------------------------------------------------------------------------


def test_llm_choice_and_phrasing(tmp_path: Path) -> None:
    llm = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş yaklaşık 12,3 km sürdü.")
    client, runner = make_client(tmp_path, llm)
    body = ask(client).json()
    assert body["source"] == "llm"
    assert body["answer"] == "Sürüş yaklaşık 12,3 km sürdü."
    assert body["tool"] == {"name": "get_ride_summary", "arguments": {"session_id": SID}}
    assert body["result"] == SUMMARY
    assert body["elapsed_ms"] >= 0
    assert runner.calls == [("get_ride_summary", {"session_id": SID})]
    assert runner.closed
    schema = llm.calls[0]["schema"]
    assert schema["properties"]["tool"]["enum"][:-1] == sorted(t.name for t in TOOLS)
    assert None in schema["properties"]["tool"]["enum"]


def test_request_session_id_overrides_llm_and_unknown_keys_dropped(tmp_path: Path) -> None:
    other = "20260102-130000-ffff"
    llm = FakeLlm(choice("get_ride_summary", session_id=other, evil="x"), "Sürüş 900 saniye sürdü.")
    client, runner = make_client(tmp_path, llm)
    assert ask(client, session_id=SID).json()["source"] == "llm"
    assert runner.calls == [("get_ride_summary", {"session_id": SID})]


def test_missing_session_uses_newest_session(tmp_path: Path) -> None:
    llm = FakeLlm(choice("get_ride_summary"), "x")
    client, runner = make_client(tmp_path, llm)
    ask(client)
    assert runner.calls[0] == ("list_sessions", {"limit": 200})
    assert runner.calls[1] == ("get_ride_summary", {"session_id": SID})


def test_no_sessions_at_all(tmp_path: Path) -> None:
    runner = FakeRunner({"list_sessions": {"sessions": [], "total": 0, "truncated": False}})
    client, _ = make_client(tmp_path, FakeLlm("not json"), runner)
    body = ask(client, "son sürüş özeti").json()
    assert body["source"] == "template"
    assert body["answer"] == templates.no_sessions("tr")


def test_routed_question_needs_no_llm_call(tmp_path: Path) -> None:
    llm = FakeLlm("{nope", "unused")
    client, runner = make_client(tmp_path, llm)
    body = ask(client, "Arıza var mı?").json()
    assert body["tool"]["name"] == "list_fault_catalog"
    assert body["source"] == "template"
    assert llm.calls == []
    assert runner.calls == [("list_fault_catalog", {})]


def test_invalid_llm_json_falls_back_to_keywords(tmp_path: Path) -> None:
    client, runner = make_client(tmp_path, FakeLlm("{nope", "Toplam 1 sürüş var."))
    body = ask(client, "motor lambası yanıyor mu").json()
    assert body["tool"]["name"] == "list_fault_catalog"
    assert runner.calls == [("list_fault_catalog", {})]


@pytest.mark.parametrize(
    "bad",
    [
        choice("rm_rf"),
        '["x"]',
        json.dumps({"tool": "get_fault", "arguments": {}}),  # required fault_id missing
        json.dumps({"tool": "get_ride_summary", "arguments": "x"}),
    ],
)
def test_bad_choices_do_not_crash(tmp_path: Path, bad: str) -> None:
    client, _ = make_client(tmp_path, FakeLlm(bad, ""))
    assert ask(client, "hava nasıl").status_code == 200


def test_llm_down_uses_keywords_and_template(tmp_path: Path) -> None:
    llm = FakeLlm(LlmError("down"), LlmError("down"))
    client, runner = make_client(tmp_path, llm)
    body = ask(client, "oturumlar", session_id=None).json()
    assert body["source"] == "template"
    assert runner.calls == [("list_sessions", {"limit": 5})]
    assert "1" in body["answer"]


COOLANT_STATS = {
    "count": 1200,
    "min": 31.0,
    "max": 104.0,
    "mean": 88.5,
    "unit": "degC",
}


class StatsRunner(FakeRunner):
    """FakeRunner that also offers `compute_signal_stats` (needs a session id and a signal)."""

    def __init__(self) -> None:
        super().__init__({**FakeRunner().results, "compute_signal_stats": COOLANT_STATS})

    async def list_tools(self) -> list[ToolSpec]:
        stats = ToolSpec(
            "compute_signal_stats",
            "Statistics of one signal.",
            {
                "properties": {**SESSION_PROPS, "signal": {"type": "string"}},
                "required": ["session_id", "signal"],
            },
        )
        return [*TOOLS, stats]


@pytest.mark.parametrize(
    ("question", "locale", "tool", "fragment"),
    [
        ("Motor hararet yaptı mı?", "tr", "compute_signal_stats", "En yüksek: 104 degC"),
        ("Did the engine overheat?", "en", "compute_signal_stats", "Highest: 104 degC"),
        ("Rölantide ne kadar kaldım?", "tr", "get_ride_summary", "dk"),
        ("How long did I idle?", "en", "get_ride_summary", "You rode"),
    ],
)
def test_overheat_and_idle_questions_are_answered(
    tmp_path: Path, question: str, locale: str, tool: str, fragment: str
) -> None:
    client, runner = make_client(
        tmp_path, FakeLlm(LlmError("down"), LlmError("down")), StatsRunner()
    )
    body = ask(client, question, session_id=None, locale=locale).json()
    assert body["source"] == "template" and fragment in body["answer"], body
    assert runner.calls[-1][0] == tool
    assert runner.calls[-1][1]["session_id"] == SID  # the newest session, from list_sessions
    if tool == "compute_signal_stats":
        assert runner.calls[-1][1]["signal"] == "did.COOLANT_TEMP"


def test_phrasing_prompt_keeps_names_and_units_together(tmp_path: Path) -> None:
    llm = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş yaklaşık 12,3 km sürdü.")
    client, _ = make_client(tmp_path, llm)
    assert ask(client).json()["source"] == "llm"
    prompt = llm.calls[-1]["messages"][-1]["content"]
    assert "signals[ride_distance].value (km): 12.3456" in prompt
    assert "signals[ride_time].value (s): 900" in prompt
    assert "session_id: " + SID in prompt


def test_template_for_summary_and_faults(tmp_path: Path) -> None:
    llm = FakeLlm(LlmError("down"), LlmError("down"))
    client, _ = make_client(tmp_path, llm)
    summary = ask(client, "last ride summary", session_id=SID, locale="en").json()
    assert summary["answer"] == "You rode 12.3 km in about 15 min."
    tr = ask(client, "son sürüş özeti", session_id=SID, locale="tr").json()
    assert tr["answer"] == "12,3 km sürdün, yaklaşık 15 dk."
    faults = ask(client, "arıza").json()
    assert "1 olası arıza" in faults["answer"]
    assert "tespit edilmiş arızalar değil" in faults["answer"]


def test_number_guard_rejects_invented_number(tmp_path: Path) -> None:
    llm = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş 99 km sürdü.")
    client, _ = make_client(tmp_path, llm)
    body = ask(client).json()
    assert body["source"] == "template"
    assert "99" not in body["answer"]
    assert "12,3 km" in body["answer"]


def test_number_guard_rejects_unit_conversion(tmp_path: Path) -> None:
    llm = FakeLlm(choice("get_ride_summary", session_id=SID), "Sürüş 15 dakika sürdü.")
    client, _ = make_client(tmp_path, llm)
    assert ask(client).json()["source"] == "template"


def test_unsupported(tmp_path: Path) -> None:
    client, runner = make_client(tmp_path, FakeLlm(choice(None)))
    body = ask(client, "yarın hava nasıl olacak").json()
    assert body["source"] == "unsupported"
    assert body["answer"] == templates.unsupported("tr")
    assert body["answer"].endswith("?") and len(body["chips"]) >= 2  # D-128 item 5, rung 4
    assert body["tool"] is None and body["result"] is None
    assert runner.calls == []


def test_tool_error_hides_details(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path, FakeLlm(choice("list_sessions")), FakeRunner(fail=True))
    response = ask(client)
    body = response.json()
    assert body["source"] == "error"
    assert body["answer"] == templates.error("tr")
    assert TOKEN not in response.text and "Traceback" not in response.text
    assert "boom" not in response.text


# --- HTTP contract -----------------------------------------------------------------------


def test_auth_422_and_openapi(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path, FakeLlm(choice(None)))
    assert client.post("/chat", json={"message": "x"}).status_code == 401
    assert (
        client.post(
            "/chat", json={"message": "x"}, headers={"Authorization": "Bearer no"}
        ).status_code
        == 401
    )
    for bad in ({"message": ""}, {"message": "   "}, {"message": "a" * 501}, {}):
        assert client.post("/chat", json=bad, headers=AUTH).status_code == 422
    assert ask(client, session_id="../etc").status_code == 422
    assert ask(client, locale="de").status_code == 422
    assert ask(client, "  " + "a" * 500 + "  ").status_code == 200  # stripped before the cap
    spec = client.get("/openapi.json").json()
    op = spec["paths"]["/chat"]["post"]
    assert op["tags"] == ["chat"]
    assert {"ChatRequest", "ChatResponse"} <= set(spec["components"]["schemas"])


def test_rate_limit(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path, FakeLlm(choice(None)), chat_rate_per_min=2)
    assert ask(client).status_code == 200
    assert ask(client).status_code == 200
    third = ask(client)
    assert third.status_code == 429
    assert third.json() == {"detail": "rate limited"}
    assert 1 <= int(third.headers["Retry-After"]) <= 60


def test_sliding_window_expires() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(1, 60.0, lambda: now[0])
    assert limiter.check("t") is None
    assert limiter.check("t") == 60.0
    assert limiter.check("other") is None
    now[0] = 61.0
    assert limiter.check("t") is None


def test_disabled_and_missing_extra(tmp_path: Path) -> None:
    off = Settings(data_dir=tmp_path / "d", api_token=TOKEN, max_upload_mb=1)
    response = TestClient(create_app(off)).post("/chat", json={"message": "x"}, headers=AUTH)
    assert response.status_code == 503
    assert response.json() == {"detail": "chat disabled"}
    on_without_service = Settings(
        data_dir=tmp_path / "d", api_token=TOKEN, max_upload_mb=1, chat_enabled=True
    )
    app = create_app(on_without_service, chat_service=None)
    app.state.settings  # noqa: B018 - app builds without the service when the extra is absent


def test_enabled_builds_real_service(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "d", api_token=TOKEN, max_upload_mb=1, chat_enabled=True
    )
    with TestClient(create_app(settings)):
        pass  # lifespan closes the httpx client without a request


# --- config ------------------------------------------------------------------------------


def test_llm_url_rules() -> None:
    assert check_llm_url("http://127.0.0.1:8081/v1/") == "http://127.0.0.1:8081/v1"
    assert check_llm_url("http://localhost:8081/v1")
    assert check_llm_url("http://[::1]:8081/v1")
    assert check_llm_url("https://llm.example.com/v1")
    for bad in ("http://192.168.1.5/v1", "http://llm.example.com/v1", "ftp://x/v1", "nonsense"):
        with pytest.raises(ValueError):
            check_llm_url(bad)
    assert check_llm_url("http://192.168.1.5/v1", allow_insecure_http=True)


def test_load_settings_chat_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEHICLE_CHAT_ENABLED", "1")
    monkeypatch.setenv("VEHICLE_LLM_URL", "http://10.0.0.5:8081/v1")
    with pytest.raises(ValueError, match="non-loopback"):
        load_settings()
    monkeypatch.setenv("VEHICLE_LLM_ALLOW_INSECURE_HTTP", "1")
    monkeypatch.setenv("VEHICLE_LLM_MODEL", "qwen")
    monkeypatch.setenv("VEHICLE_CHAT_RATE_PER_MIN", "3")
    monkeypatch.setenv("VEHICLE_MCP_COMMAND", "uvx vehicle-mcp")
    s = load_settings()
    assert (s.chat_enabled, s.llm_model, s.chat_rate_per_min, s.mcp_command) == (
        True,
        "qwen",
        3,
        "uvx vehicle-mcp",
    )
    monkeypatch.setenv("VEHICLE_CHAT_RATE_PER_MIN", "0")
    with pytest.raises(ValueError):
        load_settings()


def test_defaults_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("VEHICLE_CHAT_ENABLED", "VEHICLE_WEB_APP_DIR", "VEHICLE_CHAT_RATE_PER_MIN"):
        monkeypatch.delenv(name, raising=False)
    s = load_settings()
    assert not s.chat_enabled and s.web_app_dir is None and s.chat_rate_per_min == 10


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# --- static web client -------------------------------------------------------------------


def test_static_mount(tmp_path: Path) -> None:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<html>app</html>")
    on = Settings(data_dir=tmp_path / "d", api_token=TOKEN, max_upload_mb=1, web_app_dir=web)
    client = TestClient(create_app(on))
    assert client.get("/app/").text == "<html>app</html>"  # no auth on static files
    assert client.get("/app/missing.js").status_code == 404
    off = Settings(data_dir=tmp_path / "d", api_token=TOKEN, max_upload_mb=1)
    assert TestClient(create_app(off)).get("/app/").status_code == 404
    gone = Settings(
        data_dir=tmp_path / "d", api_token=TOKEN, max_upload_mb=1, web_app_dir=tmp_path / "nope"
    )
    assert TestClient(create_app(gone)).get("/app/").status_code == 404


# --- units -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("12,3 km", True),  # rounding, Turkish comma
        ("12.35 km", True),
        ("12,3456 km", True),
        ("yaklaşık 12 km", True),
        ("%85", True),
        ("85%", True),
        ("1.234,5 km", True),
        ("-3,2 derece", True),
        ("3,2 derece", False),  # sign dropped
        ("13 km", False),
        ("12,9 km", False),
        ("sürüş 2026-01-01 tarihinde", True),
        ("20 Ocak", False),
        ("sürüş yok", True),
        ("Toplam 3 sürüş", False),
        ("12km", True),
    ],
)
def test_number_guard_cases(answer: str, ok: bool) -> None:
    result = {"a": 12.3456, "b": "85", "c": 1234.5, "d": -3.2, "when": "2026-01-01T10:00"}
    assert numbers.numbers_grounded(answer, result) is ok


@pytest.mark.parametrize(
    "answer",
    [
        "That was fine.120 km/h was the top speed.",
        "Top speed:,120 km/h",
        "About ...120 km/h",
        "The top speed was .5 km/h",
    ],
)
def test_number_guard_sees_a_number_glued_to_punctuation(answer: str) -> None:
    assert not numbers.numbers_grounded(answer, {"max": {"value": 88.5, "unit": "km/h"}})
    assert numbers.numbers_grounded("All good.88.5 km/h, then 88.5.", {"max": {"value": 88.5}})


def test_number_guard_ids_and_bools() -> None:
    assert numbers.numbers_grounded(f"Oturum {SID}", {"session_id": SID})
    assert not numbers.numbers_grounded("1", {"flag": True})
    assert numbers.numbers_grounded("1.234 km", {"v": 1234})
    assert numbers.numbers_grounded("1.234 km", {"v": 1.234})
    assert numbers.numbers_grounded("1,234 km", {"v": 1.234})
    assert not numbers.numbers_grounded("1.2.3,4,5", {"v": 1})


def test_keywords() -> None:
    assert normalize("SÜRÜŞ ARIZA İstatistik") == "surus ariza istatistik"
    names = {"list_sessions", "get_ride_summary", "list_fault_catalog"}
    assert match_keywords("Motor ARIZASI var mı", names) == ("list_fault_catalog", {})
    assert match_keywords("last ride", names) == ("get_ride_summary", {})
    assert match_keywords("oturumlar", names) == ("list_sessions", {"limit": 5})
    assert match_keywords("merhaba", names) is None
    assert match_keywords("arıza", {"list_sessions"}) is None


def test_keyword_lists_come_from_locale_files() -> None:
    from vehicle_server.chat import keywords

    for locale in keywords.LOCALES:
        words = keywords.load_locale(locale)
        assert set(words) == {"faults", "overheat", "summary", "sessions"}
        assert all(words[rule] for rule in words)
    source = Path(keywords.__file__).read_text(encoding="utf-8")
    assert source.isascii()  # no Turkish text in code (D-125)


OVERHEAT_ARGS = {"signal": "did.COOLANT_TEMP"}
STATS_TOOLS = {"list_sessions", "get_ride_summary", "list_fault_catalog", "compute_signal_stats"}


@pytest.mark.parametrize(
    ("question", "tool", "arguments"),
    [
        ("Motor hararet yaptı mı?", "compute_signal_stats", OVERHEAT_ARGS),
        ("Did the engine overheat?", "compute_signal_stats", OVERHEAT_ARGS),
        ("Rölantide ne kadar kaldım?", "get_ride_summary", {}),
        ("How long did I idle?", "get_ride_summary", {}),
    ],
)
def test_overheat_and_idle_questions_route_to_a_tool(
    question: str, tool: str, arguments: dict[str, Any]
) -> None:
    assert match_keywords(question, STATS_TOOLS) == (tool, arguments)
    assert match_keywords(question, {"list_sessions"}) is None


def test_templates_generic_and_truncation() -> None:
    big = {f"k{i}": i for i in range(20)}
    text = templates.render("compare_sessions", big, "tr")
    assert len(text.splitlines()) == templates.MAX_LINES
    assert templates.render("x", "a\nb", "tr") == "a\nb"
    assert templates.render("x", [1, 2], "tr") == "2 kayıt"
    assert templates.render("x", [1, 2], "en") == "2 items"
    assert templates.render("x", {}, "tr") == "Sonuç boş."
    assert templates.render("x", {}) == "The result is empty."
    assert templates.render(
        "x", {"note": "n", "t": {"untrusted_text": "hi"}, "n": [1], "o": {"a": 1}}, "tr"
    ) == ("t: hi\nn: 1 kayıt\no: ...")
    assert templates.render("list_fault_catalog", {"available": False, "reason": "nope"}) == "nope"
    assert templates.fmt_number(3.0) == "3" and templates.fmt_number(3.5, "en") == "3.5"
    assert templates.fmt_number(3.5, "tr") == "3,5"
    assert templates._scalar(True, "tr") == "evet" and templates._scalar(False, "en") == "false"


def test_parse_tool_result() -> None:
    assert parse_tool_result({"a": 1}, ["x"]) == {"a": 1}
    assert parse_tool_result(None, ['{"a": 1}']) == {"a": 1}
    assert parse_tool_result(None, ["plain", "text"]) == "plain\ntext"


# --- real clients against fakes ----------------------------------------------------------


def _llm(handler: Any) -> OpenAiCompatLlm:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAiCompatLlm("http://127.0.0.1:8081/v1", "local", 5, client)


@pytest.mark.anyio
async def test_openai_compat_llm_request_and_errors() -> None:
    seen: list[httpx.Request] = []

    def ok(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": " merhaba "}}]})

    llm = _llm(ok)
    assert (
        await llm.complete([{"role": "user", "content": "x"}], schema={"type": "object"})
        == "merhaba"
    )
    sent = json.loads(seen[0].content)
    assert str(seen[0].url) == "http://127.0.0.1:8081/v1/chat/completions"
    assert sent["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert sent["model"] == "local" and sent["temperature"] == 0
    await llm.aclose()

    def refuse(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    for handler in (
        refuse,
        lambda r: httpx.Response(500),
        lambda r: httpx.Response(200, text="not json"),
        lambda r: httpx.Response(200, json={"choices": []}),
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]}),
    ):
        with pytest.raises(LlmError):
            await _llm(handler).complete([])


@pytest.mark.anyio
async def test_service_with_http_mock_llm() -> None:
    """End to end over the real OpenAI-compatible client: schema call, then phrasing call."""
    replies = [choice("get_ride_summary"), "Sürüş özeti hazır."]  # not a template tool (T83)
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": replies.pop(0)}}]})

    runner = FakeRunner()
    service = ChatService(_llm(handler), lambda _t: runner)
    from vehicle_server.chat.models import ChatRequest

    response = await service.answer(ChatRequest(message="bana yardımcı ol lütfen"), TOKEN)
    assert response.source == "llm" and runner.calls[-1][0] == "get_ride_summary"
    assert "response_format" in bodies[0] and "response_format" not in bodies[1]
    await service.aclose()


@pytest.mark.anyio
async def test_model_field_prefers_the_id_the_server_reports() -> None:
    """D-127 item 1: llama-server's own `model` field beats the configured value."""
    replies = [choice("get_ride_summary"), "Sürüş özeti hazır."]  # not a template tool (T83)

    def handler(request: httpx.Request) -> httpx.Response:
        content = replies.pop(0)
        return httpx.Response(
            200,
            json={"model": "qwen2.5-3b-q4.gguf", "choices": [{"message": {"content": content}}]},
        )

    service = ChatService(_llm(handler), lambda _t: FakeRunner())
    from vehicle_server.chat.models import ChatRequest

    response = await service.answer(ChatRequest(message="bana yardımcı ol lütfen"), TOKEN)
    assert response.source == "llm" and response.model is not None
    assert response.model.model_dump() == {
        "provider_id": "local",
        "label": "Local model",
        "model": "qwen2.5-3b-q4",
    }
    await service.aclose()


class _Result:
    def __init__(self, structured: Any = None, texts: tuple[str, ...] = (), error: bool = False):
        self.structured_content = structured
        self.content = [type("T", (), {"type": "text", "text": t})() for t in texts]
        self.is_error = error


class _Session:
    def __init__(self, result: _Result) -> None:
        self.result = result

    async def list_tools(self) -> Any:
        tool = type("Tool", (), {"name": "x", "description": None, "input_schema": {"a": 1}})()
        return type("L", (), {"tools": [tool]})()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> _Result:
        return self.result


@pytest.mark.anyio
async def test_mcp_runner_parsing_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("XDG_CACHE_HOME", "XDG_DATA_HOME"):
        monkeypatch.delenv(key, raising=False)
    runner = McpToolRunner("vehicle-mcp --flag", "http://127.0.0.1:8000", "tok")
    params = runner._params
    assert (params.command, params.args) == ("vehicle-mcp", ["--flag"])
    assert params.env == {"VEHICLE_SERVER_URL": "http://127.0.0.1:8000", "VEHICLE_API_TOKEN": "tok"}
    with pytest.raises(ValueError):
        McpToolRunner("  ", "u", "t")

    async def open_with(result: _Result) -> McpToolRunner:
        r = McpToolRunner("vehicle-mcp", "u", "t")

        async def fake_open() -> Any:
            return _Session(result)

        monkeypatch.setattr(r, "_open", fake_open)
        return r

    r = await open_with(_Result(structured={"v": 1}))
    assert await r.call_tool("x", {}) == {"v": 1}
    assert [t.name for t in await r.list_tools()] == ["x"]
    r = await open_with(_Result(texts=('{"v": 2}',)))
    assert await r.call_tool("x", {}) == {"v": 2}
    r = await open_with(_Result(texts=("boom secret",), error=True))
    with pytest.raises(ToolError) as info:
        await r.call_tool("x", {})
    assert "secret" not in str(info.value)
    await r.aclose()


def test_mcp_runner_forwards_only_knowledge_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    forwarded = {
        "VEHICLE_MCP_KNOWLEDGE_DB": "/data/knowledge.sqlite",
        "VEHICLE_MCP_MODEL_DIR": "/data/models",
        "VEHICLE_MCP_RAG_LOCALE_OVERRIDES": "1",
        "XDG_CACHE_HOME": "/data/cache",
        "XDG_DATA_HOME": "/data/share",
    }
    withheld = {
        "VEHICLE_API_TOKEN": "operator",
        "VEHICLE_SERVER_URL": "http://elsewhere",
        "VEHICLE_MCP_ALLOW_INSECURE_HTTP": "1",
        "VEHICLE_SECRET_KEY_FILE": "/secret",
    }
    for key, value in (forwarded | withheld).items():
        monkeypatch.setenv(key, value)
    env = McpToolRunner("vehicle-mcp", "http://127.0.0.1:8000", "caller")._params.env
    assert env == forwarded | {
        "VEHICLE_SERVER_URL": "http://127.0.0.1:8000",
        "VEHICLE_API_TOKEN": "caller",
    }


@pytest.mark.anyio
async def test_mcp_runner_spawn_failure_is_a_tool_error() -> None:
    runner = McpToolRunner("/nonexistent/vehicle-mcp-binary", "u", "t")
    with pytest.raises(ToolError, match="unavailable"):
        await runner.list_tools()
    await runner.aclose()


@pytest.mark.anyio
async def test_mcp_runner_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    monkeypatch.setattr("vehicle_server.chat.runner.TOOL_TIMEOUT_S", 0.05)
    runner = McpToolRunner("vehicle-mcp", "u", "t")

    async def slow() -> Any:
        await asyncio.sleep(1)

    monkeypatch.setattr(runner, "_open", slow)
    t0 = time.monotonic()
    with pytest.raises(ToolError):
        await runner.list_tools()
    assert time.monotonic() - t0 < 0.9


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("üç kez durdun", [3]),
        ("uc kez", [3]),
        ("ÜÇ", [3]),
        ("sıfır", [0]),
        ("yüz yirmi üç", [123]),
        ("iki bin", [2000]),
        ("bin", [1000]),
        ("bin beş yüz", [1500]),
        ("iki yüz bin", [200000]),
        ("yüz bir", [101]),
        ("on bir", [11]),
        ("doksan dokuz", [99]),
        ("bir buçuk saat", [1.5]),
        ("iki buçuk", [2.5]),
        ("yarım saat", [0.5]),
        ("üç beş", [3, 5]),
        ("yirmi on", [20, 10]),
        ("bir sorun yok", []),
        ("bir kez durdu", []),
        ("bir yüz", [100]),
    ],
)
def test_turkish_number_words(text: str, values: list[float]) -> None:
    assert [alts[0][0] for alts in numbers.extract_numbers(text, "tr")] == values


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("three stops", [3]),
        ("Three Stops", [3]),
        ("zero", [0]),
        ("twenty-one", [21]),
        ("one hundred and five", [105]),
        ("a hundred", [100]),
        ("two thousand", [2000]),
        ("thirteen", [13]),
        ("one of the stops", []),
        ("on the road", []),
        ("a stop", []),
        ("three four", [3, 4]),
        ("bir sorun", []),
        ("üç", []),
    ],
)
def test_english_number_words(text: str, values: list[float]) -> None:
    assert [alts[0][0] for alts in numbers.extract_numbers(text, "en")] == values


def test_number_words_are_off_without_a_locale() -> None:
    assert numbers.extract_numbers("üç three") == []
    assert numbers.numbers_grounded("üç kez", {"n": 1})


def test_number_word_guard_is_exact_and_locale_aware() -> None:
    assert numbers.numbers_grounded("üç kez durdun", {"stops": 3}, "tr")
    assert not numbers.numbers_grounded("üç kez durdun", {"stops": 4}, "tr")
    assert not numbers.numbers_grounded("iki buçuk saat", {"h": 2}, "tr")
    assert numbers.numbers_grounded("iki buçuk saat", {"h": 2.5}, "tr")
    assert not numbers.numbers_grounded("three stops", {"stops": 4}, "en")
    assert numbers.numbers_grounded("three stops, 3 km", {"stops": 3, "km": 3.0}, "en")
    assert numbers.numbers_grounded("on the road", {"stops": 3}, "en")
    assert not numbers.numbers_grounded("on iki durak", {"stops": 3}, "tr")
    assert numbers.numbers_grounded("bir sorun yok", {"stops": 3}, "tr")
    assert numbers.numbers_grounded("yüz yirmi üç", {"v": 123}, "tr")


def test_chat_locale_defaults_to_english_and_rejects_unknown_codes(tmp_path: Path) -> None:
    """One locale rule: `en` by default, an unknown code is a 422 (as for query parameters)."""
    client, _ = make_client(tmp_path, FakeLlm(choice(None)))
    default = client.post("/chat", json={"message": "what is the weather"}, headers=AUTH)
    assert default.status_code == 200
    assert default.json()["answer"] == templates.unsupported("en")
    assert ask(client, locale="de").status_code == 422


class TimedLlm(FakeLlm):
    """FakeLlm that reports llama-server timings like `OpenAiCompatLlm` does."""

    async def complete(self, messages, *, schema=None, max_tokens=300) -> str:  # type: ignore[no-untyped-def]
        from vehicle_server.chat.llm import REPORTED_TIMINGS
        from vehicle_server.chat.models import LlmTimings

        bucket = REPORTED_TIMINGS.get()
        if bucket is not None:
            bucket.append(LlmTimings(prompt_n=10, cache_n=5, prompt_ms=1.0, predicted_ms=2.0))
        return await super().complete(messages, schema=schema, max_tokens=max_tokens)


def test_default_chat_response_key_set_is_pinned(tmp_path: Path) -> None:
    """The exact JSON keys of a default /chat answer (top level, timings, tool_choice).

    `tool_choice` and `timings.predicted_n` are additive nullable fields that are always present
    (README "POST /chat"). A new or removed key is a contract change: update this test and the
    README together, deliberately.
    """
    llm = TimedLlm(choice("get_ride_summary", session_id=SID), "Sürüş yaklaşık 12,3 km sürdü.")
    client, _ = make_client(tmp_path, llm)
    body = ask(client).json()
    assert set(body) == {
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
    assert set(body["timings"]) == {
        "prompt_n",
        "cache_n",
        "prompt_ms",
        "predicted_ms",
        "predicted_n",
    }
    assert body["timings"]["predicted_n"] is None  # backend did not report it
    assert set(body["tool_choice"]) == {
        "outcome",
        "args_unchanged",
        "fallback",
        "latency_ms",
        "prompt_n",
        "cache_n",
        "predicted_n",
    }
    assert set(body["model"]) == {"provider_id", "label", "model"}
    assert set(body["tool"]) == {"name", "arguments"}
