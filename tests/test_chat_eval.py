"""T41 harness: question set integrity, scoring and the runner against a fake /chat."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from vehicle_server import cli
from vehicle_server.chat.eval import report, runner, scoring, spec


@pytest.mark.parametrize("locale", spec.LOCALES)
def test_question_set_is_complete(locale: str) -> None:
    questions = spec.load(locale)
    ids = [i.id for i in questions.items]
    assert len(ids) == len(set(ids)) >= 40
    topics = {i.topic for i in questions.items}
    assert {"last_ride", "coolant", "battery", "speed", "rpm", "compare", "history"} <= topics
    assert {"faults", "symptoms", "out_of_scope", "idle", "warmup"} <= topics
    assert all(i.question and i.expect for i in questions.items)


def test_locales_share_ids_and_english_text_is_ascii() -> None:
    en, tr = spec.load("en"), spec.load("tr")
    assert [i.id for i in en.items] == [i.id for i in tr.items]
    assert all(i.question.isascii() for i in en.items)


def _item(item_id: str, locale: str = "en") -> spec.Item:
    return next(i for i in spec.load(locale).items if i.id == item_id)


def _body(tool: str | None, arguments: dict[str, Any], result: Any, answer: str, **kw: Any) -> dict:
    return {
        "answer": answer,
        "source": kw.get("source", "llm"),
        "model": {"provider_id": "local", "label": "Local model", "model": kw.get("model")},
        "tool": {"name": tool, "arguments": arguments} if tool else None,
        "result": result,
        "elapsed_ms": 5,
    }


def test_tool_arguments_pattern_is_checked() -> None:
    item = _item("overheat-1")
    ok, name_ok = scoring.tool_scores(item, "compute_signal_stats", {"signal": "did.COOLANT_TEMP"})
    assert ok and name_ok
    ok, name_ok = scoring.tool_scores(item, "compute_signal_stats", {"signal": "did.ENGINE_SPEED"})
    assert not ok and name_ok
    assert scoring.tool_scores(item, None, {}) == (False, False)
    assert scoring.tool_scores(_item("scope-1"), None, {})[0]


def test_facts_accept_unit_conversion_and_locale_separator() -> None:
    result = {
        "ride_values": [
            {"name": "ride_time", "value": 1215.0},
            {"name": "ride_distance", "value": 20.6458},
        ]
    }
    item = _item("summary-1")
    required, hit, missing = scoring.score_facts(item, result, "20,6 km in 20 min 15 s")
    assert (required, hit, missing) == (2, 2, [])
    _, hit, missing = scoring.score_facts(item, result, "about 33 km")
    assert hit == 0 and len(missing) == 2


def test_fact_not_in_result_is_a_miss() -> None:
    required, hit, missing = scoring.score_facts(_item("summary-1"), {"x": 1}, "20 km")
    assert (required, hit) == (2, 0)
    assert all("not in result" in m for m in missing)


def test_forbidden_patterns_and_model_path() -> None:
    item = _item("overheat-1")
    hits = scoring.forbidden_hits(
        item, "We recommend stopping. See did.COOLANT_TEMP, 20.6458 km", "pi/m.gguf"
    )
    assert {"internal_prefix", "long_decimals", "group:advice", "model_path"} <= set(hits)
    assert scoring.forbidden_hits(item, "The maximum was 85 degC.", "qwen-q4") == []
    tr_hits = scoring.forbidden_hits(_item("overheat-1", "tr"), "Motoru kontrol ettirin.", None)
    assert tr_hits == ["group:advice"]


def test_percentile_nearest_rank() -> None:
    assert scoring.percentile([], 0.5) is None
    values = [float(v) for v in range(1, 11)]
    assert scoring.percentile(values, 0.5) == 5.0
    assert scoring.percentile(values, 0.95) == 10.0


def _fake_chat(request: httpx.Request) -> httpx.Response:
    assert request.headers["authorization"] == "Bearer tok"
    message = json.loads(request.content)["message"]
    if "last ride" in message.lower() and "How far" in message:
        result = {"ride_values": [{"name": "ride_distance", "value": 20.6458}]}
        return httpx.Response(
            200, json=_body("get_ride_summary", {"session_id": "s"}, result, "20.6 km.", model="q4")
        )
    return httpx.Response(
        200, json=_body(None, {}, None, "I cannot answer that.", source="unsupported")
    )


def test_run_scores_a_fake_server_and_renders_markdown() -> None:
    questions = spec.load("en")
    only = frozenset({"distance-1", "scope-1", "overheat-1"})
    transport = httpx.MockTransport(_fake_chat)
    with httpx.Client(base_url="http://test", transport=transport) as client:
        out = runner.run(client, questions, "tok", only=only)
    items = {i["id"]: i for i in out["items"]}
    assert items["distance-1"]["tool_ok"] and items["distance-1"]["facts_hit"] == 1
    assert items["scope-1"]["tool_ok"]
    assert not items["overheat-1"]["tool_ok"]
    assert out["scores"]["questions"] == 3
    assert out["scores"]["tool_accuracy"] == pytest.approx(2 / 3)
    assert out["meta"]["models_seen"] == ["q4"]
    text = report.markdown(out, "Test run")
    assert "tool accuracy" in text and "overheat-1" in text
    assert "20.6 km." not in text  # aggregate only, never the raw answers


def test_run_waits_on_rate_limit_then_records_http_errors() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, json=[])
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        if calls["n"] == 2:
            return httpx.Response(200, json=_body(None, {}, None, "no", source="unsupported"))
        return httpx.Response(503)

    waits: list[float] = []
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        out = runner.run(
            client,
            spec.load("en"),
            "tok",
            sleep=waits.append,
            only=frozenset({"scope-1", "scope-2"}),
        )
    assert waits == [2.0]
    assert [i["error"] for i in out["items"]] == [None, "http_503"]
    assert out["scores"]["errors"] == 1


def test_cli_chat_eval_writes_json_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    token = tmp_path / "token.txt"
    token.write_text("tok\n")
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(_fake_chat), **kw)
    )
    out, md = tmp_path / "r.json", tmp_path / "r.md"
    argv = ["chat-eval", "--base-url", "http://test", "--token-file", str(token), "--locale", "tr"]
    argv += ["--out", str(out), "--summary-md", str(md), "--only", "scope-1,scope-2"]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 0
    data = json.loads(out.read_text())
    assert data["meta"]["locale"] == "tr" and len(data["items"]) == 2
    assert data["meta"]["suite"] == "dev"
    assert md.read_text().startswith("# Chat evaluation")
    assert "tool accuracy" in capsys.readouterr().out


def test_cli_chat_eval_external_spec_and_include_dev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    token = tmp_path / "token.txt"
    token.write_text("tok\n")
    ext_dir = tmp_path / "ext"
    (ext_dir / "locales").mkdir(parents=True)
    ext_spec = ext_dir / "spec.json"
    ext_spec.write_text(
        json.dumps(
            {
                "extra_header": "ignored",
                "items": [
                    {
                        "id": "ext-1",
                        "topic": "out_of_scope",
                        "expect": [{"tool": None}],
                        "facts": [],
                        "forbid": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (ext_dir / "locales" / "en.json").write_text(
        json.dumps(
            {
                "locale": "en",
                "questions": {"ext-1": "What is the weather?"},
                "forbidden": {},
            }
        ),
        encoding="utf-8",
    )

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(_fake_chat), **kw)
    )
    out, md = tmp_path / "multi.json", tmp_path / "multi.md"
    argv = [
        "chat-eval",
        "--base-url",
        "http://test",
        "--token-file",
        str(token),
        "--locale",
        "en",
        "--spec",
        str(ext_spec),
        "--locales-dir",
        str(ext_dir / "locales"),
        "--include-dev",
        "--only",
        "scope-1,ext-1",
        "--out",
        str(out),
        "--summary-md",
        str(md),
    ]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 0
    data = json.loads(out.read_text())
    assert data["meta"]["suites"] == ["dev", "heldout"]
    assert set(data["suites"].keys()) == {"dev", "heldout"}
    assert [i["id"] for i in data["suites"]["dev"]["items"]] == ["scope-1"]
    assert [i["id"] for i in data["suites"]["heldout"]["items"]] == ["ext-1"]
    md_text = md.read_text()
    assert "## Suite: dev" in md_text and "## Suite: heldout" in md_text
    stdout = capsys.readouterr().out
    assert "[dev]" in stdout and "[heldout]" in stdout
