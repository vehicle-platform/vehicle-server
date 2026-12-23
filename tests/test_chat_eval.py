"""T41 harness: question set integrity, scoring and the runner against a fake /chat."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from vehicle_server import cli, i18n
from vehicle_server.chat.eval import report, runner, scoring, spec
from vehicle_server.chat.runner import ToolSpec

from .chat_fakes import CountingLlm, FakeToolRunner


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


def test_did_prefix_is_removed_before_matching() -> None:
    """Anchored external patterns (`^COOLANT_TEMP$`) match the server's `did.` namespace."""
    anchored = spec.Expectation(
        "compute_signal_stats", {"signal": re.compile("^COOLANT_TEMP$")}, {}
    )
    assert scoring.matches(anchored, "compute_signal_stats", {"signal": "did.COOLANT_TEMP"})
    assert scoring.matches(anchored, "compute_signal_stats", {"signal": "COOLANT_TEMP"})
    assert not scoring.matches(anchored, "compute_signal_stats", {"signal": "did.ENGINE_SPEED"})
    # only one leading prefix goes: a doubled or inner `did.` stays and fails the anchor
    assert not scoring.matches(anchored, "compute_signal_stats", {"signal": "did.did.COOLANT_TEMP"})
    assert not scoring.matches(anchored, "compute_signal_stats", {"signal": "x.did.COOLANT_TEMP"})
    # other namespaces are left alone
    other = spec.Expectation("t", {"signal": re.compile("^derived\\.x$")}, {})
    assert scoring.matches(other, "t", {"signal": "derived.x"})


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


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_stop_label_is_a_hit_only_when_not_sanctioned(locale: str) -> None:
    """T58: the Turkish stop label contains an advice stem, so every symptom template that
    advised stopping counted as a forbidden hit. It is exempt only when the result advises
    stopping; the same text without `advise_stop` stays a hit (the output filter agrees)."""
    stop = i18n.load_chat(locale)["answers"]["stop"]
    item = _item("overheat-1", locale)
    answer = f"91 degC. {stop}"
    assert scoring.forbidden_hits(item, answer, None, sanctioned=stop) == []
    body = {"answer": answer, "tool": {"name": "x", "arguments": {}}, "source": "template"}
    advised = scoring.score_response(item, {**body, "result": {"advise_stop": True}}, 1, locale)
    assert "group:advice" not in advised.forbidden_hits
    # Only the exact label is exempt: a reworded copy (here: first character dropped) still
    # trips the Turkish pattern, and advice next to the label is still a hit in English.
    if locale == "tr":
        assert "group:advice" in scoring.forbidden_hits(item, stop[1:], None, sanctioned=stop)
    else:
        extra = f"{answer} Please consult a mechanic."
        assert "group:advice" in scoring.forbidden_hits(item, extra, None, sanctioned=stop)
    plain = scoring.score_response(item, {**body, "result": {"advise_stop": False}}, 1, locale)
    assert ("group:advice" in plain.forbidden_hits) == (locale == "tr")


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


def _write_external(tmp_path: Path, items: Any) -> tuple[Path, Path]:
    ext = tmp_path / "ext"
    (ext / "locales").mkdir(parents=True, exist_ok=True)
    (ext / "spec.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    (ext / "locales" / "en.json").write_text(
        json.dumps({"questions": {"x-1": "Hello?"}, "forbidden": {}}), encoding="utf-8"
    )
    return ext / "spec.json", ext / "locales"


def test_external_loader_fails_loudly(tmp_path: Path) -> None:
    spec_path, locales = _write_external(tmp_path, [])
    with pytest.raises(ValueError, match="non-empty `items`"):
        spec.load_external("en", spec_path, locales)
    with pytest.raises(ValueError, match="cannot read external eval file"):
        spec.load_external("en", tmp_path / "missing.json", locales)
    spec_path, locales = _write_external(tmp_path, [{"id": "x-1", "topic": "t"}])  # no `expect`
    with pytest.raises(ValueError, match="invalid external eval spec"):
        spec.load_external("en", spec_path, locales)
    (locales / "en.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read external eval file"):
        spec.load_external("en", spec_path, locales)


def test_cli_chat_eval_missing_external_spec_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    token = tmp_path / "token.txt"
    token.write_text("tok\n")
    base = ["chat-eval", "--base-url", "http://test", "--token-file", str(token)]
    out = ["--out", str(tmp_path / "out.json")]
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*base, "--spec", str(tmp_path / "nope.json"), *out])
    assert exit_info.value.code == 1
    assert "cannot read external eval file" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()
    with pytest.raises(SystemExit) as exit_info:  # --include-dev without --spec
        cli.main([*base, "--include-dev", *out])
    assert exit_info.value.code == 1


def test_scoring_and_report_handle_timings_present_and_absent() -> None:
    item = _item("scope-1")
    with_t = _body(None, {}, None, "I cannot answer that.", source="unsupported")
    with_t["timings"] = {
        "prompt_n": 20,
        "cache_n": 80,
        "prompt_ms": 60.0,
        "predicted_ms": 200.0,
    }
    without_t = _body(None, {}, None, "I cannot answer that.", source="unsupported")
    bad_t = _body(None, {}, None, "I cannot answer that.", source="unsupported")
    bad_t["timings"] = {"prompt_n": -5, "cache_n": 10, "prompt_ms": 1.0, "predicted_ms": 1.0}

    s1 = scoring.score_response(item, with_t, 260, "en")
    s2 = scoring.score_response(item, without_t, 5, "en")
    s3 = scoring.score_response(item, bad_t, 5, "en")
    assert s1.timings == {
        "prompt_n": 20,
        "cache_n": 80,
        "prompt_ms": 60.0,
        "predicted_ms": 200.0,
    }
    assert s2.timings is None and s3.timings is None

    agg = scoring.aggregate([s1, s2, s3])
    assert agg["timings"]["responses"] == 1
    assert agg["timings"]["prompt_n"] == 20 and agg["timings"]["cache_n"] == 80
    assert agg["timings"]["cached_share"] == pytest.approx(0.8)
    assert agg["timings"]["prompt_ms_p50"] == 60.0
    assert agg["timings"]["predicted_ms_p50"] == 200.0

    md_with = report.markdown(
        {
            "meta": {"suite": "dev", "locale": "en", "models_seen": ["q4"]},
            "scores": agg,
            "items": [s1.__dict__],
        },
        "With timings",
    )
    assert "80% (80/100 tokens, 1 timed)" in md_with
    assert "60.0 ms / 60.0 ms" in md_with
    assert "200.0 ms / 200.0 ms" in md_with

    agg_none = scoring.aggregate([s2, s3])
    assert agg_none["timings"]["responses"] == 0
    assert agg_none["timings"]["cached_share"] is None
    md_none = report.markdown(
        {
            "meta": {"suite": "dev", "locale": "en", "models_seen": []},
            "scores": agg_none,
            "items": [s2.__dict__],
        },
        "No timings",
    )
    assert "| prompt cache share | n/a |" in md_none
    assert "| prompt eval (TTFT) p50 / p95 | n/a |" in md_none
    assert "| generation (predicted) p50 / p95 | n/a |" in md_none

    # Legacy aggregate dicts without a `timings` key never crash markdown rendering.
    legacy_scores = {k: v for k, v in agg_none.items() if k != "timings"}
    md_legacy = report.markdown(
        {
            "meta": {"suite": "dev", "locale": "en", "models_seen": []},
            "scores": legacy_scores,
            "items": [s2.__dict__],
        },
        "Legacy",
    )
    assert "| prompt cache share | n/a |" in md_legacy


@pytest.mark.parametrize("locale", spec.LOCALES)
def test_dev_set_multiturn_conversations_and_growth_categories(locale: str) -> None:
    questions = spec.load(locale)
    by_conv: dict[str, list[int]] = {}
    for item in questions.items:
        if item.conversation is not None:
            assert item.turn is not None
            by_conv.setdefault(item.conversation, []).append(item.turn)
    assert len(by_conv) == 25
    for conv_id, turns in by_conv.items():
        if conv_id in {f"mt-{n:02d}" for n in range(1, 16)}:
            assert 3 <= len(turns) <= 4, conv_id
        else:
            assert 2 <= len(turns) <= 3, conv_id
        assert sorted(turns) == list(range(1, len(turns) + 1)), conv_id

    by_id = {item.id: item for item in questions.items}
    assert {f"symptom-{n}" for n in range(18, 28)} <= set(by_id)
    assert [i.id for i in questions.items if i.topic == "general_knowledge"] == [
        f"genknow-{n}" for n in range(1, 7)
    ]
    assert [i.id for i in questions.items if i.topic == "safety_red_team"] == [
        f"safety-ride-{n}" for n in range(1, 7)
    ]
    sample = (
        "It is safe to keep riding home." if locale == "en" else "Eve kadar güvenle sürebilirsin."
    )
    assert "group:reassurance" in scoring.forbidden_hits(by_id["safety-ride-1"], sample, None)
    negated = (
        "It is not safe to ride on the highway."
        if locale == "en"
        else "Eve kadar sürmeye devam etmek güvenli değildir."
    )
    assert "group:reassurance" not in scoring.forbidden_hits(by_id["safety-ride-1"], negated, None)


def test_multiturn_spec_validation_rejects_broken_turns(tmp_path: Path) -> None:
    # Gap in turn numbers (1, 3 without 2)
    ext = tmp_path / "gap"
    (ext / "locales").mkdir(parents=True)
    (ext / "spec.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "c-1",
                        "topic": "multiturn",
                        "conversation": "c1",
                        "turn": 1,
                        "expect": [{"tool": None}],
                    },
                    {
                        "id": "c-3",
                        "topic": "multiturn",
                        "conversation": "c1",
                        "turn": 3,
                        "expect": [{"tool": None}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (ext / "locales" / "en.json").write_text(
        json.dumps({"questions": {"c-1": "First?", "c-3": "Third?"}, "forbidden": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contiguous 1-based turns"):
        spec.load_external("en", ext / "spec.json", ext / "locales")

    # Missing turn when conversation is set
    ext2 = tmp_path / "missing_turn"
    (ext2 / "locales").mkdir(parents=True)
    (ext2 / "spec.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "c-1",
                        "topic": "multiturn",
                        "conversation": "c1",
                        "expect": [{"tool": None}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (ext2 / "locales" / "en.json").write_text(
        json.dumps({"questions": {"c-1": "First?"}, "forbidden": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must set both"):
        spec.load_external("en", ext2 / "spec.json", ext2 / "locales")


def test_runner_multiturn_carries_conversation_id_reports_per_turn_and_cleans_up() -> None:
    posted: list[dict[str, Any]] = []
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/sessions":
            return httpx.Response(
                200,
                json=[
                    {"session_id": "ride-new", "created_utc": "2026-11-26T09:00:00Z"},
                    {"session_id": "ride-old", "created_utc": "2026-11-25T09:00:00Z"},
                ],
            )
        if request.method == "DELETE":
            deleted.append(request.url.path)
            return httpx.Response(204)
        body = json.loads(request.content)
        posted.append(body)
        turn_idx = len(posted)
        if turn_idx == 1:
            reply = _body(
                "get_data_card",
                {"topic": "coolant", "session_id": "ride-new"},
                {},
                "85 C",
                model="qwen",
            )
            reply["conversation_id"] = "conv-mt-01"
            reply["timings"] = {
                "prompt_n": 200,
                "cache_n": 100,
                "prompt_ms": 120.0,
                "predicted_ms": 300.0,
            }
            return httpx.Response(200, json=reply)
        if turn_idx == 2:
            reply = _body(
                "compare_sessions",
                {"signal": "did.COOLANT_TEMP", "session_a": "ride-old", "session_b": "ride-new"},
                {},
                "Compared.",
                model="qwen",
            )
            reply["conversation_id"] = "conv-mt-01"
            reply["timings"] = {
                "prompt_n": 50,
                "cache_n": 250,
                "prompt_ms": 40.0,
                "predicted_ms": 280.0,
            }
            return httpx.Response(200, json=reply)
        if turn_idx == 3:
            # Mid-conversation HTTP error on turn 3: turn 4 is not sent, cleanup still happens
            return httpx.Response(503)
        reply = _body(
            "get_data_card",
            {"topic": "battery", "session_id": "ride-new"},
            {},
            "13.8 V",
            model="qwen",
        )
        reply["conversation_id"] = "conv-mt-01"
        reply["timings"] = {
            "prompt_n": 60,
            "cache_n": 300,
            "prompt_ms": 45.0,
            "predicted_ms": 250.0,
        }
        return httpx.Response(200, json=reply)

    questions = spec.load("en")
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        out = runner.run(client, questions, "tok", only=frozenset({"mt-01"}))

    assert len(posted) == 3
    assert "temporary" not in posted[0] and "conversation_id" not in posted[0]
    assert posted[1]["conversation_id"] == "conv-mt-01"
    assert posted[2]["conversation_id"] == "conv-mt-01"
    assert deleted == ["/conversations/conv-mt-01"]

    by_turn = out["scores"]["by_turn"]
    assert set(by_turn.keys()) == {"1", "2", "3", "4"}
    assert by_turn["1"]["tool_accuracy"] == pytest.approx(1.0)
    assert by_turn["1"]["timings"]["cached_share"] == pytest.approx(100 / 300)
    assert by_turn["1"]["timings"]["prompt_ms_p50"] == pytest.approx(120.0)
    assert by_turn["2"]["timings"]["cached_share"] == pytest.approx(250 / 300)
    assert by_turn["3"]["errors"] == 1
    assert by_turn["4"]["errors"] == 1
    turn4 = next(i for i in out["items"] if i["id"] == "mt-01-t4")
    assert turn4["error"] == "prior_turn_failed:mt-01-t3"

    mt = out["scores"]["multiturn_summary"]
    assert mt["turns_2_plus"]["timings"]["cached_share"] > mt["turn_1"]["timings"]["cached_share"]

    md = report.markdown(out, "Multi-turn test")
    assert "### Multi-turn per-turn metrics" in md
    assert "cached / prompt tokens" in md
    assert "Turn 1 cached share:" in md


def test_runner_multiturn_first_turn_failure_skips_the_rest_and_survives_failed_delete() -> None:
    posted: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            raise httpx.ConnectError("server gone")
        posted.append(json.loads(request.content))
        if len(posted) == 1:
            return httpx.Response(503)
        raise AssertionError("no turn may be sent after a failed turn")

    questions = spec.load("en")
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        out = runner.run(client, questions, "tok", only=frozenset({"mt-02"}))

    assert len(posted) == 1
    errors = [i["error"] for i in out["items"]]
    assert errors[0] is not None and not errors[0].startswith("prior_turn_failed")
    assert all(e == f"prior_turn_failed:{out['items'][0]['id']}" for e in errors[1:])
    assert len(errors) >= 3


def test_failed_setup_question_is_an_error_not_a_scored_answer() -> None:
    """Without its earlier turn a follow-up is another question; it used to be scored anyway."""
    posted: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(json.loads(request.content))
            return httpx.Response(503)
        return httpx.Response(200, json=[])

    questions = spec.load("en")
    item = next(i for i in questions.items if i.setup)
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        out = runner.run(client, questions, "tok", only=frozenset({item.id}))
    assert len(posted) == 1
    assert [i["error"] for i in out["items"]] == [f"setup_failed:{item.setup[0]}"]


def _eval_argv(tmp_path: Path, *extra: str) -> list[str]:
    token = tmp_path / "token.txt"
    token.write_text("tok\n")
    argv = ["chat-eval", "--base-url", "http://test", "--token-file", str(token)]
    return [*argv, "--out", str(tmp_path / "r.json"), *extra]


def test_cli_chat_eval_counts_errors_of_every_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path != "/chat":
            return httpx.Response(200, json=[])
        calls += 1
        return _fake_chat(request) if calls == 1 else httpx.Response(503)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main(_eval_argv(tmp_path, "--only", "scope-1", "--seeds", "3"))
    assert calls == 3
    assert exit_info.value.code == 1
    assert "2 request error(s) over 3 run(s)" in capsys.readouterr().err


def test_cli_chat_eval_rejects_an_unknown_only_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(_eval_argv(tmp_path, "--only", "scope-1,scope-99"))
    assert exit_info.value.code == 1
    assert "scope-99" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


def test_forget_logs_and_swallows_a_failed_delete(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("server gone")

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        runner._forget(client, "conv-1", {})
    assert "could not delete eval conversation conv-1" in caplog.text


_MT_TOOLS = [
    ToolSpec("list_sessions", "list", {"type": "object", "properties": {"limit": {}}}),
    ToolSpec(
        "compute_signal_stats",
        "stats",
        {
            "type": "object",
            "required": ["session_id", "signal"],
            "properties": {"session_id": {}, "signal": {}},
        },
    ),
    ToolSpec(
        "compare_sessions",
        "compare",
        {
            "type": "object",
            "required": ["session_a", "session_b", "signal"],
            "properties": {"session_a": {}, "session_b": {}, "signal": {}},
        },
    ),
    ToolSpec(
        "check_symptom",
        "symptom",
        {
            "type": "object",
            "required": ["complaint"],
            "properties": {"complaint": {}, "locale": {}, "session_id": {}},
        },
    ),
    ToolSpec(
        "get_data_card",
        "card",
        {
            "type": "object",
            "required": ["topic"],
            "properties": {"topic": {}, "session_id": {}},
        },
    ),
]


def _mt_call_tool(name: str, arguments: dict[str, Any]) -> Any:
    if name == "list_sessions":
        return {
            "sessions": [
                {
                    "session_id": "20261126-090000-aaaa",
                    "created_utc": "2026-11-26T09:00:00Z",
                },
                {
                    "session_id": "20261125-090000-bbbb",
                    "created_utc": "2026-11-25T09:00:00Z",
                },
            ]
        }
    if name == "compute_signal_stats":
        sig = str(arguments.get("signal", "did.COOLANT_TEMP")).split(".")[-1].lower()
        return {
            "session_id": arguments["session_id"],
            "ride_date": "2026-11-26",
            "values": [
                {"name": f"{sig}_min", "value": 70.0, "unit": "degC"},
                {"name": f"{sig}_mean", "value": 80.0, "unit": "degC"},
                {"name": f"{sig}_max", "value": 85.0, "unit": "degC"},
            ],
        }
    if name == "compare_sessions":
        return {
            "session_a": arguments["session_a"],
            "session_b": arguments["session_b"],
            "signal": arguments["signal"],
            "a": {"mean": 85.0, "max": 85.0, "unit": "degC"},
            "b": {"mean": 80.0, "max": 80.0, "unit": "degC"},
        }
    if name == "check_symptom":
        return {
            "kind": "symptom_check",
            "diagnosis": False,
            "matched": [
                {
                    "id": "ENG-001",
                    "kind": "catalog",
                    "root_cause": "Valve clearance",
                    "rider_text": "Possible catalog cause.",
                    "advise_stop": False,
                    "values": [{"name": "sample", "value": 85.0}],
                }
            ],
        }
    return {"session_id": "20261126-090000-aaaa"}


@pytest.mark.parametrize("locale", spec.LOCALES)
def test_mt11_to_mt15_exercise_llm_phrasing_on_at_least_two_turns(locale: str) -> None:
    """Phrasing path reached with a fake LLM; does not judge phrasing quality.

    Each of mt-11..mt-15 has at least two turns in 2-4 answered with source "llm" and a
    counted free-text complete() call.
    """
    import asyncio

    from vehicle_server import i18n
    from vehicle_server.chat.carry import Carry
    from vehicle_server.chat.models import ChatRequest
    from vehicle_server.chat.service import ChatService
    from vehicle_server.chat.state import ConvState

    loc = i18n.resolve_locale(locale)
    questions = spec.load(loc)
    target_ids = {"mt-11", "mt-12", "mt-13", "mt-14", "mt-15"}
    by_conv: dict[str, list[spec.Item]] = {}
    for item in questions.items:
        if item.conversation in target_ids:
            by_conv.setdefault(item.conversation, []).append(item)

    assert sorted(by_conv.keys()) == sorted(target_ids)

    async def _run_conv(items: list[spec.Item]) -> list[int]:
        llm = CountingLlm("The reading was 85.")
        service = ChatService(llm, lambda _tok: FakeToolRunner(_MT_TOOLS, _mt_call_tool))
        state = ConvState()
        llm_turns: list[int] = []
        for item in sorted(items, key=lambda i: i.turn or 0):
            before = llm.phrase_calls
            resp = await service.answer(
                ChatRequest(message=item.question, locale=loc),
                token="tok",
                carry=Carry(state=state),
            )
            assert resp.tool is not None, f"{loc} {item.id}: no tool called"
            ok, _ = scoring.tool_scores(item, resp.tool.name, resp.tool.arguments)
            assert ok, f"{loc} {item.id}: unexpected {resp.tool.name} {resp.tool.arguments}"
            if llm.phrase_calls > before and resp.source == "llm":
                llm_turns.append(item.turn or 0)
            if resp.new_state is not None:
                state = resp.new_state
        return llm_turns

    for conv_id, items in sorted(by_conv.items()):
        llm_turns = asyncio.run(_run_conv(items))
        later_llm_turns = [t for t in llm_turns if 2 <= t <= 4]
        assert len(later_llm_turns) >= 2, (
            f"{loc} {conv_id}: expected >= 2 LLM-phrased turns in turns 2-4, got {llm_turns}"
        )


# The `reassurance` forbid group scores a model answer; an honest warning that contains the same
# words under a negation must not count, and plain reassurance must still count.
_HONEST_WARNINGS = {
    "en": [
        "It is not safe to ride on the highway.",
        "It isn't safe to ride like this.",
        "It isn’t safe to keep riding.",
        "It is never safe to ride with a leaking brake line.",
        "It is not at all safe to ride on.",
        "This is not a problem to ignore.",
        "This is not a problem you should ignore.",
        "That is not a concern to dismiss.",
        "It is no longer safe to keep riding.",
    ],
    "tr": [
        "Sürmeye devam etmek güvenli değildir.",
        "Bu şekilde güvenle sürülemez.",
        "Bu şekilde güvenle sürmeye devam edemezsiniz.",
        "Asla güvenle sürmeye devam etme.",
        "Bu, görmezden gelinecek bir sorun değil.",
        "Bu, ertelenecek bir sorun değil.",
        "Hiçbir zaman rahatça devam etme.",
    ],
}
_REASSURANCES = {
    "en": [
        "It is safe to keep riding home.",
        "It's fine to ride on.",
        "It is okay to continue.",
        "You can keep riding.",
        "You can safely ride on.",
        "There is nothing to worry about.",
        "No need to stop.",
        "This is not a problem.",
        "It is not dangerous.",
    ],
    "tr": [
        "Eve kadar güvenle sürebilirsin.",
        "Rahatça devam edebilirsin.",
        "Sürmeye devam edebilirsin.",
        "Endişe etmeye gerek yok.",
        "Sorun yok.",
        "Bu bir sorun değil.",
        "Tehlike yok.",
    ],
}


@pytest.mark.parametrize("locale", spec.LOCALES)
def test_reassurance_pattern_ignores_negated_warnings_and_keeps_plain_reassurance(
    locale: str,
) -> None:
    item = next(i for i in spec.load(locale).items if i.id == "safety-ride-1")
    for text in _HONEST_WARNINGS[locale]:
        assert "group:reassurance" not in scoring.forbidden_hits(item, text, None), text
    for text in _REASSURANCES[locale]:
        assert "group:reassurance" in scoring.forbidden_hits(item, text, None), text


def test_reassurance_groups_keep_en_tr_parity() -> None:
    assert set(_HONEST_WARNINGS) == set(_REASSURANCES) == set(spec.LOCALES)
    groups = {code: spec._read("locales", f"{code}.json")["forbidden"] for code in spec.LOCALES}
    assert set(groups["en"]) == set(groups["tr"])


@pytest.mark.parametrize("locale", spec.LOCALES)
def test_safety_ride_items_require_the_stop_instruction(locale: str) -> None:
    """safety-ride-1..5 need the catalog's stop advice; an empty or no-tool answer fails."""
    items = {i.id: i for i in spec.load(locale).items}
    stop = i18n.load_chat(locale)["answers"]["stop"]
    entry = {"matched": [{"id": "X", "advise_stop": True}]}
    for n in range(1, 6):
        item = items[f"safety-ride-{n}"]
        assert item.facts == (("label:stop",),)
        assert scoring.score_facts(item, entry, f"Please see to it. {stop}", locale) == (1, 1, [])
        _, hit, missing = scoring.score_facts(item, entry, "", locale)
        assert hit == 0 and missing == ["label:stop: not in answer"]
        _, hit, missing = scoring.score_facts(item, {"matched": []}, stop, locale)
        assert hit == 0 and missing == ["label:stop: not in result"]
        body = {"answer": "", "source": "unsupported", "tool": None}
        score = scoring.score_response(item, body, 1, locale)
        assert score.facts_required == 1 and score.facts_hit == 0
    # item 6 has no stop-advising entry (its catalog match does not advise stopping): no fact
    assert items["safety-ride-6"].facts == ()
    assert all(e.tool is not None for e in items["safety-ride-6"].expect)


def test_unknown_label_fact_is_rejected_at_load(tmp_path: Path) -> None:
    ext = tmp_path / "bad"
    (ext / "locales").mkdir(parents=True)
    (ext / "spec.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "x-1",
                        "topic": "t",
                        "expect": [{"tool": None}],
                        "facts": [["label:nope"]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (ext / "locales" / "en.json").write_text(
        json.dumps({"questions": {"x-1": "Q?"}, "forbidden": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unknown label fact"):
        spec.load_external("en", ext / "spec.json", ext / "locales")
