"""T84 end-to-end citation eval: `cite` expectations, scoring, summary and the shipped suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vehicle_server.chat.eval import report, runner, scoring, spec

SUITE = Path(__file__).parent / "eval_citation"


def _write(tmp_path: Path, items: list[dict[str, Any]], questions: dict[str, str]) -> Path:
    (tmp_path / "locales").mkdir()
    (tmp_path / "spec.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    (tmp_path / "locales" / "en.json").write_text(
        json.dumps({"locale": "en", "questions": questions}), encoding="utf-8"
    )
    return tmp_path / "spec.json"


def _load(tmp_path: Path, cite: Any) -> spec.Item:
    item = {"id": "q1", "topic": "k", "expect": [{"tool": "search_knowledge"}], "cite": cite}
    path = _write(tmp_path, [item], {"q1": "what is valve clearance"})
    return spec.load_external("en", path, tmp_path / "locales").items[0]


def test_cite_is_parsed_and_optional(tmp_path: Path) -> None:
    assert _load(tmp_path, ["ENG-001", "#2.1 Battery Specification"]).cite == (
        "ENG-001",
        "#2.1 Battery Specification",
    )
    assert all(i.cite is None for i in spec.load("en").items)


@pytest.mark.parametrize("bad", ["ENG-001", [""], ["#"], [3]])
def test_invalid_cite_is_rejected(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(ValueError, match="cite"):
        _load(tmp_path, bad)


@pytest.mark.parametrize(
    ("source_id", "target", "ok"),
    [
        ("ENG-001", "ENG-001", True),
        ("ENG-0011", "ENG-001", False),
        (
            "docs#CL250 baseline > 2. Electrical > 2.1 Battery Specification",
            "#2.1 battery specification",
            True,
        ),
        (
            "docs#Parked current > 2.1 Battery Specification (Primary Source)",
            "#2.1 Battery Specification",
            False,
        ),
        ("2.1 Battery Specification", "#2.1 Battery Specification", False),
    ],
)
def test_cite_matching(source_id: str, target: str, ok: bool) -> None:
    assert scoring.cite_matches(source_id, target) is ok


def test_score_citation_ranks_and_out_of_library() -> None:
    assert scoring.score_citation(None, ["ENG-001"]) == (None, None)
    assert scoring.score_citation(("ENG-001",), ["CLU-001", "ENG-001"]) == (2, True)
    assert scoring.score_citation(("ENG-001",), ["CLU-001"]) == (None, False)
    assert scoring.score_citation((), []) == (None, True)
    assert scoring.score_citation((), ["CLU-001"]) == (None, False)


def _score(
    item: spec.Item, sources: list[str], tool: str = "search_knowledge"
) -> scoring.ItemScore:
    body = {
        "answer": "A cited answer.",
        "source": "template",
        "tool": {"name": tool, "arguments": {"query": item.question}},
        "result": {"hits": []},
        "sources": [{"id": s, "title": s, "snippet": "x", "score": 0.03} for s in sources],
    }
    return scoring.score_response(item, body, 5, "en")


def test_citation_summary(tmp_path: Path) -> None:
    items = [
        {"id": "a", "topic": "k", "expect": [{"tool": "search_knowledge"}], "cite": ["ENG-001"]},
        {"id": "b", "topic": "k", "expect": [{"tool": "search_knowledge"}], "cite": ["CLU-001"]},
        {"id": "c", "topic": "k", "expect": [{"tool": "search_knowledge"}], "cite": ["BRK-001"]},
        {"id": "o", "topic": "oos", "expect": [{"tool": None}], "cite": []},
        {"id": "u", "topic": "other", "expect": [{"tool": None}]},
    ]
    path = _write(tmp_path, items, {i["id"]: f"question {i['id']}" for i in items})
    qset = spec.load_external("en", path, tmp_path / "locales")
    by_id = {i.id: i for i in qset.items}
    scores = [
        _score(by_id["a"], ["ENG-001"]),
        _score(by_id["b"], ["ENG-001", "CLU-001"]),
        _score(by_id["c"], [], tool="check_symptom"),
        _score(by_id["o"], ["ENG-001"]),
        _score(by_id["u"], []),
    ]
    assert scores[-1].cite_ok is None and scores[-1].cited is None
    summary = scoring.citation_summary(
        scores, {i.id: i.cite for i in qset.items if i.cite is not None}
    )
    assert summary is not None
    assert summary["answerable"] == 3
    assert summary["recall_at_1"] == pytest.approx(1 / 3)
    assert summary["recall_at_3"] == pytest.approx(2 / 3)
    assert summary["mrr"] == pytest.approx((1 + 0.5) / 3)
    assert summary["routed_to_knowledge"] == 2
    assert summary["no_source"] == 1
    assert summary["misses"] == ["c"]
    assert (summary["false_citations"], summary["out_of_library"]) == (1, 1)
    assert scoring.citation_summary(scores, {}) is None
    run = {
        "meta": {"suite": "citation", "locale": "en", "models_seen": []},
        "items": [s.__dict__ for s in scores],
    }
    run["scores"] = {**scoring.aggregate(scores), "citation": summary}
    text = report.markdown(run, "t")
    assert "citation recall@1 / @3 (n = 3) | 33% / 67%" in text
    assert "Expected source not cited: c." in text


@pytest.mark.parametrize("locale", spec.LOCALES)
def test_shipped_citation_suite_loads(locale: str) -> None:
    qset = spec.load_external(locale, SUITE / "spec.json", SUITE / "locales", suite="citation")
    cites = [i.cite for i in qset.items]
    assert all(c is not None for c in cites)
    assert sum(1 for c in cites if c) >= 20 and sum(1 for c in cites if c == ()) >= 5
    dev = {i.question.lower() for i in spec.load(locale).items}
    assert not dev & {i.question.lower() for i in qset.items}


def test_runner_adds_citation_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    qset = spec.load_external("en", SUITE / "spec.json", SUITE / "locales", suite="citation")
    first = qset.items[0]

    def fake_single(*_args: Any, **_kwargs: Any) -> scoring.ItemScore:
        return _score(first, list(first.cite or ()))

    monkeypatch.setattr(runner, "_run_single", fake_single)
    monkeypatch.setattr(runner, "ride_order", lambda *_a, **_k: [])
    one = spec.QuestionSet(qset.locale, (first,), suite="citation")
    payload = runner.run(None, one, "token", sleep=lambda _s: None)  # type: ignore[arg-type]
    assert payload["scores"]["citation"]["recall_at_1"] == 1.0
