"""T61 follow-up: the rider assistant uses the knowledge-graph tool `get_related`.

Router rules (en + tr), argument validation (T79), the template answer and the citations, and
the guarantee that an entry of an unconfirmed fault never reaches the rider (D-127 addendum).
"""

from __future__ import annotations

from typing import Any

import pytest

from vehicle_server.chat import answers, planner, related, router, templates
from vehicle_server.chat.planner import InvalidChoice, Plan
from vehicle_server.chat.runner import ToolSpec

from .chat_eval_offline import EXTRA_TOOLS, TOKEN, make_client, related_result

OFFERED = {"get_related", "get_fault", "compute_signal_stats", "check_symptom", "search_knowledge"}
SPEC = next(t for t in EXTRA_TOOLS if t.name == "get_related")


def _route(message: str, locale: str = "en", offered: set[str] = OFFERED) -> Plan | None:
    return router.route(message, offered, None, locale)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("message", "locale", "kind", "node"),
    [
        ("Which signals does fault IGN-001 use?", "en", "fault", "IGN-001"),
        ("What checks are there for fault IGN-001?", "en", "fault", "IGN-001"),
        ("What is fault ign-001 related to?", "en", "fault", "IGN-001"),
        ("What does the coolant temperature relate to?", "en", "signal", "did.COOLANT_TEMP"),
        (
            "Which signals is the battery voltage connected to?",
            "en",
            "signal",
            "did.BATTERY_VOLTAGE",
        ),
        ("IGN-001 arızası hangi sinyalleri kullanıyor?", "tr", "fault", "IGN-001"),
        ("IGN-001 arızası için hangi kontroller var?", "tr", "fault", "IGN-001"),
        ("Soğutma suyu sıcaklığı neyle ilgili?", "tr", "signal", "did.COOLANT_TEMP"),
        ("Akü voltajı hangi sinyallerle bağlantılı?", "tr", "signal", "did.BATTERY_VOLTAGE"),
    ],
)
def test_clear_relation_questions_route_to_get_related(
    message: str, locale: str, kind: str, node: str
) -> None:
    plan = _route(message, locale)
    assert plan == Plan("get_related", {"kind": kind, "node_id": node, "depth": 1}, "related")


@pytest.mark.parametrize(
    ("message", "locale", "tool"),
    [
        ("Tell me about fault IGN-001.", "en", "get_fault"),  # no relation words
        ("IGN-001 arızasını anlat.", "tr", "get_fault"),
        ("Did the engine overheat?", "en", "compute_signal_stats"),
        ("My valves are making a noise", "en", "check_symptom"),
    ],
)
def test_other_questions_keep_their_routes(message: str, locale: str, tool: str) -> None:
    plan = _route(message, locale)
    assert plan is not None and plan.tool == tool


@pytest.mark.parametrize(
    ("message", "locale"),
    [
        ("What is related to what?", "en"),  # no entry or signal named: left to the LLM
        ("Which signals does the bike have?", "en"),
        ("Hangi sinyaller var?", "tr"),
        ("Neyle ilgili?", "tr"),
    ],
)
def test_vague_relation_question_is_not_routed_to_get_related(message: str, locale: str) -> None:
    plan = _route(message, locale)
    assert plan is None or plan.tool != "get_related"


def test_rule_is_skipped_when_the_tool_is_not_offered() -> None:
    plan = _route("Which signals does fault IGN-001 use?", offered=OFFERED - {"get_related"})
    assert plan is not None and plan.tool == "get_fault"
    assert _route("What does the coolant temperature relate to?", offered={"get_fault"}) is None


# --- argument validation (T79) ---------------------------------------------------------------


def test_arguments_are_validated_like_the_other_tools() -> None:
    ok = planner.sanitize_arguments(
        SPEC, {"kind": "fault", "node_id": "IGN-001", "depth": 2, "junk": 1}, None
    )
    assert ok == {"kind": "fault", "node_id": "IGN-001", "depth": 2}
    for bad in (
        {"kind": "everything", "node_id": "x"},  # not in the enum
        {"kind": "fault", "node_id": "x", "depth": 3},  # above the cap
        {"kind": "fault", "node_id": "x", "depth": 0},
        {"kind": "fault", "node_id": "x" * 121},  # over maxLength
    ):
        with pytest.raises(InvalidChoice):
            planner.sanitize_arguments(SPEC, bad, None)


def test_llm_choice_without_a_node_is_rejected() -> None:
    tools = {SPEC.name: SPEC}
    with pytest.raises(InvalidChoice):
        planner.parse_choice('{"tool": "get_related", "arguments": {"kind": "fault"}}', tools, None)
    plan = planner.parse_choice(
        '{"tool": "get_related", "arguments": {"kind": "signal", "node_id": "did.COOLANT_TEMP"}}',
        tools,
        None,
    )
    assert plan == Plan("get_related", {"kind": "signal", "node_id": "did.COOLANT_TEMP"})


def test_menu_line_is_small_and_the_grammar_is_closed() -> None:
    line = planner._describe(SPEC)  # the menu line the planner prompt carries
    assert len(line) <= 220
    assert "kind*=signal|category|subsystem|fault|complaint|check|alert_rule" in line
    grammar = planner._grammar_arguments(SPEC)
    assert grammar["additionalProperties"] is False
    assert grammar["properties"]["depth"] == {"type": "integer", "minimum": 1, "maximum": 2}
    assert set(grammar["properties"]["kind"]["enum"]) == set(related_kinds())


def related_kinds() -> tuple[str, ...]:
    from vehicle_server import kg

    return kg.KINDS


# --- template answer, citations, hidden entries ---------------------------------------------

FAULT_RESULT: dict[str, Any] = related_result("signal", "did.COOLANT_TEMP")
UNCONFIRMED: dict[str, Any] = {
    "kind": "fault",
    "id": "ZZZ-999",
    "edge": "symptom_signal",
    "direction": "in",
    "depth": 1,
    "source": "faults/catalog.yaml#ZZZ-999",
    "status": "unconfirmed",
}
HIDDEN_TEXT = ("ZZZ-999", "faults/catalog.yaml#ZZZ-999", "secret complaint")

EN_EXPECTED = (
    "In the vehicle catalog, Coolant temperature is linked to:\n"
    "category: temperature\n"
    "catalog entries that show up in it: LUB-002\n"
    "alert rules watching it: 1 alert rule\n"
    "Catalog entries without a confirmed description are not listed: 1. "
    "This is data, not a diagnosis."
)
TR_EXPECTED = (
    "Araç kataloğunda Soğutma suyu sıcaklığı şunlarla ilişkili:\n"
    "kategori: temperature\n"
    "bu sinyalde belirti gösteren katalog kayıtları: LUB-002\n"
    "bunu izleyen uyarı kuralları: 1 uyarı kuralı\n"
    "Onaylı açıklaması olmayan katalog kayıtları listelenmedi: 1. Bu veridir, teşhis değildir."
)


@pytest.mark.parametrize(("locale", "expected"), [("en", EN_EXPECTED), ("tr", TR_EXPECTED)])
def test_template_exact(locale: str, expected: str) -> None:
    plan = Plan("get_related", {}, "related")
    text = answers.render(plan, FAULT_RESULT, locale)  # type: ignore[arg-type]
    assert text == expected
    assert not answers.uses_llm(plan, FAULT_RESULT)
    assert templates.render("get_related", FAULT_RESULT, locale) == expected  # type: ignore[arg-type]
    assert not answers._INTERNAL.search(text)  # no snake_case, did.* or source reference
    assert "uds/obd_catalog.yaml" not in text and "faults/" not in text


def test_llm_chosen_plan_is_template_first() -> None:
    plan = Plan("get_related", {"kind": "fault", "node_id": "IGN-001"})  # focus None
    assert answers.uses_llm(plan, FAULT_RESULT) is False


def test_no_data_only_phrase_when_nothing_is_hidden() -> None:
    result = {**FAULT_RESULT, "data_only": 0}
    for locale in ("en", "tr"):
        text = answers.render(Plan("get_related", {}), result, locale)  # type: ignore[arg-type]
        assert text is not None and "not listed" not in text and "listelenmedi" not in text


@pytest.mark.parametrize("locale", ["en", "tr"])
def test_hidden_entries_never_appear(locale: str) -> None:
    leaky = {
        **FAULT_RESULT,
        "neighbours": [*FAULT_RESULT["neighbours"], UNCONFIRMED],
        "data_only": 0,
    }
    # the renderer alone already drops an unconfirmed item ...
    text = answers.render(Plan("get_related", {}), leaky, locale)  # type: ignore[arg-type]
    assert text is not None and not any(h in text for h in HIDDEN_TEXT)
    # ... and `select` removes it from the result and counts it instead
    trimmed, sources = related.select(leaky)
    assert all(n.get("status") != "unconfirmed" for n in trimmed["neighbours"])
    assert trimmed["data_only"] == 1 and trimmed["count"] == 3
    assert not any("ZZZ-999" in s.id or "ZZZ-999" in s.snippet for s in sources)
    counted = answers.render(Plan("get_related", {}), trimmed, locale)  # type: ignore[arg-type]
    assert counted is not None and counted.endswith(
        ": 1. "
        + ("This is data, not a diagnosis." if locale == "en" else "Bu veridir, teşhis değildir.")
    )
    assert not any(h in counted for h in HIDDEN_TEXT)


def test_select_cites_defs_sources_once_and_at_most_three() -> None:
    many = {
        **FAULT_RESULT,
        "neighbours": [
            {
                **FAULT_RESULT["neighbours"][1],
                "id": f"F-{n:03d}",
                "source": f"faults/catalog.yaml#F-{n:03d}",
            }
            for n in range(6)
        ]
        + [FAULT_RESULT["neighbours"][1]],
    }
    _, sources = related.select(many)
    assert [s.id for s in sources] == [f"faults/catalog.yaml#F-{n:03d}" for n in range(3)]
    assert all(s.score == 1.0 and s.title.startswith("F-") for s in sources)
    unavailable = {"available": False, "reason": "no graph"}
    assert related.select(unavailable) == (unavailable, [])


@pytest.mark.parametrize(
    ("locale", "text"),
    [
        ("en", "The relation catalog is not available right now."),
        ("tr", "İlişki kataloğu şu anda kullanılamıyor."),
    ],
)
def test_unavailable_and_empty(locale: str, text: str) -> None:
    plan = Plan("get_related", {}, "related")
    assert answers.render(plan, {"available": False}, locale) == text  # type: ignore[arg-type]
    empty = {
        "available": True,
        "node": {"kind": "signal", "id": "did.COOLANT_TEMP"},
        "neighbours": [],
    }
    out = answers.render(plan, empty, locale)  # type: ignore[arg-type]
    assert out is not None and "\n" not in out and ("Coolant" in out or "Soğutma" in out)


# --- end to end over /chat (offline app: router + fake runner + template) --------------------


@pytest.mark.parametrize(
    ("message", "locale"),
    [
        ("Which signals does fault IGN-001 use?", "en"),
        ("IGN-001 arızası hangi sinyalleri kullanıyor?", "tr"),
    ],
)
def test_chat_answers_from_the_template_with_citations(
    tmp_path: Any, message: str, locale: str
) -> None:
    with make_client(tmp_path, "an LLM draft that must not be used") as client:
        resp = client.post(
            "/chat",
            json={"message": message, "locale": locale},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source"] == "template" and body["tool"]["name"] == "get_related"
    assert body["tool"]["arguments"] == {"kind": "fault", "node_id": "IGN-001", "depth": 1}
    assert "draft" not in body["answer"]
    assert [s["id"] for s in body["sources"]] == [
        "uds/obd_catalog.yaml#COOLANT_TEMP",
        "faults/catalog.yaml#LUB-002",
        "faults/alert_rules.yaml#ALR-001",
    ]
    assert not any(s["id"] in body["answer"] for s in body["sources"])


def test_spec_object_is_a_tool_spec() -> None:
    assert isinstance(SPEC, ToolSpec) and SPEC.input_schema["required"] == ["kind", "node_id"]
