"""Knowledge graph (T61): built from defs-shaped data only, every edge sourced."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vehicle_server import kg

CATS = [{"id": "temperature", "label": "T"}, {"id": "electrical", "label": "E"}]
DIDS = {"COOLANT_TEMP": {"group": "temperature"}, "BATTERY_VOLTAGE": {"group": "electrical"}}
DERIVED = {"coolant_rate": {"group": "temperature"}}


def _fault(sub, displayable, signals, complaints, action):
    return {
        "subsystem": sub,
        "displayable": displayable,
        "symptoms": [{"signal": s, "direction": "up"} for s in signals],
        "needs": list(signals),
        "complaints": complaints,
        "action": action,
    }


FAULTS = {
    "COL-001": _fault("cooling", True, ["did.COOLANT_TEMP"], ["Engine runs hot"], "Check coolant"),
    "COL-002": _fault(
        "cooling", False, ["did.COOLANT_TEMP"], ["secret phrase"], "Secret check text"
    ),
    "CHG-001": _fault(
        "charging", True, ["did.BATTERY_VOLTAGE"], ["engine runs hot"], "Check stator"
    ),
}
RULES = [
    SimpleNamespace(
        id="ALR-001",
        signal="did.COOLANT_TEMP",
        fault_id="COL-001",
        status="PROVISIONAL",
        alert_class="P1",
    ),
]


def small() -> kg.Graph:
    return kg.build(
        fault_entries=FAULTS,
        applied=list(FAULTS),
        categories=CATS,
        dids=DIDS,
        sensors={},
        derived=DERIVED,
        rules=RULES,
    )


def test_build_counts_and_kinds():
    g = small()
    assert {k for k, _ in g.nodes} <= set(kg.KINDS)
    assert ("signal", "derived.coolant_rate") in g.nodes
    assert ("complaint", "engine runs hot") in g.nodes  # shared, lower-cased


def test_no_orphan_edges_and_every_edge_has_source():
    for g in (small(), kg.graph()):
        for e in g.edges:
            assert e.src in g.nodes and e.dst in g.nodes
            assert e.source and ".yaml" in e.source


def test_unknown_signal_or_category_refused():
    bad = dict(FAULTS, X=_fault("s", True, ["did.NOPE"], [], ""))
    with pytest.raises(ValueError):
        kg.build(
            fault_entries=bad, applied=["X"], categories=CATS, dids=DIDS, sensors={}, derived={}
        )
    with pytest.raises(ValueError):
        kg.build(
            fault_entries={},
            applied=[],
            categories=[],
            dids=DIDS,
            sensors={},
            derived={},
        )


def test_status_propagates_to_edges_and_nodes():
    g = small()
    assert g.nodes[("fault", "COL-002")]["status"] == "unconfirmed"
    assert {e.status for e in g.edges if e.src == ("fault", "COL-002")} == {"unconfirmed"}
    assert {e.status for e in g.edges if e.src == ("fault", "COL-001")} == {"confirmed"}


def test_unconfirmed_never_revealed():
    g = small()
    out = kg.related(g, "signal", "did.COOLANT_TEMP", 2)
    text = str(out)
    assert "COL-002" not in text and "secret" not in text.lower()
    assert out["data_only"] == 1
    for kind, node in (
        ("fault", "COL-002"),
        ("complaint", "secret phrase"),
        ("check", "COL-002:action"),
    ):
        with pytest.raises(kg.UnknownNode):
            kg.related(g, kind, node)


def test_related_edges_and_depth():
    g = small()
    d1 = kg.related(g, "signal", "did.COOLANT_TEMP", 1)
    kinds = {(n["kind"], n["edge"]) for n in d1["neighbours"]}
    assert ("category", "in_category") in kinds
    assert ("fault", "symptom_signal") in kinds
    assert ("alert_rule", "watches") in kinds
    sym = next(n for n in d1["neighbours"] if n["edge"] == "symptom_signal")
    assert sym["symptom_direction"] == "up" and sym["direction"] == "in"
    d2 = kg.related(g, "signal", "did.COOLANT_TEMP", 5)  # clamped to 2
    assert d2["depth"] == 2
    assert any(n["depth"] == 2 and n.get("via") for n in d2["neighbours"])
    check = kg.related(g, "fault", "COL-001")
    assert any(n["kind"] == "check" and n["text"] == "Check coolant" for n in check["neighbours"])


def test_result_caps():
    g = kg.graph()
    out = kg.related(g, "category", "engine", 2, limit=7)
    assert len(out["neighbours"]) == 7 and out["truncated"] and out["total"] > 7
    assert len(kg.related(g, "category", "engine", 2, limit=10**6)["neighbours"]) <= kg.MAX_LIMIT


def test_real_defs_graph_is_consistent():
    g = kg.graph()
    c = kg.counts(g)
    assert c["by_kind"]["fault"] == 68 and c["by_kind"]["category"] == 14
    out = kg.related(g, "signal", "did.COOLANT_TEMP", 2)
    assert out["neighbours"]
    assert all(n["status"] == "confirmed" for n in out["neighbours"] if n["kind"] == "fault")


def test_endpoint(settings):
    from vehicle_server.api import create_app

    c = TestClient(create_app(settings))
    h = {"Authorization": "Bearer test-token"}
    ok = c.get("/kg/related", params={"kind": "signal", "id": "did.COOLANT_TEMP"}, headers=h)
    assert ok.status_code == 200 and ok.json()["neighbours"]
    assert c.get("/kg/related", params={"kind": "x", "id": "a"}, headers=h).status_code == 422
    assert (
        c.get("/kg/related", params={"kind": "fault", "id": "NOPE"}, headers=h).status_code == 404
    )
    assert c.get("/kg/related", params={"kind": "fault", "id": "NOPE"}).status_code == 401
