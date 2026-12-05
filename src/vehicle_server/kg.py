"""Knowledge graph over vehicle-defs data (T61, D-132 stage 3): read-only, deterministic.

Nodes: ``signal``, ``category`` (signal category), ``subsystem`` (fault subsystem),
``fault``, ``complaint``, ``check`` (a fault's inspection step) and ``alert_rule``.
Edges exist only where defs states the relation, and each carries the defs file it comes
from. Nothing is inferred and no domain fact is added here.

Unconfirmed faults (no high or medium source, D-084 item 5) keep their ``status`` in the
graph, but the query layer never shows their id, complaint phrases or check text: they
collapse into one ``data_only`` item (D-127 addendum).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from vehicle_server import defs as _defs  # noqa: F401  (puts gen/python on sys.path)
from vehicle_server import faults as _faults  # noqa: F401  (imports `vehicle_defs.faults`)
from vehicle_server.defs import alert_rules as _alert_rules
from vehicle_server.defs import vehicle_catalog as _catalog
from vehicle_server.defs import vehicle_defs as _vd
from vehicle_server.defs import vehicle_derived as _derived

KINDS = ("signal", "category", "subsystem", "fault", "complaint", "check", "alert_rule")
MAX_DEPTH = 2
DEFAULT_LIMIT = 40
MAX_LIMIT = 100

SRC_FAULTS = "faults/catalog.yaml"
SRC_RULES = "faults/alert_rules.yaml"
SRC_DID = "uds/obd_catalog.yaml"
SRC_DERIVED = "derived/cl250_derived.yaml"
SRC_CATEGORIES = "derived/signal_categories.yaml"


@dataclass(frozen=True)
class Edge:
    src: tuple[str, str]
    dst: tuple[str, str]
    type: str
    source: str  # defs file (and entry) the relation is stated in
    status: str | None = None  # fault edges: confirmed | unconfirmed; rule edges: rule status
    attrs: tuple[tuple[str, str], ...] = ()


@dataclass
class Graph:
    nodes: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    _adj: dict[tuple[str, str], list[tuple[Edge, tuple[str, str], str]]] = field(
        default_factory=dict
    )

    def add_node(self, kind: str, node_id: str, **attrs: Any) -> None:
        self.nodes.setdefault((kind, node_id), {}).update(attrs)

    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)
        self._adj.setdefault(edge.src, []).append((edge, edge.dst, "out"))
        self._adj.setdefault(edge.dst, []).append((edge, edge.src, "in"))

    def neighbours(self, key: tuple[str, str]) -> list[tuple[Edge, tuple[str, str], str]]:
        return self._adj.get(key, [])


def _signal_sources(
    dids: dict[str, Any], sensors: dict[str, Any], derived: dict[str, Any]
) -> dict[str, tuple[str, str, str]]:
    """Signal name -> (group, defs file, entry) for every signal defs puts in a category."""
    out: dict[str, tuple[str, str, str]] = {}
    for name, s in dids.items():
        if s.get("group"):
            out[f"did.{name}"] = (s["group"], SRC_DID, name)
    for name, s in sensors.items():
        if s.get("group"):
            out[f"sensor.{name}"] = (s["group"], SRC_DERIVED, name)
    for name, s in derived.items():
        if s.get("group"):
            out[f"derived.{name}"] = (s["group"], SRC_DERIVED, name)
    return out


def build(
    *,
    fault_entries: dict[str, dict[str, Any]],
    applied: tuple[str, ...] | list[str],
    categories: list[dict[str, Any]],
    dids: dict[str, Any],
    sensors: dict[str, Any],
    derived: dict[str, Any],
    rules: tuple[Any, ...] | list[Any] = (),
) -> Graph:
    """Build the graph from defs-shaped data. Raises ValueError on an edge to a node that
    defs does not define (cannot happen with codegen-checked data; guards the fixtures)."""
    g = Graph()
    for c in categories:
        g.add_node("category", c["id"], label=c.get("label"))
    signals = _signal_sources(dids, sensors, derived)
    for name, (group, file, entry) in sorted(signals.items()):
        g.add_node("signal", name)
        if ("category", group) not in g.nodes:
            raise ValueError(f"{name}: unknown category {group!r}")
        g.add_edge(Edge(("signal", name), ("category", group), "in_category", f"{file}#{entry}"))

    def need_signal(sig: str, where: str) -> None:
        if ("signal", sig) not in g.nodes:
            raise ValueError(f"{where}: unknown signal {sig!r}")

    for fid in sorted(applied):
        e = fault_entries[fid]
        status = "confirmed" if e.get("displayable") else "unconfirmed"
        src = f"{SRC_FAULTS}#{fid}"
        g.add_node("fault", fid, status=status)
        sub = e["subsystem"]
        g.add_node("subsystem", sub)
        g.add_edge(Edge(("fault", fid), ("subsystem", sub), "in_subsystem", src, status))
        for sym in e.get("symptoms", ()):
            need_signal(sym["signal"], fid)
            g.add_edge(
                Edge(
                    ("fault", fid),
                    ("signal", sym["signal"]),
                    "symptom_signal",
                    src,
                    status,
                    (("symptom_direction", sym["direction"]),),
                )
            )
        for sig in e.get("needs", ()):
            need_signal(sig, fid)
            g.add_edge(Edge(("fault", fid), ("signal", sig), "needs_signal", src, status))
        for phrase in e.get("complaints", ()):
            key = phrase.strip().lower()
            g.add_node("complaint", key)
            g.add_edge(Edge(("fault", fid), ("complaint", key), "has_complaint", src, status))
        if e.get("action"):
            cid = f"{fid}:action"
            g.add_node("check", cid, text=e["action"])
            g.add_edge(Edge(("fault", fid), ("check", cid), "has_check", src, status))
    for r in rules:
        rsrc = f"{SRC_RULES}#{r.id}"
        g.add_node("alert_rule", r.id, status=r.status, alert_class=r.alert_class)
        need_signal(r.signal, r.id)
        g.add_edge(Edge(("alert_rule", r.id), ("signal", r.signal), "watches", rsrc, r.status))
        if r.fault_id:
            if ("fault", r.fault_id) not in g.nodes:
                raise ValueError(f"{r.id}: unknown fault {r.fault_id!r}")
            g.add_edge(
                Edge(("alert_rule", r.id), ("fault", r.fault_id), "for_fault", rsrc, r.status)
            )
    return g


def build_from_defs() -> Graph:
    return build(
        fault_entries=_vd.faults.FAULTS,
        applied=_vd.faults.APPLIES_CL250,
        categories=list(_catalog.CATEGORIES),
        dids=_catalog.SIGNALS,
        sensors=_derived.SENSORS,
        derived=_derived.SIGNALS,
        rules=_alert_rules.ALERT_RULES,
    )


_GRAPH: Graph | None = None


def graph() -> Graph:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_from_defs()
    return _GRAPH


def counts(g: Graph) -> dict[str, Any]:
    by_kind: dict[str, int] = {}
    for kind, _ in g.nodes:
        by_kind[kind] = by_kind.get(kind, 0) + 1
    return {"nodes": len(g.nodes), "edges": len(g.edges), "by_kind": by_kind}


class UnknownNode(Exception):
    """No such node, or an unconfirmed fault (never revealed)."""


def _hidden(g: Graph, key: tuple[str, str]) -> bool:
    if key[0] == "fault":
        return g.nodes[key].get("status") != "confirmed"
    if key[0] in ("complaint", "check"):
        # Text of an unconfirmed fault: hidden unless a confirmed fault also states it.
        owners = [n for _, n, _ in g.neighbours(key) if n[0] == "fault"]
        return all(g.nodes[f].get("status") != "confirmed" for f in owners)
    return False


def related(
    g: Graph, kind: str, node_id: str, depth: int = 1, limit: int = DEFAULT_LIMIT
) -> dict[str, Any]:
    """Neighbours up to ``depth`` (1..2), nearest first, at most ``limit`` items.

    Each item: kind, id, edge, direction, depth, source (defs file#entry), and ``via`` for
    depth 2. Unconfirmed faults are never listed; their number is ``data_only``. Raises
    UnknownNode for an unknown start node or an unconfirmed fault."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}")
    depth = max(1, min(int(depth), MAX_DEPTH))
    limit = max(1, min(int(limit), MAX_LIMIT))
    key = (kind, node_id.strip().lower() if kind == "complaint" else node_id)
    if key not in g.nodes or _hidden(g, key):
        raise UnknownNode(f"{kind} {node_id!r}")
    seen = {key}
    items: list[dict[str, Any]] = []
    hidden: set[tuple[str, str]] = set()
    queue: deque[tuple[tuple[str, str], int, str | None]] = deque([(key, 0, None)])
    while queue:
        cur, d, via = queue.popleft()
        if d == depth:
            continue
        for edge, nxt, direction in g.neighbours(cur):
            if nxt in seen:
                continue
            if _hidden(g, nxt):
                hidden.add(nxt)
                continue
            seen.add(nxt)
            item: dict[str, Any] = {
                "kind": nxt[0],
                "id": nxt[1],
                "edge": edge.type,
                "direction": direction,
                "depth": d + 1,
                "source": edge.source,
            }
            if edge.status:
                item["status"] = edge.status
            item.update(dict(edge.attrs))
            if nxt[0] == "check":
                item["text"] = g.nodes[nxt]["text"]
            if via:
                item["via"] = via
            items.append(item)
            queue.append((nxt, d + 1, cur[1]))
    total = len(items)
    out: dict[str, Any] = {
        "node": {"kind": key[0], "id": key[1]},
        "depth": depth,
        "total": total,
        "truncated": total > limit,
        "neighbours": items[:limit],
        "data_only": len(hidden),
    }
    return out
