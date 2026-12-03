"""Offline `/chat` eval client (T78): the real app, router and templates, no live LLM.

The fake LLM declines every tool choice and phrases nothing, so the deterministic router picks
the tool and the template phrases the answer: the same path CI exercises. The fake tool runner
answers with fixed values; only the shape matters for tool, forbidden and guard scoring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from vehicle_server.api import create_app
from vehicle_server.chat.eval import runner
from vehicle_server.chat.eval.spec import QuestionSet
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.chat.service import ChatService
from vehicle_server.config import Settings

from .chat_fakes import CountingLlm, FakeToolRunner
from .test_chat_guard_gate import TOOLS as GATE_TOOLS

TOKEN = "offline-eval-token"
# the two rides the dev spec names in its argument patterns and compare questions
SESSIONS = [
    {"session_id": "20261122-090000-5fa8", "created_utc": "2026-11-22T09:00:00+00:00"},
    {"session_id": "20261118-090000-8394", "created_utc": "2026-11-18T09:00:00+00:00"},
]
EXTRA_TOOLS = [
    ToolSpec(
        "get_ride_marks",
        "Marks of a ride.",
        {"properties": {"session_id": {"type": "string"}}, "required": []},
    ),
    ToolSpec(
        "explain_context",
        "Explain a signal or topic.",
        {"properties": {"topic_or_signal": {"type": "string"}}, "required": ["topic_or_signal"]},
    ),
]
TOOLS = [*GATE_TOOLS, *EXTRA_TOOLS]


_SCALARS = {
    "ride_distance": ("km", 15.0),
    "ride_time": ("s", 900.0),
    "ride_stop_count": ("", 4),
    "ride_idle_time": ("s", 120.0),
    "ride_warmup_time": ("s", 240.0),
}
_UNITS = {
    "COOLANT_TEMP": "degC",
    "BATTERY_VOLTAGE": "V",
    "VEHICLE_SPEED": "km/h",
    "ENGINE_SPEED": "rpm",
    "THROTTLE_POS": "%",
}


def call_tool(name: str, arguments: dict[str, Any]) -> Any:
    """Result shapes the templates read; values are fixed and carry no session ids."""
    if name == "list_sessions":
        return {"sessions": SESSIONS, "total": len(SESSIONS)}
    if name == "get_ride_summary":
        return {
            "signals": [
                {"kind": "scalar", "name": n, "unit": u, "value": v}
                for n, (u, v) in _SCALARS.items()
            ]
        }
    if name == "compute_signal_stats":
        did = str(arguments.get("signal", "")).removeprefix("did.")
        return {"unit": _UNITS.get(did, ""), "min": 40.0, "mean": 82.0, "max": 91.0, "count": 300}
    if name == "get_data_card":
        return {"topic": str(arguments.get("topic", "")), "mean": 82.0, "max": 91.0}
    if name == "compare_sessions":
        return {"mean_a": 82.0, "mean_b": 85.0}
    if name == "query_ride_history":
        return {"count": 2}
    if name == "list_fault_catalog":
        return {"available": True, "count": 5, "entries": []}
    if name == "get_fault":
        return {"id": "IGN-001", "root_cause": "Ignition coil.", "advise_stop": False}
    if name == "check_symptom":
        return {"matched": [], "count": 0}
    if name == "get_ride_marks":
        return {"count": 0}
    if name == "explain_context":
        return {"topic": str(arguments.get("topic_or_signal", "")), "note": "Background."}
    return {}


def make_client(tmp_path: Path, phrase: str = "") -> httpx.Client:
    """An httpx client for the app; `phrase` is the free-text draft the fake LLM returns."""
    settings = Settings(
        data_dir=tmp_path / "data",
        api_token=TOKEN,
        max_upload_mb=1,
        chat_enabled=True,
        chat_rate_per_min=100000,
    )
    service = ChatService(CountingLlm(phrase), lambda _token: FakeToolRunner(TOOLS, call_tool))
    client = TestClient(create_app(settings, chat_service=service))

    def _dispatch(request: httpx.Request) -> httpx.Response:
        resp = client.request(
            request.method,
            str(request.url.raw_path.decode("ascii")),
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(resp.status_code, headers=dict(resp.headers), content=resp.content)

    return httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(_dispatch))


def run_offline(tmp_path: Path, qset: QuestionSet, phrase: str = "") -> dict[str, Any]:
    with make_client(tmp_path, phrase) as client:
        return runner.run(client, qset, TOKEN)
