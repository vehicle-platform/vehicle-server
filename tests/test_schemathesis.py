"""PY-3 / T31: Schemathesis against the app's own OpenAPI schema, in-process (ASGI, no network).

Checks: no 5xx, every response body conforms to the schema documented for its status (2xx and
the shared `ErrorDetail` / validation error bodies, vehicle_server.errors), the status is one the
operation documents (tests/test_openapi_errors.py keeps that list true), and an anonymous
request is never accepted. Authenticated with the operator token; the run is bounded for PR CI
(`max_examples=25`) and `HYPOTHESIS_PROFILE=deep` raises it for the nightly-size run.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import schemathesis
from hypothesis import HealthCheck, settings
from schemathesis.checks import not_a_server_error
from schemathesis.specs.openapi.checks import (
    response_schema_conformance,
    status_code_conformance,
)

from vehicle_server.api import create_app
from vehicle_server.chat.llm import LlmError
from vehicle_server.config import Settings

from .conftest import zip_fixture

pytestmark = pytest.mark.fuzz

TOKEN = "schemathesis-operator-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
EXAMPLES = 250 if os.environ.get("HYPOTHESIS_PROFILE") == "deep" else 25


def _build_app():
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="vehicle-server-st-"))
    # Chat is on with scripted fakes so /chat is fuzzed through its real pipeline (D-121).
    from vehicle_server.chat.service import ChatService

    from .test_chat import FakeLlm, FakeRunner

    service = ChatService(FakeLlm(LlmError("down"), LlmError("down")), lambda _t: FakeRunner())
    app = create_app(
        Settings(
            data_dir=root / "data",
            api_token=TOKEN,
            max_upload_mb=2,
            chat_enabled=True,
            chat_rate_per_min=100000,
        ),
        chat_service=service,
    )
    # one real session so the per-session routes are reachable, not only their 404 branch
    from fastapi.testclient import TestClient

    fixtures = Path(__file__).parent / "fixtures"
    blob = zip_fixture(fixtures / "v4_gps_session", root / "s.zip").read_bytes()
    resp = TestClient(app).post("/sessions", headers=AUTH, files={"archive": ("s.zip", blob)})
    assert resp.status_code == 201
    return app, resp.json()["session_id"]


APP, SESSION_ID = _build_app()
schema = schemathesis.openapi.from_asgi("/openapi.json", APP)
# GET /alerts/stream (SSE) never ends by design; its contract is tested in test_alert_service.py
# and its anonymous refusal is covered below and in the auth matrix.
# POST /chat/stream (SSE, T80) carries typed events a plain `string` schema cannot describe; its
# contract is tested in test_chat_stream.py and its auth/error table in the two suites above.
schema_finite = schema.exclude(path="/alerts/stream").exclude(path="/chat/stream")


@schema_finite.parametrize()
@settings(
    max_examples=EXAMPLES,
    deadline=None,
    suppress_health_check=list(HealthCheck),
)
def test_openapi_conformance(case):
    """Bounded fuzz of every operation: never 5xx, responses match the declared schema."""
    case.call_and_validate(
        headers=AUTH,
        checks=[not_a_server_error, response_schema_conformance, status_code_conformance],
    )


@schema.parametrize()
@settings(
    max_examples=max(5, EXAMPLES // 5), deadline=None, suppress_health_check=list(HealthCheck)
)
def test_anonymous_requests_are_never_accepted(case):
    """No Authorization header: every operation but /health must refuse."""
    if case.path in ("/health", "/auth/register", "/auth/login"):
        return
    response = case.call()
    # 400 = a malformed JSON body, which FastAPI rejects before it runs the auth dependency
    assert response.status_code in (400, 401, 404, 405, 422), (case.method, case.path)
