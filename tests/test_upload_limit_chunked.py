"""An upload without a Content-Length header stops at the size limit, before it fills the disk."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from vehicle_server.api import create_app
from vehicle_server.config import Settings

CHUNK = 64 * 1024
OFFERED = 20 * 1024 * 1024


def test_chunked_upload_is_cut_at_the_limit(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "data", api_token="t", max_upload_mb=1))
    head = (
        b'--b\r\nContent-Disposition: form-data; name="archive"; filename="a.zip"\r\n'
        b"Content-Type: application/zip\r\n\r\n"
    )
    read = 0
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal read
        if read == 0:
            read = len(head)
            return {"type": "http.request", "body": head, "more_body": True}
        read += CHUNK
        done = read >= OFFERED
        body = b"x" * CHUNK + (b"\r\n--b--\r\n" if done else b"")
        return {"type": "http.request", "body": body, "more_body": not done}

    async def send(message: Any) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/sessions",
        "raw_path": b"/sessions",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"authorization", b"Bearer t"),
            (b"content-type", b"multipart/form-data; boundary=b"),
        ],
        "client": ("test", 1),
        "server": ("test", 80),
    }
    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 413
    assert read < 2 * 1024 * 1024
