"""vehicle-mcp over stdio (D-114, D-121): list its tools and call one, read-only.

`ToolRunner` is the seam tests replace; `McpToolRunner` spawns `VEHICLE_MCP_COMMAND` with this
server's own URL and the caller's bearer token in its environment (never on a command line).
One runner (= one subprocess) serves one chat request.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shlex
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

log = logging.getLogger(__name__)

TOOL_TIMEOUT_S = 30.0

# The MCP SDK passes only HOME, PATH and a few more to the subprocess, so the knowledge-search
# settings must be forwarded by name. Everything else (tokens, provider keys, the insecure-HTTP
# switch) stays behind.
_FORWARDED_ENV = frozenset(
    {"VEHICLE_MCP_KNOWLEDGE_DB", "VEHICLE_MCP_MODEL_DIR", "XDG_CACHE_HOME", "XDG_DATA_HOME"}
)
_FORWARDED_ENV_PREFIX = "VEHICLE_MCP_RAG_"


def knowledge_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The vehicle-mcp knowledge-search settings found in `environ`."""
    return {
        key: value
        for key, value in environ.items()
        if key in _FORWARDED_ENV or key.startswith(_FORWARDED_ENV_PREFIX)
    }


class ToolError(RuntimeError):
    """A tool could not be listed or run. The message is safe to log, never to show verbatim."""


class TransportError(ToolError):
    """The vehicle-mcp process or its pipe failed: a pooled session must be dropped."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)


class ToolRunner(Protocol):
    async def list_tools(self) -> list[ToolSpec]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...

    async def aclose(self) -> None: ...


def parse_tool_result(structured: Any, texts: list[str]) -> Any:
    """structuredContent if present, else JSON text content, else the raw text."""
    if structured is not None:
        return structured
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except ValueError:
        return joined


class McpToolRunner:
    def __init__(self, command: str, server_url: str, token: str) -> None:
        parts = shlex.split(command)
        if not parts:
            raise ValueError("VEHICLE_MCP_COMMAND is empty")
        self._params = StdioServerParameters(
            command=parts[0],
            args=parts[1:],
            env={
                **knowledge_env(os.environ),
                "VEHICLE_SERVER_URL": server_url,
                "VEHICLE_API_TOKEN": token,
            },
        )
        self._stack = contextlib.AsyncExitStack()
        self._session: ClientSession | None = None

    async def _open(self) -> ClientSession:
        if self._session is None:
            read, write = await self._stack.enter_async_context(stdio_client(self._params))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._session = session
        return self._session

    @contextlib.asynccontextmanager
    async def _guarded(self) -> AsyncIterator[ClientSession]:
        try:
            async with asyncio.timeout(TOOL_TIMEOUT_S):
                yield await self._open()
        except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
            raise TransportError(f"vehicle-mcp unavailable: {type(exc).__name__}") from None

    async def list_tools(self) -> list[ToolSpec]:
        async with self._guarded() as session:
            listing = await session.list_tools()
        return [ToolSpec(t.name, t.description or "", dict(t.input_schema)) for t in listing.tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        async with self._guarded() as session:
            result = await session.call_tool(name, arguments)
        content = getattr(result, "content", None) or []
        if getattr(result, "is_error", False):
            log.warning("vehicle-mcp tool %s reported an error", name)
            raise ToolError(f"tool {name} failed")
        texts = [c.text for c in content if getattr(c, "type", None) == "text"]
        return parse_tool_result(getattr(result, "structured_content", None), texts)

    async def aclose(self) -> None:
        with contextlib.suppress(Exception):
            await self._stack.aclose()
        self._session = None
