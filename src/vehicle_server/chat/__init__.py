"""Rider assistant behind POST /chat (D-121): the local LLM only phrases vehicle-mcp results.

Pipeline (`service.ChatService`): choose one read-only vehicle-mcp tool (LLM with
JSON-schema output, keyword matcher as fallback) -> call it over stdio -> phrase the result
in short Turkish -> number guard (every number in the answer must occur in the tool result,
else a deterministic template). The LLM never computes (platform invariant 7).

The `chat` extra (`mcp`, `httpx`) is optional. This package's `__init__` and `models` import
neither; every other module imports them and is loaded only when chat is enabled.
"""

from __future__ import annotations

import importlib.util

REQUIRED_MODULES = ("mcp", "httpx")


def chat_available() -> bool:
    """Whether the optional `chat` extra is installed."""
    return all(importlib.util.find_spec(name) is not None for name in REQUIRED_MODULES)
