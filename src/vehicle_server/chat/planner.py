"""Step 1 of the pipeline: pick one vehicle-mcp tool and its arguments."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from vehicle_server.chat.keywords import match_keywords
from vehicle_server.chat.llm import Llm, LlmError
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.ingest import SESSION_ID_RE

log = logging.getLogger(__name__)

SESSION_ARGS = ("session_id", "session_a", "session_b")
_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


@dataclass(frozen=True)
class Plan:
    tool: str
    arguments: dict[str, Any]


class InvalidChoice(ValueError):
    """The LLM's reply is not a usable tool choice."""


def _type_ok(schema: dict[str, Any], value: Any) -> bool:
    expected = schema.get("type")
    if not isinstance(expected, str) or expected not in _JSON_TYPES:
        return True  # anyOf / missing type: let the tool validate it
    if isinstance(value, bool) and expected != "boolean":
        return False
    return isinstance(value, _JSON_TYPES[expected])


def sanitize_arguments(spec: ToolSpec, raw: Any, session_id: str | None) -> dict[str, Any]:
    """Keep only keys of the tool's input schema with the right type; pin the request's session."""
    if not isinstance(raw, dict):
        raise InvalidChoice("arguments is not an object")
    properties = spec.input_schema.get("properties", {})
    arguments: dict[str, Any] = {}
    for key, value in raw.items():
        prop = properties.get(key)
        if not isinstance(prop, dict) or value is None or not _type_ok(prop, value):
            continue
        if key in SESSION_ARGS and not (isinstance(value, str) and SESSION_ID_RE.match(value)):
            continue
        arguments[key] = value
    if session_id is not None and "session_id" in properties:
        arguments["session_id"] = session_id
    return arguments


def missing_required(spec: ToolSpec, arguments: dict[str, Any]) -> list[str]:
    required = spec.input_schema.get("required", [])
    return [key for key in required if key not in arguments]


def build_schema(tool_names: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "tool": {"enum": [*tool_names, None]},
            "arguments": {"type": "object"},
        },
        "required": ["tool", "arguments"],
        "additionalProperties": False,
    }


def _describe(spec: ToolSpec) -> str:
    props = spec.input_schema.get("properties", {})
    required = set(spec.input_schema.get("required", []))
    fields = ", ".join(
        f"{name}{'*' if name in required else ''}:{p.get('type', 'any')}"
        for name, p in props.items()
        if isinstance(p, dict)
    )
    first_line = spec.description.strip().splitlines()[0] if spec.description.strip() else ""
    return f"- {spec.name}({fields}): {first_line[:140]}"


def build_messages(
    tools: list[ToolSpec], message: str, session_id: str | None
) -> list[dict[str, str]]:
    system = (
        "You route a motorcycle rider's question to exactly one read-only tool. Reply with JSON "
        '{"tool": <tool name or null>, "arguments": {...}} and nothing else. Use null when no '
        "tool can answer. Only use argument names listed for the tool (* = required). Never "
        "invent session ids or signal names.\nTools:\n" + "\n".join(_describe(t) for t in tools)
    )
    user = message if session_id is None else f"{message}\n(session_id: {session_id})"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_choice(raw: str, tools: dict[str, ToolSpec], session_id: str | None) -> Plan | None:
    """The validated plan, None when the LLM chose no tool; InvalidChoice for anything else."""
    try:
        data = json.loads(raw)
    except ValueError:
        raise InvalidChoice("not JSON") from None
    if not isinstance(data, dict):
        raise InvalidChoice("not an object")
    name = data.get("tool")
    if name is None:
        return None
    spec = tools.get(name) if isinstance(name, str) else None
    if spec is None:
        raise InvalidChoice("unknown tool")
    arguments = sanitize_arguments(spec, data.get("arguments", {}), session_id)
    if [key for key in missing_required(spec, arguments) if key != "session_id"]:
        raise InvalidChoice("missing required arguments")
    return Plan(spec.name, arguments)


def _keyword_plan(message: str, tools: dict[str, ToolSpec], session_id: str | None) -> Plan | None:
    hit = match_keywords(message, set(tools))
    if hit is None:
        return None
    name, defaults = hit
    arguments = sanitize_arguments(tools[name], defaults, session_id)
    return Plan(name, arguments)


async def choose_tool(
    llm: Llm, tools: list[ToolSpec], message: str, session_id: str | None
) -> Plan | None:
    """LLM choice with JSON-schema output; keyword matcher when the LLM fails or says none."""
    by_name = {spec.name: spec for spec in tools}
    try:
        raw = await llm.complete(
            build_messages(tools, message, session_id),
            schema=build_schema(sorted(by_name)),
            max_tokens=200,
        )
        plan = parse_choice(raw, by_name, session_id)
        if plan is not None:
            return plan
    except (LlmError, InvalidChoice) as exc:
        log.info("tool choice by LLM failed (%s); using the keyword matcher", exc)
    return _keyword_plan(message, by_name, session_id)
