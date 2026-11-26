"""Step 1 of the pipeline: pick one vehicle-mcp tool and its arguments."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vehicle_server import i18n
from vehicle_server.chat.keywords import match_keywords
from vehicle_server.chat.providers.base import Provider, ProviderError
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
    focus: str | None = None  # what the question asked about (router rule id), for templates
    parts: tuple[str, ...] = ()  # statistic parts asked for: max / min / mean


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


def _field(name: str, prop: dict[str, Any], required: set[str]) -> str:
    star = "*" if name in required else ""
    options = prop.get("enum")
    if isinstance(options, list) and options:
        return f"{name}{star}={'|'.join(str(o) for o in options)}"
    return f"{name}{star}:{prop.get('type', 'any')}"


def _describe(spec: ToolSpec) -> str:
    """One menu line: name, argument names (types or enum values), a short description."""
    props = spec.input_schema.get("properties", {})
    required = set(spec.input_schema.get("required", []))
    fields = ",".join(_field(n, p, required) for n, p in props.items() if isinstance(p, dict))
    first_line = spec.description.strip().splitlines()[0] if spec.description.strip() else ""
    return f"- {spec.name}({fields}): {first_line[:90]}"


DEFAULT_REPLY = '{"tool": <tool name or null>, "arguments": {...}}'


def system_text(tools: list[ToolSpec], reply: str = DEFAULT_REPLY, none_word: str = "null") -> str:
    """The static, byte-stable routing prefix (system prompt + tool menu)."""
    return (
        "You route a motorcycle rider's question to exactly one read-only tool. Reply with JSON "
        f"{reply} and nothing else. Use {none_word} when no "
        "tool can answer. Only use argument names listed for the tool (* = required). Never "
        "invent session ids or signal names.\nTools:\n"
        + "\n".join(_describe(t) for t in sorted(tools, key=lambda t: t.name))
    )


def build_messages(
    tools: list[ToolSpec],
    message: str,
    session_id: str | None,
    reply: str = DEFAULT_REPLY,
    none_word: str = "null",
    context: str = "",
) -> list[dict[str, str]]:
    """`context` (state, memory, recent turns, D-128) goes after the prefix, in the user part."""
    system = system_text(tools, reply, none_word)
    user = message if session_id is None else f"{message}\n(session_id: {session_id})"
    if context:
        user = f"{context}\nQuestion: {user}"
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
    providers: Sequence[Provider],
    tools: list[ToolSpec],
    message: str,
    session_id: str | None,
    locale: i18n.Locale = "en",
    pre_llm: Callable[[], Awaitable[Plan | None]] | None = None,
    context_for: Callable[[int], str] | None = None,
) -> Plan | None:
    """Router rules first (exact, no LLM call); then `pre_llm` (a cheap deterministic step,
    e.g. the symptom check); then the providers in order, each with its own context block;
    the legacy keyword matcher when all fail or say none."""
    from vehicle_server.chat.router import route  # lazy: the router imports Plan from here

    names = {spec.name for spec in tools}
    routed = route(message, names, session_id, locale)
    if routed is not None:
        return Plan(
            routed.tool,
            sanitize_arguments(
                next(t for t in tools if t.name == routed.tool), routed.arguments, None
            ),
            routed.focus,
            routed.parts,
        )
    if pre_llm is not None:
        early = await pre_llm()
        if early is not None:
            return early
    by_name = {spec.name: spec for spec in tools}
    for index, provider in enumerate(providers):
        context = context_for(index) if context_for else ""
        try:
            if context:
                plan = await provider.choose_tool(tools, message, session_id, context=context)
            else:
                plan = await provider.choose_tool(tools, message, session_id)
            if plan is not None:
                return plan
            break  # the model chose no tool: not a failure, do not ask the next provider
        except ProviderError as exc:
            log.info("tool choice by a provider failed (%s); trying the next", exc)
    return _keyword_plan(message, by_name, session_id)
