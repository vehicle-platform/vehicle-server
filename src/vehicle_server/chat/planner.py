"""Step 1 of the pipeline: pick one vehicle-mcp tool and its arguments."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vehicle_server import i18n
from vehicle_server.chat.keywords import match_keywords
from vehicle_server.chat.llm import REPORTED_TIMINGS
from vehicle_server.chat.models import LlmTimings, ToolChoiceStats, sum_predicted
from vehicle_server.chat.providers.base import Provider, ProviderError
from vehicle_server.chat.runner import ToolSpec
from vehicle_server.ingest import SESSION_ID_RE

if TYPE_CHECKING:
    from vehicle_server.chat.embedroute import EmbedRouter

log = logging.getLogger(__name__)

# Per-request scratch populated by `parse_choice` and `choose_tool` (T59 measurement).
REPORTED_CHOICE: ContextVar[dict[str, Any] | None] = ContextVar("reported_choice", default=None)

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


def _bound_ok(schema: dict[str, Any], value: Any) -> bool:
    """The declared bounds of one argument: enum, minimum / maximum, maxLength, maxItems and
    the item type of an array. Read from the same tool schema the T59 grammar is built from
    (`_grammar_prop`), so a cloud reply is held to what the local grammar enforces. The
    grammar's own caps (`GRAMMAR_MAX_*`) are loop guards, not part of the contract."""
    enum = schema.get("enum")
    if isinstance(enum, list) and enum and value not in enum:
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        low, high = schema.get("minimum"), schema.get("maximum")
        if isinstance(low, (int, float)) and not isinstance(low, bool) and value < low:
            return False
        if isinstance(high, (int, float)) and not isinstance(high, bool) and value > high:
            return False
    if isinstance(value, str):
        limit = schema.get("maxLength")
        if isinstance(limit, int) and not isinstance(limit, bool) and len(value) > limit:
            return False
    if isinstance(value, list):
        limit = schema.get("maxItems")
        if isinstance(limit, int) and not isinstance(limit, bool) and len(value) > limit:
            return False
        items = schema.get("items")
        if isinstance(items, dict) and not all(
            _type_ok(items, v) and _bound_ok(items, v) for v in value
        ):
            return False
    return True


def sanitize_arguments(spec: ToolSpec, raw: Any, session_id: str | None) -> dict[str, Any]:
    """Keep only keys of the tool's input schema with the right type and within its declared
    bounds (T79; a value outside them rejects the choice); pin the request's session."""
    if not isinstance(raw, dict):
        raise InvalidChoice("arguments is not an object")
    properties = spec.input_schema.get("properties", {})
    arguments: dict[str, Any] = {}
    for key, value in raw.items():
        prop = properties.get(key)
        if not isinstance(prop, dict) or value is None or not _type_ok(prop, value):
            continue
        if not _bound_ok(prop, value):
            # Out of the declared range: the reply is not what the grammar would allow, so the
            # whole choice is rejected (template/keyword fallback), not silently trimmed.
            raise InvalidChoice(f"argument {key} outside its declared bounds")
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


# T59 (Ride LLM stage 1): llama-server turns a JSON schema into a GBNF grammar, so a closed
# per-tool schema constrains the arguments as well as the tool name. Free strings and arrays are
# bounded so a looping small model cannot run to max_tokens inside one value.
GRAMMAR_MAX_STRING = 80
GRAMMAR_MAX_ITEMS = 8
_SCALARS = (str, int, float, bool)


def _cap(value: Any, ceiling: int) -> int:
    """A positive integer bound from the tool schema, capped at `ceiling` (absent = ceiling)."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return min(value, ceiling)
    return ceiling


def _grammar_prop(prop: dict[str, Any]) -> dict[str, Any] | None:
    """The grammar form of one argument schema; None when it cannot be expressed simply."""
    enum = prop.get("enum")
    if isinstance(enum, list) and enum and all(isinstance(v, _SCALARS) for v in enum):
        return {"enum": list(enum)}
    kind = prop.get("type")
    if kind == "string":
        return {"type": "string", "maxLength": _cap(prop.get("maxLength"), GRAMMAR_MAX_STRING)}
    if kind in ("integer", "number"):
        out: dict[str, Any] = {"type": kind}
        for key in ("minimum", "maximum"):
            value = prop.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = value
        return out
    if kind == "boolean":
        return {"type": "boolean"}
    if kind == "array":
        items = prop.get("items")
        inner = _grammar_prop(items) if isinstance(items, dict) else None
        if inner is None or inner.get("type") == "array":
            return None
        maxitems = _cap(prop.get("maxItems"), GRAMMAR_MAX_ITEMS)
        return {"type": "array", "items": inner, "maxItems": maxitems}
    return None


def _grammar_arguments(spec: ToolSpec) -> dict[str, Any]:
    """A closed object of the tool's expressible arguments.

    An optional argument the grammar cannot express is left out (the model cannot send it); a
    required one leaves the whole object open, so the tool stays choosable and
    `sanitize_arguments` validates as before.
    """
    raw_props = spec.input_schema.get("properties", {})
    props = raw_props if isinstance(raw_props, dict) else {}
    raw_required = spec.input_schema.get("required", [])
    required = (
        [r for r in raw_required if isinstance(r, str)] if isinstance(raw_required, list) else []
    )
    out: dict[str, Any] = {}
    for name, prop in props.items():
        converted = _grammar_prop(prop) if isinstance(prop, dict) else None
        if converted is None:
            if name in required:
                return {"type": "object"}
            continue
        out[name] = converted
    return {
        "type": "object",
        "properties": out,
        "required": [r for r in required if r in out],
        "additionalProperties": False,
    }


def build_grammar_schema(tools: Sequence[ToolSpec]) -> dict[str, Any]:
    """One closed variant per tool (`tool` first, so the name selects the argument branch) and
    a no-tool variant with empty arguments. Same reply shape as `build_schema`."""
    variants: list[dict[str, Any]] = [
        {
            "type": "object",
            "properties": {"tool": {"const": spec.name}, "arguments": _grammar_arguments(spec)},
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        }
        for spec in sorted(tools, key=lambda t: t.name)
    ]
    variants.append(
        {
            "type": "object",
            "properties": {
                "tool": {"type": "null"},
                "arguments": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        }
    )
    return {"anyOf": variants}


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


def _record_choice(**fields: Any) -> None:
    bucket = REPORTED_CHOICE.get()
    if bucket is not None:
        bucket.update(fields)


def parse_choice(raw: str, tools: dict[str, ToolSpec], session_id: str | None) -> Plan | None:
    """The validated plan, None when the LLM chose no tool; InvalidChoice for anything else."""
    try:
        data = json.loads(raw)
    except ValueError:
        _record_choice(args_unchanged=False, invalid=True)
        raise InvalidChoice("not JSON") from None
    if not isinstance(data, dict):
        _record_choice(args_unchanged=False, invalid=True)
        raise InvalidChoice("not an object")
    name = data.get("tool")
    if name is None:
        raw_args = data.get("arguments", {})
        _record_choice(
            args_unchanged=(isinstance(raw_args, dict) and raw_args == {}), invalid=False
        )
        return None
    spec = tools.get(name) if isinstance(name, str) else None
    if spec is None:
        _record_choice(args_unchanged=False, invalid=True)
        raise InvalidChoice("unknown tool")
    raw_args = data.get("arguments", {})
    try:
        unpinned = sanitize_arguments(spec, raw_args, None)
    except InvalidChoice:
        _record_choice(args_unchanged=False, invalid=True)
        raise
    args_unchanged = isinstance(raw_args, dict) and unpinned == raw_args
    # Twice on purpose: `unpinned` (no session pinned) shows whether the model's own arguments
    # survived sanitising (telemetry); `arguments` is the plan, with the request's session pinned.
    arguments = sanitize_arguments(spec, raw_args, session_id)
    if [key for key in missing_required(spec, arguments) if key != "session_id"]:
        _record_choice(args_unchanged=False, invalid=True)
        raise InvalidChoice("missing required arguments")
    _record_choice(args_unchanged=args_unchanged, invalid=False)
    return Plan(spec.name, arguments)


def _keyword_plan(message: str, tools: dict[str, ToolSpec], session_id: str | None) -> Plan | None:
    hit = match_keywords(message, set(tools))
    if hit is None:
        return None
    name, defaults = hit
    arguments = sanitize_arguments(tools[name], defaults, session_id)
    return Plan(name, arguments)


def _choice_tokens(timings: Sequence[LlmTimings]) -> dict[str, int | None]:
    if not timings:
        return {}
    return {
        "prompt_n": sum(t.prompt_n for t in timings),
        "cache_n": sum(t.cache_n for t in timings),
        "predicted_n": sum_predicted(t.predicted_n for t in timings),
    }


def build_choice_stats(raw: dict[str, Any] | None) -> ToolChoiceStats | None:
    """Validate the per-request choice scratch into ToolChoiceStats, or None if unused."""
    if not raw or "outcome" not in raw:
        return None
    return ToolChoiceStats(
        outcome=raw["outcome"],
        args_unchanged=raw.get("args_unchanged"),
        fallback=bool(raw.get("fallback", False)),
        latency_ms=raw.get("latency_ms"),
        prompt_n=raw.get("prompt_n"),
        cache_n=raw.get("cache_n"),
        predicted_n=raw.get("predicted_n"),
    )


async def choose_tool(
    providers: Sequence[Provider],
    tools: list[ToolSpec],
    message: str,
    session_id: str | None,
    locale: i18n.Locale = "en",
    pre_llm: Callable[[], Awaitable[Plan | None]] | None = None,
    context_for: Callable[[int], str] | None = None,
    embed_router: EmbedRouter | None = None,
) -> Plan | None:
    """Router rules first (exact, no LLM call); then `pre_llm` (a cheap deterministic step,
    e.g. the symptom check); then `embed_router` (T53, opt-in, confident intents only, falls
    through on any doubt or failure); then the providers in order, each with its own context block;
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
    if embed_router is not None:
        embedded = await embed_router.route(message, names, session_id, locale)
        if embedded is not None:
            return Plan(
                embedded.tool,
                sanitize_arguments(
                    next(t for t in tools if t.name == embedded.tool), embedded.arguments, None
                ),
                embedded.focus,
                embedded.parts,
            )
    by_name = {spec.name: spec for spec in tools}
    timings_bucket = REPORTED_TIMINGS.get()
    t_before = len(timings_bucket) if timings_bucket is not None else 0
    started = time.monotonic()
    called = False
    outcome: str = "error"
    for index, provider in enumerate(providers):
        context = context_for(index) if context_for else ""
        called = True
        # Per-provider scratch: an earlier provider's `invalid` must not label this one's failure.
        scratch = REPORTED_CHOICE.get()
        if scratch is not None:
            scratch.pop("invalid", None)
            scratch.pop("args_unchanged", None)
        try:
            if context:
                plan = await provider.choose_tool(tools, message, session_id, context=context)
            else:
                plan = await provider.choose_tool(tools, message, session_id)
            latency_ms = round((time.monotonic() - started) * 1000.0, 3)
            toks = _choice_tokens(timings_bucket[t_before:] if timings_bucket is not None else ())
            if plan is not None:
                _record_choice(outcome="ok", fallback=False, latency_ms=latency_ms, **toks)
                return plan
            outcome = "none"
            break  # the model chose no tool: not a failure, do not ask the next provider
        except ProviderError as exc:
            bucket = REPORTED_CHOICE.get()
            outcome = "invalid" if (bucket and bucket.get("invalid")) else "error"
            log.warning("tool choice by a provider failed (%s); trying the next", exc)
    kw_plan = _keyword_plan(message, by_name, session_id)
    if called:
        latency_ms = round((time.monotonic() - started) * 1000.0, 3)
        toks = _choice_tokens(timings_bucket[t_before:] if timings_bucket is not None else ())
        _record_choice(
            outcome=outcome,
            fallback=(outcome in ("invalid", "error") and kw_plan is not None),
            latency_ms=latency_ms,
            **toks,
        )
    return kw_plan
