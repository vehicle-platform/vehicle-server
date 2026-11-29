"""Literal chat-completion request bodies of the default local path.

Captured from the code before the T59 setting and the T52 router endpoint (commit 5e606dc, the
first parent of the T59 setting merge), with the same fake transport the tests use. They are
pasted, not computed, so the tests pin the wire format instead of comparing the code to itself.
Changing one is a deliberate wire-format change.
"""

from __future__ import annotations

from typing import Any

# choose_tool(TOOLS of test_chat_grammar, "show me something", None): 4 tools + no-tool variant.
CHOOSE_FOUR_TOOLS: dict[str, Any] = {
    "model": "local",
    "messages": [
        {
            "role": "system",
            "content": "You route a motorcycle rider's question to exactly one read-only "
            'tool. Reply with JSON {"tool": <tool name or null>, "arguments": '
            "{...}} and nothing else. Use null when no tool can answer. Only use "
            "argument names listed for the tool (* = required). Never invent "
            "session ids or signal names.\n"
            "Tools:\n"
            "- get_data_card(topic*=coolant|battery,session_id:string): The "
            "ride's numbers for a topic.\n"
            "- get_timeseries_slice(session_id*:string,signals*:array): Raw "
            "samples.\n"
            "- list_sessions(): List rides.\n"
            "- search_knowledge(query*:string,k:integer): Search docs.",
        },
        {"role": "user", "content": "show me something"},
    ],
    "temperature": 0,
    "max_tokens": 200,
    "cache_prompt": True,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "tool_choice",
            "strict": True,
            "schema": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "get_data_card"},
                            "arguments": {
                                "type": "object",
                                "properties": {
                                    "topic": {"enum": ["coolant", "battery"]},
                                    "session_id": {"type": "string", "maxLength": 80},
                                },
                                "required": ["topic"],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "get_timeseries_slice"},
                            "arguments": {
                                "type": "object",
                                "properties": {
                                    "session_id": {"type": "string", "maxLength": 80},
                                    "signals": {
                                        "type": "array",
                                        "items": {"type": "string", "maxLength": 80},
                                        "maxItems": 8,
                                    },
                                },
                                "required": ["session_id", "signals"],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "list_sessions"},
                            "arguments": {
                                "type": "object",
                                "properties": {},
                                "required": [],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "search_knowledge"},
                            "arguments": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string", "maxLength": 80},
                                    "k": {"type": "integer", "minimum": 1, "maximum": 10},
                                },
                                "required": ["query"],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "null"},
                            "arguments": {
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                ]
            },
        },
    },
}

# choose_tool([list_sessions], "list rides", None): one argument-less tool + no-tool variant.
CHOOSE_LIST_SESSIONS: dict[str, Any] = {
    "model": "local",
    "messages": [
        {
            "role": "system",
            "content": (
                "You route a motorcycle rider's question to exactly one read-only tool. "
                'Reply with JSON {"tool": <tool name or null>, "arguments": {...}} and nothing '
                "else. Use null when no tool can answer. Only use argument names listed for the "
                "tool (* = required). Never invent session ids or signal names.\n"
                "Tools:\n- list_sessions(): List rides."
            ),
        },
        {"role": "user", "content": "list rides"},
    ],
    "temperature": 0,
    "max_tokens": 200,
    "cache_prompt": True,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "tool_choice",
            "strict": True,
            "schema": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"const": "list_sessions"},
                            "arguments": {
                                "type": "object",
                                "properties": {},
                                "required": [],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "null"},
                            "arguments": {
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool", "arguments"],
                        "additionalProperties": False,
                    },
                ]
            },
        },
    },
}

# phrase([{"role": "user", "content": "hi"}]).
PHRASE_HI: dict[str, Any] = {
    "model": "local",
    "messages": [{"role": "user", "content": "hi"}],
    "temperature": 0,
    "max_tokens": 1024,
    "cache_prompt": True,
}
