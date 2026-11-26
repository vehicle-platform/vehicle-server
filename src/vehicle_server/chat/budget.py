"""Token budgets of the LLM prompt tiers (D-128 item 3).

Tiers: static prefix, conversation state, recent turns, user memory, question + tool result,
output reserve. The tokenizer is approximate on purpose: characters / 4, rounded up (a
llama.cpp tokenizer call would cost a request; the error is far below the tier margins).
Each tier is cut to its own limit, then, if the sum still exceeds the context window, tiers
are dropped from the bottom: old turns first, then memory, then state. The prefix and the
question + tool result are never dropped (the result is only clipped to its limit).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return -(-len(text) // CHARS_PER_TOKEN)


def clip(text: str, tokens: int) -> str:
    limit = max(tokens, 0) * CHARS_PER_TOKEN
    return text if len(text) <= limit else text[: max(limit - 3, 0)].rstrip() + "..."


@dataclass(frozen=True)
class Budgets:
    prefix: int = 900
    state: int = 150
    turns: int = 200
    memory: int = 100
    question_result: int = 500
    output: int = 250
    window: int = 4096
    turn_count: int = 2  # exchanges kept for the model: 2 local, 8 cloud
    verbatim: bool = False  # local: one trimmed line per turn; cloud: verbatim

    @property
    def input_total(self) -> int:
        return self.window - self.output


LOCAL = Budgets()
CLOUD = Budgets(turns=1200, window=16000, turn_count=8, verbatim=True)
FIELDS = ("prefix", "state", "turns", "memory", "question_result", "output", "window", "turn_count")


def parse(spec: str | None, base: Budgets) -> Budgets:
    """`prefix=900,state=150,...` overrides on `base`; unknown or non-positive entries raise."""
    if not spec:
        return base
    values: dict[str, Any] = {}
    for item in spec.split(","):
        key, _, raw = item.partition("=")
        key = key.strip()
        if key not in FIELDS or not raw.strip().isdigit() or int(raw) < 1:
            raise ValueError(f"invalid chat budget entry: {item!r}")
        values[key] = int(raw)
    return replace(base, **values)


@dataclass(frozen=True)
class Assembled:
    context: str  # state + memory + turns block (may be empty)
    question: str  # question + tool result, clipped
    tokens: dict[str, int]
    dropped: tuple[str, ...]


def _one_line(text: str, tokens_each: int) -> str:
    return clip(" ".join(text.split()), tokens_each)


def assemble(
    budgets: Budgets,
    prefix_tokens: int,
    state_line: str,
    memory_lines: list[str],
    turns: list[tuple[str, str]],
    question_result: str,
) -> Assembled:
    """The context block and the clipped question + result under the budgets."""
    qr = clip(question_result, budgets.question_result)
    state = clip(state_line, budgets.state) if state_line else ""
    memory = clip("\n".join(f"- {m}" for m in memory_lines), budgets.memory) if memory_lines else ""
    turn_lines: list[str] = []
    for q, a in turns[-budgets.turn_count :]:
        if budgets.verbatim:
            turn_lines.append(f"User: {q}\nAssistant: {a}")
        else:
            turn_lines.append(_one_line(f"{q} -> {a}", max(budgets.turns // budgets.turn_count, 1)))
    while turn_lines and estimate_tokens("\n".join(turn_lines)) > budgets.turns:
        turn_lines.pop(0)  # oldest first
    dropped: list[str] = []
    tiers = {"turns": "\n".join(turn_lines), "memory": memory, "state": state}

    def total() -> int:
        return (
            prefix_tokens
            + estimate_tokens(qr)
            + sum(estimate_tokens(v) for v in tiers.values())
            + budgets.output
        )

    for name in ("turns", "memory", "state"):
        if total() <= budgets.window:
            break
        if tiers[name]:
            tiers[name] = ""
            dropped.append(name)
    blocks = []
    # Order from most stable across turns to most dynamic to preserve KV-cache prefix (T72):
    # saved rider memory -> conversation state -> recent turns.
    if tiers["memory"]:
        blocks.append(f"Rider facts (saved by the rider):\n{tiers['memory']}")
    if tiers["state"]:
        blocks.append(f"Conversation state: {tiers['state']}")
    if tiers["turns"]:
        blocks.append(f"Recent turns:\n{tiers['turns']}")
    tokens = {
        "prefix": prefix_tokens,
        **{k: estimate_tokens(v) for k, v in tiers.items()},
        "question_result": estimate_tokens(qr),
        "output": budgets.output,
    }
    return Assembled("\n".join(blocks), qr, tokens, tuple(dropped))
