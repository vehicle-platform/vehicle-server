"""The /chat pipeline: choose tool -> call it -> phrase -> number guard -> template fallback."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, cast

from vehicle_server import i18n
from vehicle_server.chat import (
    answers,
    budget,
    cardlabels,
    chips,
    classify,
    complaints,
    explain,
    followup,
    guard,
    knowledge,
    memorycmd,
    offline_general,
    redact,
    related,
    research,
    smalltalk,
    templates,
)
from vehicle_server.chat import state as convstate
from vehicle_server.chat.answercache import AnswerCache, Slot
from vehicle_server.chat.carry import Carry
from vehicle_server.chat.embedroute import EmbedRouter
from vehicle_server.chat.keywords import has_word, normalize
from vehicle_server.chat.llm import REPORTED_MODEL, REPORTED_TIMINGS, Llm
from vehicle_server.chat.models import (
    ChatRequest,
    ChatResponse,
    KnowledgeSource,
    LlmTimings,
    ModelUsed,
    Source,
    ToolCall,
    sum_predicted,
)
from vehicle_server.chat.planner import (
    REPORTED_CHOICE,
    Plan,
    build_choice_stats,
    choose_tool,
    system_text,
)
from vehicle_server.chat.providers.base import (
    Provider,
    ProviderError,
    WebResearcher,
    stream_phrase,
)
from vehicle_server.chat.providers.openai_compat import OpenAICompatibleProvider
from vehicle_server.chat.router import CARD_TOPICS, SIGNAL_TOPICS, load_routes
from vehicle_server.chat.runner import ToolError, ToolRunner, ToolSpec, TransportError
from vehicle_server.chat.sentences import SentenceSplitter
from vehicle_server.chat.streaming import STREAM, SentenceCallback, StreamState

log = logging.getLogger(__name__)

MAX_RESULT_CHARS = 6000
MAX_ANSWER_CHARS = 1200
MAX_GENERAL_CHARS = 1500


@cache
def _system_prompt(locale: i18n.Locale) -> str:
    return str(i18n.load_chat(locale)["system_prompt"])


RunnerFactory = Callable[[str], ToolRunner]
MAX_RIDES_LISTED = 200
MAX_OTHER_RIDES = 3  # rides tried when the asked one lacks the signal (D-128 item 5)
_WINDOW_ARGS = ("start_ms", "end_ms")
# Tools whose result is about the rider's own problem: its stop advice always reaches the rider.
STOP_TOOLS = frozenset({"check_symptom", "get_fault", "explain_context"})


LOCAL_REF = ModelUsed(provider_id="local", label="Local model", model=None)
USER_REF = ModelUsed(provider_id="user", label="Your provider", model=None)


def clean_model_name(raw: str | None) -> str | None:
    """A model id for display: a local file path becomes its basename without `.gguf`."""
    if raw is None:
        return None
    name = raw.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if name.lower().endswith(".gguf"):
        name = name[: -len(".gguf")]
    return name or None


# Keys whose number is in the sibling `unit` (ride-summary entries, signal statistics).
_UNIT_KEYS = frozenset({"value", "min", "max", "mean", "std", "p05", "p50", "p95"})


def _scalar_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def _flatten(node: Any, path: str, unit: str | None, out: list[str]) -> None:
    """`path (unit): value` lines; a list of named entries is keyed by the entry names.

    Numbers keep their JSON text, so the number guard sees the very same digits.
    """
    if isinstance(node, dict):
        own_unit = node.get("unit")
        entry_unit = own_unit if isinstance(own_unit, str) else None
        for key, value in node.items():
            if key == "unit" and isinstance(value, str):
                continue
            child = f"{path}.{key}" if path else str(key)
            _flatten(value, child, entry_unit if key in _UNIT_KEYS else None, out)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            name = item.get("name") if isinstance(item, dict) else None
            label = name if isinstance(name, str) else str(index)
            _flatten(item, f"{path}[{label}]", None, out)
    else:
        suffix = f" ({unit})" if unit else ""
        out.append(f"{path}{suffix}: {_scalar_text(node)}")


def format_result(result: Any) -> str:
    """The tool result as `name (unit): value` lines for the phrasing prompt (D-127 item 3).

    A bare JSON blob let a small model pair a value with the wrong field or unit ("average
    speed of 1115.83 seconds"); one labelled line per value keeps them together. Never
    computes or converts a value. Clipped to MAX_RESULT_CHARS.
    """
    lines: list[str] = []
    _flatten(result, "", None, lines)
    text = "\n".join(lines) if lines else json.dumps(result, ensure_ascii=False, default=str)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "...(truncated)"


def _jsonable(result: Any) -> dict[str, Any] | list[Any] | str | None:
    if result is None or isinstance(result, (dict, list, str)):
        return result
    return str(result)


def _no_samples(result: Any) -> bool:
    """A `compute_signal_stats` result over no sample at all."""
    samples = result.get("samples") if isinstance(result, dict) else None
    return isinstance(samples, dict) and samples.get("value") == 0


@dataclass
class _Turn:
    """Per-request scratch: the ride list is fetched at most once."""

    request: ChatRequest
    runner: ToolRunner
    carry: Carry
    rides: list[followup.Ride] | None = None
    preloaded: tuple[Plan, Any] | None = None  # the symptom check already run before the LLM
    assumed: str | None = None  # ride date named in the answer when carried state was used
    relaxed: str | None = None  # the fixed text that says which other data answered (_relax)
    cloud_ok: bool = False  # D-149: master flag AND the user's switch (general questions only)
    full_numbers: bool = False  # D-149: the user's "full numbers" option

    async def list_rides(self) -> list[followup.Ride]:
        if self.rides is None:
            listing = await self.runner.call_tool("list_sessions", {"limit": MAX_RIDES_LISTED})
            rows = listing.get("sessions") if isinstance(listing, dict) else None
            self.rides = followup.ride_order(rows)
        return self.rides


def _text_ok(text: str, result: Any, locale: i18n.Locale, explaining: bool) -> bool:
    """The acceptance check of LLM text, for a whole answer and for each streamed sentence."""
    return (
        len(text) <= MAX_ANSWER_CHARS
        and answers.output_ok(text, result, locale)
        and not (explaining and explain.reassures(text, locale))
    )


def _spoken(stream: StreamState | None) -> bool:
    return stream is not None and bool(stream.emitted)


class ChatService:
    def __init__(  # noqa: PLR0913 - one keyword per feature switch
        self,
        default: Llm | Provider,
        runner_factory: RunnerFactory,
        default_ref: ModelUsed = LOCAL_REF,
        on_close: Callable[[], Awaitable[None]] | None = None,
        local_budgets: budget.Budgets = budget.LOCAL,
        cloud_budgets: budget.Budgets = budget.CLOUD,
        history_messages: bool = False,
        explain_prose_min_b: float = explain.DEFAULT_PROSE_MIN_B,
        cloud_general: bool = False,
        offline_guard: offline_general.GuardConfig | None = None,
        answer_cache: AnswerCache | None = None,
        embed_router: EmbedRouter | None = None,
    ) -> None:
        """`default` is the server's own model (local llama-server): the fallback of every user.

        `default_ref` names it in the `model` field of a response (D-127 item 1).
        """
        self._default_ref = default_ref
        self._default: Provider = (
            default if isinstance(default, Provider) else OpenAICompatibleProvider(default)
        )
        self._runner_factory = runner_factory
        self._on_close = on_close
        self._local_budgets = local_budgets
        self._cloud_budgets = cloud_budgets
        self._history_messages = history_messages
        self._explain_min_b = explain_prose_min_b
        self._cloud_general = cloud_general  # D-149 item 2 master switch, off until Q-046
        self._offline = offline_guard  # guarded local answer to a general question; None = off
        self._answer_cache = answer_cache  # T81: per-user cache of LLM-phrased answers; None = off
        self._embed_router = embed_router  # T53: opt-in embedding intent stage; None = off

    async def aclose(self) -> None:
        await self._default.aclose()
        if self._embed_router is not None:
            await self._embed_router.aclose()
        if self._on_close is not None:
            await self._on_close()

    async def answer(
        self,
        request: ChatRequest,
        token: str,
        primary: Provider | None = None,
        withheld: frozenset[str] = frozenset(),
        primary_ref: ModelUsed | None = None,
        carry: Carry | None = None,
        researcher: WebResearcher | None = None,
        user_cloud_general: bool = False,
        full_numbers: bool = False,
        on_sentence: SentenceCallback | None = None,
    ) -> ChatResponse:
        """`on_sentence` (T80): stream the LLM phrasing; each completed sentence is passed to it
        only after the output filter accepted it, and the final response carries a
        `stream_outcome` (what to speak after them). None keeps every answer as before.

        `user_cloud_general` / `full_numbers`: the caller's own switches (D-149); a general
        question goes to the cloud only when this and the server flag are both on.

        `researcher` (the caller's Anthropic provider, web research consent on) may add cited
        web background to an explain answer (D-131 item 4); None keeps every request as before.

        `primary` is the caller's own provider (tried first, the default is the fallback);
        `primary_ref` names it in the response; `withheld` are tool names never offered
        (position tools for a cloud provider)."""
        started = time.monotonic()
        runner = self._runner_factory(token)
        chain: list[tuple[Provider, ModelUsed]] = [(self._default, self._default_ref)]
        if primary is not None:
            chain.insert(0, (primary, primary_ref or USER_REF))
        timings_bucket: list[LlmTimings] = []
        timings_token = REPORTED_TIMINGS.set(timings_bucket)
        choice_bucket: dict[str, Any] = {}
        choice_token = REPORTED_CHOICE.set(choice_bucket)
        stream = StreamState(on_sentence, started) if on_sentence is not None else None
        stream_token = STREAM.set(stream)
        try:
            response = await self._run(
                request,
                runner,
                chain,
                withheld,
                carry or Carry(),
                researcher,
                cloud_ok=self._cloud_general and user_cloud_general,
                full_numbers=full_numbers,
            )
        finally:
            STREAM.reset(stream_token)
            REPORTED_CHOICE.reset(choice_token)
            REPORTED_TIMINGS.reset(timings_token)
            await runner.aclose()
        if timings_bucket:
            response.timings = LlmTimings(
                prompt_n=sum(t.prompt_n for t in timings_bucket),
                cache_n=sum(t.cache_n for t in timings_bucket),
                prompt_ms=round(sum(t.prompt_ms for t in timings_bucket), 3),
                predicted_ms=round(sum(t.predicted_ms for t in timings_bucket), 3),
                predicted_n=sum_predicted(t.predicted_n for t in timings_bucket),
            )
        response.tool_choice = build_choice_stats(choice_bucket)
        response.elapsed_ms = int((time.monotonic() - started) * 1000)
        if stream is not None:
            response.stream_outcome = stream.outcome(response.answer)
        return response

    async def _run(
        self,
        request: ChatRequest,
        runner: ToolRunner,
        chain: list[tuple[Provider, ModelUsed]],
        withheld: frozenset[str],
        carry: Carry,
        researcher: WebResearcher | None = None,
        cloud_ok: bool = False,
        full_numbers: bool = False,
    ) -> ChatResponse:
        locale = request.locale
        command = memorycmd.parse(request.message)
        if command is not None:
            return self._memory_reply(command, carry, locale)
        turn = _Turn(request, runner, carry, cloud_ok=cloud_ok, full_numbers=full_numbers)
        try:
            tools = [t for t in await runner.list_tools() if t.name not in withheld]
            chosen = await self._choose(turn, chain, tools)
            if isinstance(chosen, ChatResponse):
                return chosen
            plan = chosen
            if turn.preloaded is not None and plan is turn.preloaded[0]:
                result = turn.preloaded[1]
            else:
                plan, result = await self._call_relaxed(turn, plan)
        except ToolError as exc:
            log.warning("chat tool step failed: %s", exc)
            return self._finish(self._plain(templates.error(locale), "error"), None, locale, carry)
        sources: list[KnowledgeSource] = []
        if plan.tool == "search_knowledge" and isinstance(result, dict):
            result, sources = knowledge.select(result)  # relevance floor, top 3, short snippets
        elif plan.tool == "get_related" and isinstance(result, dict):
            result, sources = related.select(result)  # unconfirmed items out, defs refs cited
        if (
            plan.tool == "search_knowledge"
            and not sources
            and self._general_wanted(chain)
            and classify.is_general(
                request.message, {t.name for t in tools}, locale, knowledge_miss=True
            )
        ):
            return await self._general(turn, chain)
        response = await self._phrase(request, plan, result, chain, carry, researcher)
        response.sources = sources
        if plan.tool in smalltalk.READING_TOOLS and smalltalk.asks_now(request.message):
            response.answer = answers.fixed("not_live", locale, answer=response.answer)
            if turn.assumed is None:
                turn.assumed = convstate.date_of_session(plan.arguments.get("session_id"))
        if turn.relaxed is not None:
            date = turn.assumed or ""
            response.answer = answers.with_relaxed(response.answer, turn.relaxed, date, locale)
        elif turn.assumed is not None:
            response.answer = answers.with_assumed(response.answer, turn.assumed, locale)
        return self._finish(response, plan, locale, carry, runner_rides=turn.rides)

    async def _call_relaxed(self, turn: _Turn, plan: Plan) -> tuple[Plan, Any]:
        """The tool result; for one signal of one ride, the first rung of the no-dead-end ladder
        (D-128 item 5): without data in the asked window the whole ride, then the newest other
        rides. The answer names what it fell back to. Without any data: the original outcome."""
        error: ToolError | None = None
        result: Any = None
        try:
            result = await turn.runner.call_tool(plan.tool, plan.arguments)
        except TransportError:
            raise
        except ToolError as exc:
            error = exc
        if plan.tool == "compute_signal_stats" and (error is not None or _no_samples(result)):
            asked = plan.arguments.get("session_id")
            whole = {k: v for k, v in plan.arguments.items() if k not in _WINDOW_ARGS}
            tries: list[tuple[str, dict[str, Any], str | None]] = []
            if whole != plan.arguments:
                tries.append(("whole_ride", whole, None))
            others = [r for r in await turn.list_rides() if r[0] != asked][:MAX_OTHER_RIDES]
            tries += [("other_ride", {**whole, "session_id": s}, c[:10]) for s, c in others]
            for text, arguments, date in tries:
                try:
                    found = await turn.runner.call_tool(plan.tool, arguments)
                except TransportError:
                    raise
                except ToolError:
                    continue
                if not _no_samples(found):
                    turn.relaxed, turn.assumed = text, date or turn.assumed
                    return replace(plan, arguments=arguments), found
        if error is not None:
            raise error
        return plan, result

    async def _choose(
        self, turn: _Turn, chain: list[tuple[Provider, ModelUsed]], tools: list[ToolSpec]
    ) -> Plan | ChatResponse:
        """The plan for this question, or the final response when no tool call is needed."""
        request, carry, locale = turn.request, turn.carry, turn.request.locale
        if guard.refuses(request.message):  # before any tool: no data answer to such a request
            text = answers.fixed("refused", locale)
            return self._finish(self._plain(text, "template"), None, locale, carry)
        talk = smalltalk.kind_of(request.message)
        if talk is not None:
            text = answers.fixed(f"talk_{talk}", locale)
            return self._finish(self._plain(text, "template"), None, locale, carry)
        names = {t.name for t in tools}
        resolution = (
            await followup.resolve(
                request.message, carry.state, names, turn.list_rides, request.session_id, locale
            )
            if "list_sessions" in names
            else None
        )
        if resolution is not None and resolution.plan is None:
            text = answers.fixed(resolution.notice or "", locale)
            return self._finish(self._plain(text, "template"), None, locale, carry)
        if resolution is None and await self._is_general(turn, chain, names):
            return await self._general(turn, chain)
        plan: Plan | None
        if resolution is not None:
            plan = resolution.plan
            turn.assumed = resolution.ride_date or convstate.date_of_session(resolution.session_id)
        else:
            plan = await self._route(turn, chain, tools)
        plan = plan or self._topic_card(request, names)
        if plan is None:
            noted = memorycmd.recall(request.message, carry.facts)
            if noted:  # the rider told us: say it back in their own words
                text = answers.fixed("recalled", locale, facts="; ".join(noted))
                return self._finish(self._plain(text, "template"), None, locale, carry)
            unsupported = self._plain(templates.unsupported(locale), "unsupported")
            return self._finish(unsupported, None, locale, carry)
        if resolution is None:
            plan = await self._with_session(plan, tools, turn.list_rides)
            if plan is None:
                none = self._plain(templates.no_sessions(locale), "template")
                return self._finish(none, None, locale, carry)
        return plan

    async def _is_general(
        self, turn: _Turn, chain: list[tuple[Provider, ModelUsed]], names: set[str]
    ) -> bool:
        """Whether the general path answers this. Keeps a symptom match in ``turn.preloaded``."""
        request = turn.request
        if not self._general_wanted(chain):
            return False
        if not classify.is_general(request.message, names, request.locale):
            return False
        # a complaint the symptom matcher knows is a bike question, never a cloud one
        turn.preloaded = await self._symptom_step(request, names, turn.runner)
        return turn.preloaded is None

    async def _route(
        self, turn: _Turn, chain: list[tuple[Provider, ModelUsed]], tools: list[ToolSpec]
    ) -> Plan | None:
        """Pick a tool by the router and, when it does not know, by the models of the chain."""
        request, carry, locale = turn.request, turn.carry, turn.request.locale
        names = {t.name for t in tools}
        menu_tokens = budget.estimate_tokens(system_text(tools))

        async def pre_llm() -> Plan | None:
            if turn.preloaded is None:
                turn.preloaded = await self._symptom_step(request, names, turn.runner)
            return turn.preloaded[0] if turn.preloaded else None

        def context_for(index: int) -> str:
            ref = chain[index][1]
            return self._assemble(ref, carry, menu_tokens, request.message).context

        return await choose_tool(
            [provider for provider, _ in chain],
            tools,
            request.message,
            request.session_id,
            locale,
            pre_llm=pre_llm,
            context_for=context_for,
            embed_router=self._embed_router,
        )

    def _general_wanted(self, chain: list[tuple[Provider, ModelUsed]]) -> bool:
        """General questions take their own path (never a cloud tool choice) when the cloud
        may answer them, the guarded local answer is on, the master flag is on, or the caller
        has a non-local provider configured: whichever switch is off, such a question is
        answered locally or with the fixed sentence, never sent to a cloud provider."""
        return (
            self._cloud_general
            or self._offline is not None
            or any(ref.provider_id != "local" for _, ref in chain)
        )

    async def _general(self, turn: _Turn, chain: list[tuple[Provider, ModelUsed]]) -> ChatResponse:
        """A general-knowledge answer (D-149 item 2): the caller's cloud provider when the user
        and the server allow it, else (or when it fails) the local model through the guard,
        else the fixed "not available offline" sentence.

        Only the question goes out (no history, memory, state or tool result), and a cloud
        request passes the provider's redaction gate."""
        request, carry, locale = turn.request, turn.carry, turn.request.locale
        if turn.cloud_ok:
            reply = await self._general_cloud(turn, chain)
            if reply is not None:
                return self._finish(reply, None, locale, carry)
        if self._offline is not None:
            reply = await self._general_local(request, self._offline)
            if reply is not None:
                return self._finish(reply, None, locale, carry)
        offline = self._plain(answers.fixed("general_offline", locale), "template")
        return self._finish(offline, None, locale, carry)

    async def _general_cloud(
        self, turn: _Turn, chain: list[tuple[Provider, ModelUsed]]
    ) -> ChatResponse | None:
        locale = turn.request.locale
        messages = [
            {"role": "system", "content": answers.fixed("general_system", locale)},
            {"role": "user", "content": turn.request.message},
        ]
        for provider, ref in chain:
            if ref.provider_id == "local":
                continue
            token = redact.FULL_NUMBERS.set(turn.full_numbers)
            try:
                text = await provider.phrase(messages, max_tokens=answers.MAX_LLM_TOKENS)
            except ProviderError as exc:
                log.info("general answer by a cloud provider failed (%s)", exc.kind)
                continue
            finally:
                redact.FULL_NUMBERS.reset(token)
            if text.strip() and len(text) <= MAX_GENERAL_CHARS and answers.general_ok(text, locale):
                used = ref.model_copy(update={"model": clean_model_name(ref.model)})
                return ChatResponse(answer=text.strip(), source="llm", model=used, elapsed_ms=0)
            log.info("general answer rejected by the output filter or length check")
        return None

    async def _general_local(
        self, request: ChatRequest, config: offline_general.GuardConfig
    ) -> ChatResponse | None:
        """The local model's best-effort answer, only when it passes the deterministic guard."""
        locale = request.locale
        try:
            text = await self._default.phrase(
                offline_general.messages(request.message, locale),
                max_tokens=offline_general.MAX_TOKENS,
            )
        except ProviderError as exc:
            log.info("offline general answer failed (%s)", exc.kind)
            return None
        reason = offline_general.check(text, request.message, locale, config)
        if reason is not None:
            log.info("offline general answer rejected by the guard (%s)", reason)
            return None
        used = self._default_ref.model_copy(
            update={"model": clean_model_name(self._default_ref.model)}
        )
        return ChatResponse(
            answer=offline_general.with_note(text, locale),
            source="llm",
            model=used,
            elapsed_ms=0,
        )

    async def _symptom_step(
        self, request: ChatRequest, names: set[str], runner: ToolRunner
    ) -> tuple[Plan, Any] | None:
        """The deterministic complaint matcher, before the LLM tool choice (D-127 item 2): a
        non-empty `matched` list is an answer; anything else leaves the question to the rest."""
        if "check_symptom" not in names or complaints.asks_advice(request.message):
            return None
        arguments: dict[str, Any] = {"complaint": request.message[:500], "locale": request.locale}
        if request.session_id:
            arguments["session_id"] = request.session_id
        try:
            result = await runner.call_tool("check_symptom", arguments)
        except ToolError:
            return None
        matched = result.get("matched") if isinstance(result, dict) else None
        if isinstance(matched, list) and matched:
            return Plan("check_symptom", arguments, "symptom"), result
        return None

    @staticmethod
    def _topic_card(request: ChatRequest, names: set[str]) -> Plan | None:
        """Last rung before "unsupported": a data card when the question names a topic."""
        if "get_data_card" not in names:
            return None
        routes = load_routes()
        text = normalize(request.message)
        topic = next((t for t in (*SIGNAL_TOPICS, *CARD_TOPICS) if has_word(text, routes[t])), None)
        if topic is None:
            return None
        args: dict[str, Any] = {"topic": CARD_TOPICS.get(topic, topic)}
        if request.session_id:
            args["session_id"] = request.session_id
        return Plan("get_data_card", args, topic)

    async def _with_session(
        self,
        plan: Plan,
        tools: list[ToolSpec],
        list_rides: Callable[[], Awaitable[list[followup.Ride]]],
    ) -> Plan | None:
        """The ride with the newest start time when the tool needs a session_id and the
        question named none. Never the newest import: `/sessions` is ordered by import time,
        while "last ride" means the newest ride start (the same rule as `get_data_card`)."""
        spec = next(t for t in tools if t.name == plan.tool)
        needs = "session_id" in spec.input_schema.get("required", [])
        if not needs or "session_id" in plan.arguments:
            return plan
        if not any(t.name == "list_sessions" for t in tools):
            return None
        ordered = await list_rides()
        if not ordered:
            return None
        return replace(plan, arguments={**plan.arguments, "session_id": ordered[0][0]})

    def _memory_reply(
        self, command: memorycmd.MemoryCommand, carry: Carry, locale: i18n.Locale
    ) -> ChatResponse:
        if carry.temporary:
            return self._plain(answers.fixed("memory_temporary", locale), "template")
        ops = carry.memory
        if ops is None:
            return self._plain(answers.fixed("memory_user_only", locale), "template")
        if command.kind == "remember":
            if not command.text:
                return self._plain(answers.fixed("memory_empty_fact", locale), "template")
            saved = ops.remember(command.text)
            key = "memory_full" if saved is None else "remembered"
            return self._plain(answers.fixed(key, locale, fact=saved or ""), "template")
        removed = ops.forget_all() if command.kind == "forget_all" else ops.forget(command.text)
        key = "forgot" if removed else "forgot_none"
        return self._plain(answers.fixed(key, locale, count=removed), "template")

    def _assemble(
        self, ref: ModelUsed, carry: Carry, prefix_tokens: int, question_result: str
    ) -> budget.Assembled:
        """The context block under the budgets of the provider's kind (local or cloud)."""
        budgets = self._local_budgets if ref.provider_id == "local" else self._cloud_budgets
        return budget.assemble(
            budgets,
            prefix_tokens,
            convstate.describe(carry.state),
            carry.facts,
            carry.turns,
            question_result,
        )

    def _phrase_messages(
        self,
        ref: ModelUsed,
        carry: Carry,
        system_prompt: str,
        prefix_tokens: int,
        question_result: str,
    ) -> list[dict[str, str]]:
        """Phrasing prompt messages for one provider."""
        if not self._history_messages:
            built = self._assemble(ref, carry, prefix_tokens, question_result)
            user = f"{built.context}\n{built.question}" if built.context else built.question
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ]
        budgets = self._local_budgets if ref.provider_id == "local" else self._cloud_budgets
        built_msgs = budget.assemble_messages(
            budgets,
            prefix_tokens,
            convstate.describe(carry.state),
            carry.facts,
            carry.turns,
            question_result,
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for q, a in built_msgs.history:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": built_msgs.user})
        return messages

    def _finish(
        self,
        response: ChatResponse,
        plan: Plan | None,
        locale: i18n.Locale,
        carry: Carry,
        runner_rides: list[followup.Ride] | None = None,
    ) -> ChatResponse:
        """Chips and the new conversation state."""
        bound = bool(
            carry.state.session_id
            or (plan is not None and any(k in plan.arguments for k in convstate.SESSION_ARGS))
        )
        response.chips = chips.make_chips(plan, locale, bound)
        if plan is not None:
            dates = {sid: created[:10] for sid, created in runner_rides or [] if created}
            response.new_state = convstate.update(
                carry.state,
                plan.tool,
                plan.arguments,
                plan.focus,
                plan.parts,
                response.result,
                dates,
            )
        response.result = cardlabels.localized(response.result, locale)
        return response

    async def _phrase(  # noqa: C901 - one linear pipeline; the cache steps are helpers
        self,
        request: ChatRequest,
        plan: Plan,
        result: Any,
        chain: list[tuple[Provider, ModelUsed]],
        carry: Carry,
        researcher: WebResearcher | None = None,
    ) -> ChatResponse:
        locale = request.locale
        call = ToolCall(name=plan.tool, arguments=plan.arguments)
        explaining = plan.tool == "explain_context" and isinstance(result, dict)
        if explaining:
            # D-131 item 3: free prose only from a provider the capability rule allows
            chain = [
                (p, r)
                for p, r in chain
                if explain.prose_allowed(r, self._explain_min_b) and result.get("available") is True
            ]
        if explaining and not chain:
            return self._explain_template(plan, result, call, locale)
        if not explaining and not answers.uses_llm(plan, result):
            text = answers.render(plan, result, locale)
            if text is not None:  # template-first: no LLM call for a small set of values
                return ChatResponse(
                    answer=text,
                    source="template",
                    model=None,
                    tool=call,
                    result=_jsonable(result),
                    elapsed_ms=0,
                )
        slot = self._cache_slot(request, plan, result, chain, carry, explaining)
        cached = await self._cache_hit(slot, call, result, locale)
        if cached is not None:
            return cached
        answer: str | None = None
        used: ModelUsed | None = None
        first_answered = False
        shown: Any = result
        if explaining:  # trimmed to the explain budget, no rider-written text (D-131 item 3)
            shown = explain.compact(result, lambda doc: explain.estimate(doc, format_result))

        def build_question_result(data: Any) -> str:
            text = (
                f"Question: {request.message}\nTool: {plan.tool}\n"
                f"Result (name (unit): value):\n{format_result(data)}"
            )
            if explaining:
                text += f"\n{answers.fixed('explain_task', locale)}"
            elif plan.tool == "search_knowledge":
                text += f"\n{answers.fixed('knowledge_task', locale)}"
            return text

        question_result = build_question_result(shown)
        # D-149 item 3: a cloud prompt never carries a position/place/trace/identifier field
        cloud_result = (
            build_question_result(redact.scrub_result(shown))
            if any(r.provider_id != "local" for _, r in chain)
            else question_result
        )
        system_prompt = _system_prompt(locale)
        prefix_tokens = budget.estimate_tokens(system_prompt)
        for provider, ref in chain:
            messages = self._phrase_messages(
                ref,
                carry,
                system_prompt,
                prefix_tokens,
                question_result if ref.provider_id == "local" else cloud_result,
            )
            REPORTED_MODEL.set(None)
            phrased: str | None = None
            try:
                phrased = await self._phrase_once(provider, messages, result, locale, explaining)
            except ProviderError as exc:
                log.info("phrasing by a provider failed (%s); trying the next", exc)
            if phrased is not None and _text_ok(phrased, result, locale, explaining):
                answer = phrased
                first_answered = provider is chain[0][0]
                reported = clean_model_name(REPORTED_MODEL.get())
                used = ref.model_copy(update={"model": reported or clean_model_name(ref.model)})
                break
            if _spoken(STREAM.get()):
                break  # the client already has sentences: the template answers, not the next one
            log.info("no usable LLM answer from this provider")
        await self._cache_put(slot, answer, used, first_answered)
        if answer and plan.tool in STOP_TOOLS:
            answer = explain.with_stop(answer, result, locale)
        fallback = answers.render(plan, result, locale) or templates.render(
            plan.tool, result, locale
        )
        text_out = answer or fallback
        if explaining:
            text_out = await self._with_web(text_out, request, result, chain, researcher, locale)
        return ChatResponse(
            answer=text_out,
            source="llm" if answer else "template",
            model=used,
            tool=call,
            result=_jsonable(result),
            elapsed_ms=0,
        )

    async def _cache_hit(
        self, slot: Slot | None, call: ToolCall, result: Any, locale: i18n.Locale
    ) -> ChatResponse | None:
        """The cached LLM text as a response, only when it passes the output filter against the
        current tool result (T81)."""
        if slot is None or self._answer_cache is None:
            return None
        hit = await self._answer_cache.get(slot)
        if hit is None or not _text_ok(hit[0], result, locale, False):
            return None
        text = explain.with_stop(hit[0], result, locale) if call.name in STOP_TOOLS else hit[0]
        return ChatResponse(
            answer=text,
            source="llm",
            model=hit[1],
            tool=call,
            result=_jsonable(result),
            elapsed_ms=0,
            cached=True,
        )

    async def _cache_put(
        self, slot: Slot | None, answer: str | None, used: ModelUsed | None, first: bool
    ) -> None:
        """Stores an accepted LLM text; never a template, a replaced text or a fallback
        provider's text (`first`: the first provider of the chain answered)."""
        if answer and first and slot is not None and self._answer_cache is not None:
            await self._answer_cache.put(slot, answer, used)

    def _cache_slot(
        self,
        request: ChatRequest,
        plan: Plan,
        result: Any,
        chain: list[tuple[Provider, ModelUsed]],
        carry: Carry,
        explaining: bool,
    ) -> Slot | None:
        """Where this answer would be cached (T81); None for anyone but a signed-in user, a
        temporary chat, an explanation, or data the cache must not hold."""
        cache = self._answer_cache
        if cache is None or explaining or carry.user is None or carry.temporary or not chain:
            return None
        ref = chain[0][1]
        return cache.slot(
            user=carry.user,
            question=request.message,
            locale=request.locale,
            model_id=f"{ref.provider_id}|{clean_model_name(ref.model) or ''}",
            tool=plan.tool,
            arguments=plan.arguments,
            result=result,
            context=[carry.state.to_row(), carry.facts, carry.turns],
            prompt_version=hashlib.sha256(_system_prompt(request.locale).encode()).hexdigest()[:16],
            conversation_id=carry.conversation_id,
        )

    @staticmethod
    async def _with_web(
        text: str,
        request: ChatRequest,
        result: Any,
        chain: list[tuple[Provider, ModelUsed]],
        researcher: WebResearcher | None,
        locale: i18n.Locale,
    ) -> str:
        """The plain explain answer, then the cited web background when the caller's own
        provider may research (D-131 item 4)."""
        if researcher is None or not any(p is cast(Provider, researcher) for p, _ in chain):
            return text
        web = await research.web_background(researcher, request.message, result, locale)
        return text if web is None else f"{text}\n\n{web.render(locale)}"

    async def _phrase_once(
        self,
        provider: Provider,
        messages: list[dict[str, str]],
        result: Any,
        locale: i18n.Locale,
        explaining: bool,
    ) -> str | None:
        """One provider's text: streamed through the active `StreamState` (T80), else one call."""
        stream = STREAM.get()
        if stream is None:
            return await provider.phrase(messages, max_tokens=answers.MAX_LLM_TOKENS)
        return await self._phrase_streaming(stream, provider, messages, result, locale, explaining)

    @staticmethod
    async def _phrase_streaming(
        stream: StreamState,
        provider: Provider,
        messages: list[dict[str, str]],
        result: Any,
        locale: i18n.Locale,
        explaining: bool,
    ) -> str | None:
        """The whole streamed text, emitting each sentence only after the output filter accepted
        it (T80). None: a sentence failed, so the stream was closed; ProviderError: the stream
        failed. The caller still checks the whole text exactly as for a non-streamed answer."""

        def sentence_ok(sentence: str) -> bool:
            return len(stream.prefix) + len(sentence) <= MAX_ANSWER_CHARS and _text_ok(
                sentence.strip(), result, locale, explaining
            )

        splitter = SentenceSplitter()
        parts: list[str] = []
        async with contextlib.aclosing(
            stream_phrase(provider, messages, answers.MAX_LLM_TOKENS)
        ) as deltas:
            async for delta in deltas:
                if not parts:
                    delta = delta.lstrip()  # `phrase` strips the reply, the prefix must match
                    if not delta:
                        continue
                parts.append(delta)
                for sentence in splitter.feed(delta):
                    if not sentence_ok(sentence):
                        return None  # leaving the block closes the provider's stream
                    await stream.emit(sentence)
        text = "".join(parts).strip()
        if not text:
            raise ProviderError("LLM answered with an empty message", "bad_response")
        tail = splitter.flush().rstrip()
        if tail and not _text_ok(text, result, locale, explaining):
            return text  # the caller rejects the whole text; the tail is never emitted
        if tail:
            if not sentence_ok(tail):
                return None
            await stream.emit(tail)
        return text

    @staticmethod
    def _explain_template(
        plan: Plan, result: Any, call: ToolCall, locale: i18n.Locale
    ) -> ChatResponse:
        """The fixed explanation (small or unsized local model, or nothing to explain)."""
        return ChatResponse(
            answer=answers.render(plan, result, locale) or "",
            source="template",
            model=None,
            tool=call,
            result=_jsonable(result),
            elapsed_ms=0,
        )

    @staticmethod
    def _plain(answer: str, source: Source) -> ChatResponse:
        return ChatResponse(answer=answer, source=source, elapsed_ms=0)
