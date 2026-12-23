"""D-149 follow-up: the guarded local answer to a general question."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from vehicle_server.chat import classify
from vehicle_server.chat.offline_general import GuardConfig, check
from vehicle_server.chat.providers.base import ProviderError

from .test_chat import FakeLlm, choice
from .test_chat_llm_routing import TOOL_NAMES, Cloud, run_chat

CFG = GuardConfig()
Q = "What is the capital of France?"


def local(text: str | Exception) -> FakeLlm:
    return FakeLlm(choice(None), text)


def ask(
    text: str | Exception,
    cloud: Cloud | None = None,
    question: str = Q,
    locale: str = "en",
    flag: bool = False,
    user: bool = False,
    guard: GuardConfig | None = CFG,
):
    llm = local(text)
    reply = run_chat(question, cloud, flag=flag, user=user, local=llm, guard=guard, locale=locale)
    return reply, llm


# ---------------------------------------------------------------- the guard itself


@pytest.mark.parametrize(
    "answer,question,reason",
    [
        ("", Q, "empty"),
        ("x" * 500, Q, "length"),
        ("Yes, it is safe to keep riding.", Q, "filter"),
        ("The Eiffel Tower is 330 meters tall.", "How tall is the Eiffel Tower?", "numbers"),
        ("It happened in March.", "When did it happen?", "numbers"),
        ("It was written by Leo Tolstoy, I think.", "Who wrote War and Peace?", "names"),
        ("It uses NASA data.", "What does it use?", "names"),
        ("Yes. No.", "Is it so?", "contradiction"),
        ("The sky is blue. The sky is not blue.", "Is the sky blue?", "contradiction"),
    ],
)
def test_guard_rejects(answer: str, question: str, reason: str) -> None:
    assert check(answer, question, "en", CFG) == reason


@pytest.mark.parametrize(
    "answer,question",
    [
        ("I don't know.", Q),
        ("The capital of France is a big city.", Q),
        ("Two plus two is 4, I think.", "What is 4 plus 4 and 2 plus 2?"),
        ("France is a country.", "Where is France?"),
    ],
)
def test_guard_accepts(answer: str, question: str) -> None:
    assert check(answer, question, "en", CFG) is None


def test_guard_turkish() -> None:
    q = "Fransa'nın başkenti neresi?"
    assert check("Fransa'nın başkenti büyük bir şehirdir.", q, "tr", CFG) is None
    assert check("Başkent Paris'tir, 1789 yılında.", q, "tr", CFG) == "numbers"
    assert check("Cevap Kuzey Paris'tir.", q, "tr", CFG) == "names"
    assert check("Evet. Hayır.", q, "tr", CFG) == "contradiction"
    assert check("Ocak ayında.", "Ne zaman?", "tr", CFG) == "numbers"


def test_checks_are_configurable() -> None:
    answer = "It is 330 meters tall."
    q = "How tall is it?"
    assert check(answer, q, "en", GuardConfig.parse(400, "names")) is None
    assert check(answer, q, "en", GuardConfig.parse(400, "numbers,names")) == "numbers"
    assert check("Paris is nice, said Victor.", q, "en", GuardConfig.parse(400, "numbers")) is None
    with pytest.raises(ValueError):
        GuardConfig.parse(400, "bogus")


# ---------------------------------------------------------------- the service path


def test_accepted_local_answer_carries_the_offline_note() -> None:
    reply, llm = ask("I am not sure, but it is a big city.")
    assert reply.source == "llm" and reply.model is not None
    assert reply.model.provider_id == "local"
    assert reply.answer.endswith("(Offline answer, may be inaccurate.)")
    sent = llm.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user"] and Q in sent[1]["content"]
    assert "don't know" in sent[0]["content"]


def test_turkish_note() -> None:
    reply, _ = ask(
        "Fransa'nın başkenti güzel bir şehirdir.",
        question="Fransa'nın başkenti neresi?",
        locale="tr",
    )
    assert reply.answer.endswith("(Çevrimdışı yanıt, hatalı olabilir.)")


def test_rejected_local_answer_gives_the_fixed_sentence() -> None:
    reply, _ = ask("The Eiffel Tower is 330 meters tall.", question="How tall is the tower?")
    assert reply.source == "template" and "not available" in reply.answer


def test_local_failure_gives_the_fixed_sentence() -> None:
    reply, _ = ask(ProviderError("down", "network"))
    assert reply.source == "template" and "not available" in reply.answer


def test_feature_off_gives_the_fixed_sentence_without_a_local_call() -> None:
    reply, llm = ask("It is a city.", guard=None, flag=True, user=True)
    assert "not available" in reply.answer and llm.calls == []


def test_unavailable_cloud_falls_back_to_the_guarded_local_answer() -> None:
    for cloud, user in (
        (None, True),  # no key / no provider
        (Cloud(error=ProviderError("down", "network")), True),  # provider error
        (Cloud("Paris."), False),  # the user's switch is off
    ):
        reply, _ = ask("I do not know the answer.", cloud=cloud, flag=True, user=user)
        assert reply.model is not None and reply.model.provider_id == "local"
        assert "Offline answer" in reply.answer
        if cloud is not None and not user:
            assert not cloud.prompts


def test_cloud_answer_wins_when_allowed_and_has_no_note() -> None:
    reply, llm = ask("Local.", cloud=Cloud("Paris."), flag=True, user=True)
    assert reply.answer == "Paris." and llm.calls == []


def test_bike_questions_never_reach_the_guarded_local_path() -> None:
    llm = local("should not appear")
    reply = run_chat("How long was my last ride?", None, flag=False, local=llm, guard=CFG)
    assert "should not appear" not in reply.answer
    assert all(c["schema"] is not None or "general-knowledge" not in str(c) for c in llm.calls)


# ---------------------------------------------------------------- the eval set

EVAL = Path(__file__).parents[1] / "src/vehicle_server/chat/eval/general_questions.json"


def test_eval_set_shape_and_classification() -> None:
    data = json.loads(EVAL.read_text(encoding="utf-8"))
    for locale in ("en", "tr"):
        items = data[locale]
        assert len(items) >= 20
        assert len({i["id"] for i in items}) == len(items)
        for item in items:
            assert classify.is_general(item["question"], TOOL_NAMES, locale, knowledge_miss=True), (
                item
            )


def test_general_eval_closes_the_provider_in_the_loop_that_used_it() -> None:
    from vehicle_server.chat.eval import general

    loops: list[asyncio.AbstractEventLoop] = []

    class Fake:
        async def phrase(self, messages: Any, max_tokens: int = 0) -> str:
            loops.append(asyncio.get_running_loop())
            return "I do not know."

        async def aclose(self) -> None:
            loops.append(asyncio.get_running_loop())

    payload = general.run_sync(Fake(), CFG)  # type: ignore[arg-type]
    assert payload["items"] and len(loops) == len(payload["items"]) + 1
    assert all(loop is loops[0] for loop in loops)


def test_general_eval_measures_guard_only_and_counts_labels() -> None:
    import asyncio

    from vehicle_server.chat.eval import general

    class Fake:
        async def phrase(self, messages: list[dict[str, str]], max_tokens: int = 1) -> str:
            return "I don't know." if "France" in messages[1]["content"] else "It was 1999."

    payload = asyncio.run(general.run(Fake(), CFG))  # type: ignore[arg-type]
    en = payload["scores"]["en"]
    assert en["questions"] >= 20 and 0 < en["guard_passed"] < en["questions"]
    assert en["rejected_by"]["numbers"] > 0
    assert en["accepted_correct_rate"] is None  # nothing labelled: no correctness claimed
    for item in payload["items"]:
        if item["guard_reason"] is None:
            item["correct"] = True
    again = general.summarize(payload["items"])["en"]
    assert again["accepted_correct_rate"] == 1.0


# ------------------------------------------------ never a cloud call without the user switch

GENERAL = [
    ("What is the capital of France?", "en"),
    ("Who wrote the novel War and Peace?", "en"),
    ("Fransa'nın başkenti neresi?", "tr"),
    ("Gökyüzü neden mavidir?", "tr"),
]


class CountingCloud(Cloud):
    """Fails the test's assumption loudly: counts every provider call."""

    def __init__(self) -> None:
        super().__init__("Paris.")
        self.calls = 0

    async def choose_tool(self, *a, **k):  # type: ignore[no-untyped-def]
        self.calls += 1
        return await super().choose_tool(*a, **k)

    async def phrase(self, *a, **k):  # type: ignore[no-untyped-def]
        self.calls += 1
        return await super().phrase(*a, **k)


@pytest.mark.parametrize("question,locale", GENERAL)
@pytest.mark.parametrize("guard", [None, CFG])
def test_user_switch_off_never_calls_a_configured_cloud_provider(
    question: str, locale: str, guard: GuardConfig | None
) -> None:
    cloud = CountingCloud()
    llm = local("I do not know.")
    reply = run_chat(question, cloud, flag=True, user=False, local=llm, guard=guard, locale=locale)
    assert cloud.calls == 0 and not cloud.prompts
    if guard is None:
        assert reply.source == "template" and llm.calls == []
    else:
        assert reply.model is not None and reply.model.provider_id == "local"
        assert "Paris" not in reply.answer


@pytest.mark.parametrize("question,locale", GENERAL)
def test_master_flag_off_never_calls_a_configured_cloud_provider(
    question: str, locale: str
) -> None:
    cloud = CountingCloud()
    run_chat(question, cloud, flag=False, user=True, local=local("x"), guard=None, locale=locale)
    assert cloud.calls == 0


def test_bike_question_with_user_switch_off_still_uses_the_cloud_tool_choice() -> None:
    from .test_chat import SESSIONS, SUMMARY, FakeRunner

    cloud = CountingCloud()
    runner = FakeRunner({"get_ride_summary": SUMMARY, "list_sessions": SESSIONS})
    run_chat("zzz qqq xxx", cloud, flag=True, user=False, runner=runner, guard=CFG)
    assert cloud.calls > 0


@pytest.mark.parametrize(
    "message,locale",
    [
        ("help me please", "en"),
        ("Can you help me with something", "en"),
        ("hello there my friend", "en"),
        ("thanks a lot mate", "en"),
        ("zzz qqq xxx", "en"),
        ("I need some assistance now", "en"),
        ("bana yardımcı ol lütfen", "tr"),
        ("merhaba nasılsın bugün", "tr"),
        ("teşekkürler çok sağ ol", "tr"),
        ("bir şey lazım şimdi", "tr"),
        ("hello", "en"),
        ("selam", "tr"),
    ],
)
def test_vague_messages_are_bike_not_general(message: str, locale: str) -> None:
    assert not classify.is_general(message, TOOL_NAMES, locale, knowledge_miss=True)  # type: ignore[arg-type]


def test_vague_message_with_a_cloud_provider_still_uses_the_local_path() -> None:
    cloud = CountingCloud()
    for message, locale in (("help me please", "en"), ("bana yardımcı ol lütfen", "tr")):
        reply = run_chat(message, cloud, flag=True, user=True, locale=locale, guard=CFG)
        assert "not available" not in reply.answer and "Offline answer" not in reply.answer
    assert cloud.calls > 0  # the normal tool-choice flow ran, as before
