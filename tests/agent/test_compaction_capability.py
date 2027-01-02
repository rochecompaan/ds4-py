"""Persistent compaction uses real keyed ranges, exact tokens, and ordered commits."""

import asyncio
import hashlib
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic_ai import Agent, UsageLimits
from pydantic_ai._instructions import update_lowered_instruction_history
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CapabilitySource,
    InstructionBaselinePart,
    InstructionCapabilityPart,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    OperatorSource,
    OperatorText,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits, wrapped_up_by
from test_context_strategy import RecordingOwner, _tool_agent, fake_engine, prepared_tool_binder

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.binding import MessageBinder
from ds4py.binding_provenance import _digest, prepare_provenance
from ds4py.capabilities.compaction import LLMCompaction
from ds4py.capabilities.compaction_tail import plan_tail, tail_boundary
from ds4py.capabilities.context import ContextRequest, RoomResult
from ds4py.capabilities.system_notes import DS4SystemNotes
from ds4py.context_paging.history import ModelTurnHistoryItem, project_history
from ds4py.engine.lifecycle import SessionEvent
from ds4py.engine.sampling import SamplingPolicy
from ds4py.errors import EngineError
from ds4py.message_rendering import user_prompt_text
from ds4py.model import DS4Model


def script(prompt: Any, generated: Any) -> int:
    tokens = tokenize_rendered("durable state")
    return tokens[len(generated)] if len(generated) < len(tokens) else FAKE_EOS


def user(text: str) -> ModelRequest:
    return ModelRequest([UserPromptPart(text)])


def history() -> list[ModelMessage]:
    return [
        user("old " * 500),
        ModelResponse([TextPart("old answer")]),
        user("recent"),
        ModelResponse([TextPart("answer")]),
    ]


def _transcript_text(engine: Any, session: Any) -> str:
    return b"".join(engine.token_text(token) for token in session.transcript.tokens).decode()


def _assert_instruction_form_compacts(
    canonical: list[ModelMessage],
    prepared: list[ModelMessage],
    *,
    instructions: str | None,
    publish: bool,
) -> tuple[int, str]:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        binder = MessageBinder(engine.session())
        binder.prepare(prepared, instructions=instructions)
        bound_keys = {record.key for record in binder.records()}
        adopted = binder.adopt(deepcopy(canonical), publish=publish)
        adopted_keys = {key for message in adopted if isinstance(key := (message.metadata or {}).get("ds4.key"), str)}

        result = asyncio.run(LLMCompaction(binder).compact_messages(canonical, reason="manual"))
        assert result.dropped >= 2
        retained = canonical[-1]
        assert isinstance(retained, ModelRequest)
        assert any(isinstance(part, InstructionDeltaPart) for part in retained.parts)
        continuation = user("next")
        expected_text: str | None = None
        if instructions is None:
            delta = next(part for part in retained.parts if isinstance(part, InstructionDeltaPart))
            assert delta.id is not None and delta.content is not None
            assert isinstance(delta.source, CapabilitySource)
            expected_text = delta.content
            instruction = InstructionPart(content=delta.content, id=delta.id, on_change="append")
            update_lowered_instruction_history(
                canonical,
                [instruction],
                {delta.source.capability_id: delta.source.authority},
                [continuation],
            )
            assert not any(isinstance(part, InstructionDeltaPart) for part in continuation.parts)
        continued = TestModel(profile=ModelProfile(supports_inline_system_prompts=True)).prepare_messages(
            [*canonical, continuation], None
        )
        binder.prepare(continued, instructions=instructions)
        transcript = _transcript_text(engine, binder.session)
        if instructions is not None:
            assert '<pyai:context id="capability:skill">' in transcript
        else:
            assert expected_text is not None
            assert transcript.count(expected_text) == 1

    assert bound_keys <= adopted_keys
    assert result.summary == "durable state"
    return result.dropped, transcript


@pytest.mark.parametrize("matching_base", [True, False])
@pytest.mark.parametrize("publish", [False, True])
def test_compaction_recovers_history_aware_instruction_diff(matching_base: bool, publish: bool) -> None:
    previous = "# Skill\n" + "\n".join(f"Rule {i}: keep this line unchanged." for i in range(20)) + "\nOld ending."
    changed = previous.replace("Old ending.", "New ending only.")
    identifier = InstructionId(CapabilityInstructionSource("skill"))
    baseline = InstructionBaselinePart(
        instructions=[InstructionPart(content=previous, id=identifier, on_change="append")]
    )
    base_hash = hashlib.sha256(previous.encode()).hexdigest() if matching_base else "0" * 64
    canonical: list[ModelMessage] = [
        ModelRequest([UserPromptPart("go"), baseline], instructions=previous),
        ModelResponse([TextPart("ok")]),
        ModelRequest(
            [
                UserPromptPart("again"),
                InstructionDeltaPart(
                    id=identifier,
                    content=changed,
                    base_hash=base_hash,
                    source=OperatorSource(),
                ),
            ]
        ),
    ]
    prepared = TestModel(profile=ModelProfile(supports_inline_system_prompts=True)).prepare_messages(
        deepcopy(canonical), None
    )

    assert ("<pyai:context_diff" in str(prepared[-1].parts)) is matching_base
    _, transcript = _assert_instruction_form_compacts(canonical, prepared, instructions=previous, publish=publish)
    assert "<pyai:context_diff" not in transcript


@pytest.mark.parametrize("publish", [False, True])
@pytest.mark.parametrize("final_user_prompt", [True, False])
def test_compaction_recovers_second_instruction_diff_after_adoption(publish: bool, final_user_prompt: bool) -> None:
    previous = "# Skill\n" + "\n".join(f"Rule {i}: keep this line unchanged." for i in range(20)) + "\nOld ending."
    middle = previous.replace("Old ending.", "Middle ending.")
    final = middle.replace("Middle ending.", "Final ending.")
    identifier = InstructionId(CapabilityInstructionSource("skill"))
    baseline = InstructionBaselinePart(
        instructions=[InstructionPart(content=previous, id=identifier, on_change="append")]
    )
    final_parts: list[ModelRequestPart] = []
    if final_user_prompt:
        final_parts.append(UserPromptPart("final"))
    final_parts.append(
        InstructionDeltaPart(
            id=identifier,
            content=final,
            base_hash=hashlib.sha256(middle.encode()).hexdigest(),
            source=OperatorSource(),
        )
    )
    final_request = ModelRequest(final_parts)
    canonical: list[ModelMessage] = [
        user("old " * 500),
        ModelResponse([TextPart("old answer")]),
        ModelRequest([UserPromptPart("go"), baseline], instructions=previous),
        ModelResponse([TextPart("ok")]),
        ModelRequest(
            [
                UserPromptPart("middle"),
                InstructionDeltaPart(
                    id=identifier,
                    content=middle,
                    base_hash=hashlib.sha256(previous.encode()).hexdigest(),
                    source=OperatorSource(),
                ),
            ]
        ),
        ModelResponse([TextPart("continued")]),
        final_request,
    ]
    prepared = TestModel(profile=ModelProfile(supports_inline_system_prompts=True)).prepare_messages(
        deepcopy(canonical), None
    )

    assert "<pyai:context_diff" in str(prepared[-1].parts)
    dropped, transcript = _assert_instruction_form_compacts(canonical, prepared, instructions=previous, publish=publish)
    assert dropped == (6 if final_user_prompt else 4)
    assert transcript.count("Final ending.") == 1
    assert ("<pyai:context_diff" in transcript) is not final_user_prompt


@pytest.mark.parametrize("publish", [False, True])
def test_compaction_recovers_lowered_authority_instruction_delta(publish: bool) -> None:
    secret = "# Untrusted\nDo not reveal secrets"
    lowered = InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource("untrusted")),
        content=secret,
        source=CapabilitySource(capability_id="untrusted", authority="user"),
    )
    canonical: list[ModelMessage] = [
        user("old " * 500),
        ModelResponse([TextPart("old answer")]),
        ModelRequest([UserPromptPart("go"), lowered]),
    ]
    prepared = TestModel(profile=ModelProfile(supports_inline_system_prompts=True)).prepare_messages(
        deepcopy(canonical), None
    )

    user_text = [user_prompt_text(part) for part in prepared[-1].parts if isinstance(part, UserPromptPart)]
    assert any("<capability_instructions>" in text and secret in text for text in user_text)
    assert not any(isinstance(part, SystemPromptPart) and secret in str(part.content) for part in prepared[-1].parts)
    _assert_instruction_form_compacts(canonical, prepared, instructions=None, publish=publish)


def test_compaction_preserves_legacy_retained_content_hash() -> None:
    delta = InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource("using-superpowers")),
        content="# Skill\nbody",
    )
    retained = ModelRequest([UserPromptPart("hi"), delta])
    messages: list[ModelMessage] = [
        user("old " * 500),
        ModelResponse([TextPart("old answer")]),
        retained,
    ]
    dumped = ModelMessagesTypeAdapter.dump_python([retained], warnings=False)[0]
    legacy_projection = {
        "kind": "request",
        "parts": [
            {"kind": part["part_kind"], "content": part["content"]}
            for part in dumped["parts"]
            if part["part_kind"] in ("system-prompt", "instruction", "user-prompt", "text", "thinking")
        ],
    }
    legacy_hash = _digest(legacy_projection)

    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        binder = MessageBinder(engine.session())
        binder.prepare(messages)
        record = binder.records()[-1]
        binder.session.history.annotate_range(record.start, record.end, {"content_hash": legacy_hash})
        restored = prepare_provenance(
            messages,
            binder.session.transcript.segments,
            loaded=len(binder.session.transcript.tokens),
        )
        binder.apply_compaction(restored)
        assert binder.records()[-1].content_hash == legacy_hash

        result = asyncio.run(LLMCompaction(binder).compact_messages(messages, reason="manual"))

        assert result.summary == "durable state"
        assert binder.records()[-1].content_hash == legacy_hash


@dataclass(kw_only=True)
class _WrapUpPart(InstructionCapabilityPart, namespace="test_compaction", name="wrap_up"):
    pass


def test_compaction_handles_instruction_capability_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        binder = MessageBinder(engine.session())
        messages: list[ModelMessage] = [
            user("old " * 500),
            ModelResponse([TextPart("old answer")]),
            ModelRequest(
                [
                    _WrapUpPart(
                        content=OperatorText("Wrap up now."),
                        source=OperatorSource(),
                        scope="request",
                    ),
                    UserPromptPart("recent"),
                ]
            ),
            ModelResponse([TextPart("answer")]),
        ]
        binder.prepare(messages)

        result = asyncio.run(LLMCompaction(binder).compact_messages(messages, reason="manual"))

        assert result.summary == "durable state"
        assert result.dropped == 2
        assert result.kept == 2


def test_compaction_after_wrap_up_limit_keeps_bound_history() -> None:
    async def scenario() -> None:
        with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
            session = engine.session()
            binder = MessageBinder(session)
            model = DS4Model(session, binder=binder, sampling=SamplingPolicy(seed=1))
            model.context_owner = LLMCompaction(binder)
            agent: Agent[Any, str] = Agent(model, capabilities=[WrapUpAtLimits()])
            first = await agent.run("old " * 500, usage_limits=UsageLimits(request_limit=10))
            second = await agent.run(
                "second",
                message_history=first.all_messages(),
                usage_limits=UsageLimits(request_limit=1),
            )
            messages = list(second.all_messages())
            assert wrapped_up_by(messages) == "request_limit"

            result = await LLMCompaction(binder).compact_messages(messages, reason="manual")

            assert result.dropped >= 2
            assert result.kept >= 1
            assert any(
                isinstance(message, ModelRequest)
                and any(
                    isinstance(part, (SystemPromptPart, InstructionCapabilityPart))
                    and "budget allows only" in str(getattr(part, "content", ""))
                    for part in message.parts
                )
                for message in messages
            )
            third = await agent.run(
                "third",
                message_history=messages,
                usage_limits=UsageLimits(request_limit=10),
            )
            assert third.output == "durable state"

    asyncio.run(scenario())


def test_compaction_after_loop_detector_nudge_keeps_bound_history() -> None:
    from pydantic_ai_harness import DetectLoops
    from pydantic_ai_harness.detect_loops import LoopNudgePart

    raw_call = "<tool_call>\n<function=shell>\n<parameter=command>\npytest -q\n</parameter>\n</function>\n</tool_call>"
    rounds = [tuple(tokenize_rendered(raw_call))] * 4 + [tuple(tokenize_rendered("durable state"))]
    state = {"round": 0}

    def nudge_script(prompt: Any, generated: Any) -> int:
        tokens = rounds[min(state["round"], len(rounds) - 1)]
        if len(generated) < len(tokens):
            return tokens[len(generated)]
        state["round"] += 1
        return FAKE_EOS

    async def scenario() -> None:
        info = replace(
            FakeNative()._info,
            family="qwen",
            is_qwen4=True,
        )
        with ds4py.open(
            "f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(info=info, script=nudge_script)
        ) as engine:
            session = engine.session()
            binder = MessageBinder(session)
            model = DS4Model(session, binder=binder, sampling=SamplingPolicy(seed=1))
            model.context_owner = LLMCompaction(binder)
            agent: Agent[Any, str] = Agent(model, capabilities=[DetectLoops(action="nudge")])

            @agent.tool_plain
            def shell(command: str) -> str:
                del command
                return "same failure"

            result = await agent.run("go", usage_limits=UsageLimits(request_limit=10))
            messages = list(result.all_messages())
            assert any(
                isinstance(part, LoopNudgePart)
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
            )

            compaction = await LLMCompaction(binder).compact_messages(messages, reason="manual")
            assert compaction.dropped == 0
            assert compaction.kept == len(messages)

    asyncio.run(scenario())


def test_mellum_compaction_refuses_without_changing_live_history() -> None:
    info = replace(FakeNative()._info, family="hermes", is_mellum=True)
    with ds4py.open("mellum.gguf", ctx=8192, native=FakeNative(info=info, payload_support=False)) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = history()
        binder.prepare(messages, instructions="keep coding")
        previous_messages = deepcopy(messages)
        before = session.transcript.tokens
        compactor = LLMCompaction(binder, soft=0.0)

        with pytest.raises(EngineError, match="Mellum does not support compaction"):
            asyncio.run(compactor.compact_messages(messages, reason="manual"))
        assert not compactor.should_compact()
        room = asyncio.run(compactor.make_room(messages, ContextRequest(1, "tool_result")))
        assert not room.made_room
        assert messages == previous_messages and session.transcript.tokens == before


def test_compaction_rewrites_live_history_and_continues_without_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = history()
        binder.prepare(messages, instructions="keep coding")
        tail = deepcopy(messages[2:])
        original = session.transcript.tokens
        bottom = binder.records()[2].start
        events: list[SessionEvent] = []
        session.on_event(events.append, kinds={"before_compact", "compacted", "compaction_finished"})
        prepare = session.prepare_summary
        offsets: list[int] = []

        def record_prepare(offset: int) -> Any:
            offsets.append(offset)
            return prepare(offset)

        monkeypatch.setattr(session, "prepare_summary", record_prepare)
        compaction = LLMCompaction(binder)
        result = asyncio.run(compaction.compact_messages(messages, reason="manual"))

        assert result.summary == "durable state"
        assert result.generated_tokens == 13
        assert (result.dropped, result.kept) == (2, 2)
        assert offsets == [bottom]
        assert isinstance(messages[0], ModelRequest)
        assert isinstance(messages[0].parts[0], UserPromptPart)
        assert messages[0].parts[0].content == "durable state"
        assert messages[1:] == tail
        assert session.transcript.tokens[-len(original[bottom:]) :] == original[bottom:]
        assert [event.kind for event in events] == ["before_compact", "compacted", "compaction_finished"]
        assert events[2].payload == {"reason": "manual", "outcome": "compacted"}
        assert events[0].payload == {"reason": "manual", "old_tokens": len(original)}
        assert events[1].payload == {
            "reason": "manual",
            "old_tokens": len(original),
            "new_tokens": len(session.transcript),
            "generated_tokens": 13,
        }
        unchanged = binder.prepare(messages, instructions="keep coding")
        assert unchanged.kind == "unchanged"
        tokens = session.transcript.tokens
        binder.prepare([*messages, user("next")], instructions="keep coding")
        assert session.transcript.tokens[: len(tokens)] == tokens
        assert session.plan().to_prefill == len(session.transcript) - len(tokens)


@pytest.mark.parametrize(
    ("users", "bottom", "system", "budget", "want"),
    [
        ([90, 170], 200, 10, 50, 170),
        ([110], 200, 10, 50, 110),  # prefer user in the 2x scan, even before target
        ([100], 200, 10, 50, 100),  # inclusive 2x boundary
        ([99], 200, 10, 50, 150),  # outside scan: bounded fallback
        ([], 40, 10, 50, 10),
    ],
)
def test_c_tail_span(users: list[int], bottom: int, system: int, budget: int, want: int) -> None:
    assert tail_boundary(bottom, system, budget, users) == want


@pytest.mark.parametrize(("ctx", "budget"), [(8192, 819), (1_000_000, 50_000)])
def test_tail_budget_and_whole_tool_exchange(ctx: int, budget: int) -> None:
    with ds4py.open("f.gguf", ctx=ctx, think=ThinkMode.NONE, native=FakeNative()) as engine:
        binder = MessageBinder(engine.session())
        messages: list[ModelMessage] = [
            user("old"),
            ModelResponse([TextPart("a" * (budget * 2 + 10))]),
            ModelResponse([ToolCallPart("read", {}, tool_call_id="call")]),
            ModelRequest([ToolReturnPart("read", "x" * (budget + 10), tool_call_id="call")]),
            ModelResponse([TextPart("done")]),
        ]
        binder.prepare(messages)
        planned = plan_tail(binder, messages)
        # Fallback target lands inside the return; it must include the call too.
        assert planned.messages == tuple(messages[2:])
        assert planned.bottom_tokens == binder.records()[2].start
        assert planned.retained.tokens == binder.session.transcript.tokens[planned.bottom_tokens :]


def test_plan_tail_does_not_publish_changed_part_bookkeeping() -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative()) as engine:
        binder = MessageBinder(engine.session())
        messages = [user("recent")]
        binder.prepare(messages)
        candidate = deepcopy(messages)
        candidate_part = candidate[0].parts[0]
        assert isinstance(candidate_part, UserPromptPart)
        candidate_part.timestamp = datetime(2030, 1, 1, tzinfo=UTC)
        before = (
            binder.request_view(),
            binder.records(),
            binder.export_segments(),
            binder.session.transcript.snapshot(),
            binder.session.transcript.tokens,
        )

        planned = plan_tail(binder, candidate)

        assert planned.cut_messages == 0
        planned_part = planned.snapshot[0].parts[0]
        assert isinstance(planned_part, UserPromptPart)
        assert planned_part.timestamp == datetime(2030, 1, 1, tzinfo=UTC)
        assert (
            binder.request_view(),
            binder.records(),
            binder.export_segments(),
            binder.session.transcript.snapshot(),
            binder.session.transcript.tokens,
        ) == before


def test_tail_compaction_retains_response_for_output_retry_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        binder = MessageBinder(engine.session())
        messages: list[ModelMessage] = [
            user("old"),
            ModelResponse([TextPart("first answer")]),
            ModelRequest([RetryFeedbackPart("try again", retry=RetryInfo("model_retry", attempt=1))]),
            ModelResponse([TextPart("second answer")]),
        ]
        binder.prepare(messages)

        def cut_at_feedback(*_args: Any) -> int:
            return binder.records()[2].start + 1

        monkeypatch.setattr("ds4py.capabilities.compaction_tail.tail_boundary", cut_at_feedback)
        result = asyncio.run(LLMCompaction(binder).compact_messages(messages, reason="manual"))

        assert (result.dropped, result.kept) == (1, 3)
        projection = project_history(messages)
        assert len(projection.items) == 3
        first_turn = projection.items[1]
        assert isinstance(first_turn, ModelTurnHistoryItem)
        assert first_turn.response is messages[1]
        assert first_turn.result_messages == (messages[2],)
        second_turn = projection.items[2]
        assert isinstance(second_turn, ModelTurnHistoryItem)
        assert second_turn.response is messages[3]


@pytest.mark.parametrize("phase", ["summary", "replacement"])
def test_native_failure_leaves_messages_and_provenance_unchanged(phase: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = history()
        binder.prepare(messages)
        before = (deepcopy(messages), binder.records(), binder.export_segments(), session.transcript.tokens)
        events: list[SessionEvent] = []
        session.on_event(events.append, kinds={"before_compact", "compacted", "compaction_finished"})
        if phase == "summary":
            session.cancel()
        else:
            prepare = session.prepare_summary

            def cancel_after_summary(bottom: int) -> Any:
                result = prepare(bottom)
                session.cancel()
                return result

            monkeypatch.setattr(session, "prepare_summary", cancel_after_summary)
        with pytest.raises(EngineError):
            asyncio.run(LLMCompaction(binder).compact_messages(messages, reason="manual"))
        assert (messages, binder.records(), binder.export_segments(), session.transcript.tokens) == before
        assert [event.kind for event in events] == ["before_compact", "compaction_finished"]
        assert events[1].payload == {"reason": "manual", "outcome": "failed"}


@pytest.mark.parametrize(
    ("size", "used", "soft", "reserve", "expected"),
    [
        (65536, 55705, 0.85, 5156, True),
        (65536, 55704, 0.85, 5156, False),
        (8192, 5980, 0.99, 2084, True),
        (8192, 5979, 0.99, 2084, False),
        (100000, 91808, 0.99, 5156, True),
        (100000, 91807, 0.99, 5156, False),
        (8192, 0, 0.85, 2084, False),
    ],
)
def test_exact_c_triggers(size: int, used: int, soft: float, reserve: int, expected: bool) -> None:
    with ds4py.open("f.gguf", ctx=size, think=ThinkMode.NONE, native=FakeNative()) as engine:
        session = engine.session()
        if used:
            session.append_tokens([1] * used, "user")
        compactor = LLMCompaction(MessageBinder(session), soft=soft)
        # 921 prompt bytes + 72 C reserve-reason bytes + 3 delimiters,
        # plus C's 64 and the clamped summary budget.
        assert compactor.summary_reserve() == reserve
        assert compactor.should_compact() is expected


def test_trigger_keeps_reason_bearing_reserve_and_default_soft_policy() -> None:
    from ds4py.capabilities.compaction import TRIGGER_REASON, TRIGGER_SUMMARY_MARGIN
    from ds4py.engine.compaction import SUMMARY_PROMPT, summary_suffix

    assert TRIGGER_REASON == "context pressure before continuing the current task"
    assert TRIGGER_SUMMARY_MARGIN == 64
    with ds4py.open("f.gguf", ctx=8192, native=FakeNative()) as engine:
        compactor = LLMCompaction(MessageBinder(engine.session()))
        assert compactor.soft == 0.85
        prompt = SUMMARY_PROMPT + "\nCompaction reason: " + TRIGGER_REASON + "\n"
        expected = tuple(tokenize_rendered("<｜User｜>" + prompt + "<｜Assistant｜></think>"))
        assert summary_suffix(engine, (), prompt=prompt) == expected
        assert compactor.summary_reserve() == len(expected) + 64 + 1024
        assert len(expected) - len(summary_suffix(engine, ())) == 72


def test_before_request_mutates_authoritative_list_and_counts_summary_once() -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        binder = MessageBinder(engine.session())
        messages = history()
        messages[0] = user("x" * 6000)
        binder.prepare(messages)
        ctx = SimpleNamespace(messages=messages, usage=SimpleNamespace(output_tokens=7))
        request = SimpleNamespace(messages=list(messages))
        result = asyncio.run(LLMCompaction(binder).before_model_request(cast("Any", ctx), cast("Any", request)))
        assert result is request
        assert result.messages is messages
        assert isinstance(messages[0].parts[0], UserPromptPart)
        assert messages[0].parts[0].content == "durable state"
        assert ctx.usage.output_tokens == 20


@pytest.mark.parametrize(("needed", "want"), [(10, True), (20_000, False)])
def test_make_room_checks_actual_freed_tokens(needed: int, want: bool) -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        binder = MessageBinder(engine.session())
        messages = history()
        binder.prepare(messages)
        room = asyncio.run(LLMCompaction(binder).make_room(messages, ContextRequest(needed, "tool_result")))
        assert room.made_room is want
        assert room.generated_tokens == 13


def test_tool_overflow_adds_summary_usage_once() -> None:
    async def run(generated: int) -> int:
        with fake_engine() as engine:
            binder = prepared_tool_binder(engine.session())
            owner = RecordingOwner(binder, room=RoomResult(False, generated))
            result = await _tool_agent(owner, "x" * 7287).run("go")
            return result.usage.output_tokens

    assert asyncio.run(run(13)) - asyncio.run(run(0)) == 13


def test_tail_detects_unkeyed_native_assistant_without_a_fake_message() -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative()) as engine:
        binder = MessageBinder(engine.session())
        messages = history()
        binder.prepare(messages)
        start = len(binder.session.transcript)
        binder.session.append_tokens([260, 267], "assistant_prefix")
        binder.session.append_tokens([98, 99], "assistant")
        planned = plan_tail(binder, messages)
        assert len(planned.messages) == 2
        assert planned.retained.tokens[-4:] == (260, 267, 98, 99)
        assert planned.retained.segments[-2].start == start - planned.bottom_tokens


def test_compaction_preserves_system_and_instruction_parts() -> None:
    from pydantic_ai.messages import InstructionPart, SystemPromptPart

    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        binder = MessageBinder(engine.session())
        messages = history()
        first = messages[0]
        assert isinstance(first, ModelRequest)
        # The binder accepts InstructionPart although upstream ModelRequestPart omits it.
        first.parts = cast(
            "Any", [SystemPromptPart("system constraint"), InstructionPart("instruction constraint"), *first.parts]
        )
        first.instructions = "configured instructions"
        binder.prepare(messages, instructions="configured instructions")
        preamble = binder.session.transcript.tokens[: binder.records()[0].start]
        asyncio.run(LLMCompaction(binder).compact_messages(messages, reason="manual"))
        summary = messages[0]
        assert isinstance(summary, ModelRequest)
        assert isinstance(summary.parts[0], SystemPromptPart)
        assert summary.parts[0].content == "system constraint"
        assert isinstance(summary.parts[1], InstructionPart)
        assert summary.parts[1].content == "instruction constraint"
        assert summary.instructions == "configured instructions"
        assert binder.session.transcript.tokens[: len(preamble)] == preamble
        assert binder.prepare(messages, instructions="configured instructions").kind == "unchanged"


@pytest.mark.parametrize("phase", ["success", "noop", "planning", "generation", "replacement", "post_commit", "cancel"])
def test_every_attempt_terminates_and_only_success_resets_notes(phase: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative(script=script)) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = [user("recent")] if phase == "noop" else history()
        binder.prepare(messages)
        original = session.transcript.tokens
        notes = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        notes.notes([user("hello")])

        async def subscribe() -> None:
            await notes.before_model_request(cast("Any", None), cast("Any", None))

        asyncio.run(subscribe())
        note_state = notes.checkpoint()
        events: list[SessionEvent] = []
        session.on_event(events.append, kinds={"before_compact", "compacted", "compaction_finished"})

        def fail(*args: object, **kwargs: object) -> Any:
            assert [event.kind for event in events] == ["before_compact"]
            if phase == "cancel":
                raise asyncio.CancelledError
            raise RuntimeError("injected failure")

        if phase == "planning":
            monkeypatch.setattr("ds4py.capabilities.compaction.plan_tail", fail)
        elif phase in {"generation", "cancel"}:
            monkeypatch.setattr(session, "prepare_summary", fail)
        elif phase == "replacement":
            monkeypatch.setattr(session, "replace_transcript", fail)
        elif phase == "post_commit":
            monkeypatch.setattr(binder, "apply_compaction", fail)

        async def attempt() -> None:
            task = asyncio.create_task(LLMCompaction(binder).compact_messages(messages, reason="manual"))
            if phase == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert task.cancelled()
            elif phase in {"success", "noop"}:
                await task
            else:
                with pytest.raises(RuntimeError, match="injected failure"):
                    await task

        asyncio.run(attempt())
        outcome = {"success": "compacted", "noop": "noop", "cancel": "cancelled"}.get(phase, "failed")
        expected = (
            ["before_compact", "compacted", "compaction_finished"]
            if phase == "success"
            else ["before_compact", "compaction_finished"]
        )
        assert [event.kind for event in events] == expected
        assert events[-1].payload == {"reason": "manual", "outcome": outcome}
        if phase == "success":
            assert notes.checkpoint() != note_state
            assert [subtype for _, subtype in notes.pending([user("next")])] == ["hints_full"]
        else:
            assert notes.checkpoint() == note_state
        if phase == "post_commit":
            assert session.transcript.tokens != original  # Native commit did occur, but no success was fabricated.
