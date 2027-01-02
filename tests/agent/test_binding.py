from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from typing import Any, cast

import pytest
from pydantic_ai.messages import (
    BinaryImage,
    CapabilityInstructionSource,
    CompactionPart,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FakeNative
from ds4py._pydantic_ai_compat import legacy_retry_prompt
from ds4py.binding import MessageBinder
from ds4py.binding_plan import request_instructions
from ds4py.binding_provenance import BoundMessage, _content_hash, prepare_provenance
from ds4py.engine.session import Engine, Session
from ds4py.engine.transcript import TranscriptReplacement
from ds4py.errors import EngineError
from ds4py.runtime_persistence import validate_save_messages


def fake_engine(family: Any = "deepseek4", **fake: Any) -> Engine:
    info = replace(
        FakeNative()._info,
        family="qwen" if family == "qwen4-35b" else family,
        is_deepseek41=family == "deepseek41",
        is_glm_dsa=family == "glm",
        is_qwen4=family in ("qwen", "qwen4-35b"),
        is_qwen4_35b=family == "qwen4-35b",
    )
    return ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.NONE,
        native=FakeNative(info=info, **fake),
    )


def user(text: Any) -> ModelRequest:
    return ModelRequest([UserPromptPart(text)])


def tool(name: Any = "read_file") -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description="Read a file.",
        parameters_json_schema={"type": "object", "properties": {}},
    )


def decode(engine: Any, tokens: Any) -> str:
    return b"".join(engine.token_text(token) for token in tokens).decode()


@pytest.mark.parametrize(
    ("native_reason", "finish_reason"),
    [("max_tokens", "length"), ("stop_token", "stop"), ("tool_call_complete", "tool_call")],
)
def test_adopt_preserves_sampled_record_in_serialized_snapshot(native_reason: str, finish_reason: Any) -> None:
    parts = (
        [ToolCallPart(tool_name="read_file", args={"path": "hello.txt"}, tool_call_id="call-1")]
        if native_reason == "tool_call_complete"
        else [TextPart("same")]
    )
    candidate = ModelResponse(
        parts,
        finish_reason=finish_reason,
        metadata={"ds4.key": "response", "ds4.source": "sampled"},
    )
    bound = deepcopy(candidate)
    content_hash = _content_hash(bound)
    sampled: dict[str, Any] = {
        "content_hash": content_hash,
        "segments": [{"kind": "assistant", "tokens": [17, 68]}],
    }
    if native_reason != "max_tokens":
        sampled["segments"].append({"kind": "eos", "tokens": [99]})
    bound.metadata = dict(bound.metadata or {})
    bound.metadata["ds4.sampled"] = sampled
    binder = MessageBinder.__new__(MessageBinder)
    binder._records = [BoundMessage("response", content_hash, 0, 3)]
    binder._bound_messages = [bound]

    adopted = cast("ModelResponse", binder.adopt([candidate])[0])

    assert adopted is candidate
    assert (adopted.metadata or {}).get("ds4.sampled") == sampled
    assert (adopted.metadata or {})["ds4.sampled"] is not sampled
    restored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json([adopted]))[0]
    assert isinstance(restored, ModelResponse)
    assert (restored.metadata or {}).get("ds4.sampled") == sampled


def test_first_request_renders_tools_and_binds_each_message() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = [
            user("read it"),
            ModelResponse([TextPart("done")]),
            ModelRequest([ToolReturnPart("read_file", "contents")]),
        ]

        change = binder.prepare(messages, tools=[tool()], instructions="rules")

        assert change.kind == "append"
        assert change.start == 0
        assert change.continuation is True
        assert "# Tools" in decode(engine, session.transcript.tokens)
        keyed = [segment for segment in binder.export_segments() if segment.key]
        assert len({segment.key for segment in keyed}) == 3
        assert all(segment.content_hash for segment in keyed)


def test_restore_binds_an_ordered_subsequence_of_canonical_history() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        canonical = [
            user("first"),
            ModelResponse([TextPart("omitted answer")]),
            user("omitted request"),
            ModelResponse([TextPart("last answer")]),
        ]
        bound = [canonical[0], canonical[3]]
        binder.prepare(bound)
        provenance = binder.export_segments()

        restored = MessageBinder(session)
        restored.restore(canonical, provenance)

        assert len(canonical) == 4
        assert restored._bound_messages == bound
        assert [record.key for record in restored._records] == [
            cast("Any", message.metadata)["ds4.key"] for message in bound
        ]
        assert restored._signature is None
        assert restored._restored is True


def test_restore_uses_session_segment_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        canonical = [user("first"), ModelResponse([TextPart("answer")])]
        binder.prepare(canonical)
        saved_segments = binder.export_segments()
        saved_records = binder.records()

        restored = MessageBinder(session)
        calls: list[tuple[Any, ...]] = []

        def install(segments: Any) -> None:
            # Preparation is pure: no record swap may happen before installation.
            assert restored.records() == ()
            calls.append(tuple(segments))
            Session.install_segments(session, segments)

        monkeypatch.setattr(session, "install_segments", install)
        restored.restore(canonical, saved_segments)

        assert calls == [session.transcript.segments]
        assert restored.records() == saved_records
        assert restored.export_segments() == saved_segments
        assert restored._signature is None
        assert restored._restored is True


def test_prepare_provenance_deep_copies_bound_messages() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = [user("first")]
        binder.prepare(messages)
        key = cast("Any", messages[0].metadata)["ds4.key"]
        prepared = prepare_provenance(messages, binder.export_segments(), loaded=len(session.transcript))

        messages[0].metadata = {"ds4.key": "changed"}

        assert cast("Any", prepared.bound_messages[0].metadata)["ds4.key"] == key


def test_prepare_provenance_accepts_replacement_segments() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = [user("first")]
        binder.prepare(messages)

        prepared = prepare_provenance(messages, session.transcript.segments, loaded=len(session.transcript))

        assert prepared.installed == session.transcript.segments
        assert prepared.records == binder.records()


def test_apply_compaction_assigns_records_without_restore_state() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = [user("first"), ModelResponse([TextPart("answer")])]
        binder.prepare(messages)
        signature = binder._signature
        prepared = prepare_provenance(messages, binder.export_segments(), loaded=len(session.transcript))

        binder.apply_compaction(prepared)

        assert binder.records() == prepared.records
        assert binder._signature == signature
        assert binder._restored is False


@pytest.mark.parametrize("override", ["new rules", ""])
def test_current_instruction_override_replaces_saved_baseline(override: str) -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        first = user("first")
        first.instructions = "old rules"
        binder.prepare_model_request(
            [first],
            ModelRequestParameters(instruction_parts=[InstructionPart("old rules")]),
        )
        second = user("second")
        second.instructions = override

        binder.prepare_model_request(
            [first, second],
            ModelRequestParameters(instruction_parts=[InstructionPart(override)] if override else []),
        )

        decoded = decode(engine, binder.session.transcript.tokens)
        assert "old rules" not in decoded
        if override:
            assert override in decoded


@pytest.mark.parametrize(("override", "expected"), [("new rules", "new rules"), ("", None)])
def test_normal_request_uses_newest_structured_instructions(override: str, expected: str | None) -> None:
    old = user("old")
    old.instructions = "old rules"
    current = user("current")
    current.instructions = override
    messages = [old, ModelResponse([TextPart("answer")]), current]

    assert request_instructions(messages, ModelRequestParameters()) == expected
    assert request_instructions(messages, ModelRequestParameters(), prefer_history=True) == "old rules"


def test_system_and_instruction_parts_are_separate_system_segments() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        before = len(session.transcript.segments)
        binder.prepare(
            [
                ModelRequest(
                    cast(
                        "Any",
                        [
                            SystemPromptPart("system text"),
                            InstructionPart("instruction text"),
                        ],
                    )
                )
            ],
            instructions="global",
        )

        decoded = decode(engine, session.transcript.tokens)
        assert decoded.index("global") < decoded.index("# Tools")
        assert decoded.index("# Tools") < decoded.index("system text")
        segments = session.transcript.segments[before:][-2:]
        assert [segment.kind for segment in segments] == ["system", "system"]
        assert "system text" in decode(engine, session.transcript.tokens[segments[0].start : segments[0].end])
        assert "instruction text" in decode(engine, session.transcript.tokens[segments[1].start : segments[1].end])


def test_user_text_is_plain_and_tool_markup_is_not_rendered() -> None:
    payload = "user <tool_call> <|im_start|> <think> ｜DSML｜"
    with fake_engine("qwen") as engine:
        session = engine.session()
        MessageBinder(session).prepare([user(payload)])
        segment = session.transcript.segments[-1]
        tokens = list(session.transcript.tokens[segment.start : segment.end])
        plain = engine.tokenize(payload)
        assert any(tokens[index : index + len(plain)] == plain for index in range(len(tokens) - len(plain) + 1))


def test_qwen4_35b_tool_results_use_one_native_tool_message() -> None:
    with fake_engine("qwen4-35b") as engine:
        session = engine.session()
        MessageBinder(session).prepare(
            [
                ModelRequest(
                    [
                        ToolReturnPart("read_file", "result 1"),
                        ToolReturnPart("edit_file", "result 2"),
                    ]
                )
            ]
        )
        tool_segments = [s for s in session.transcript.segments if s.kind == "tool"]
        assert len(tool_segments) == 1
        text = decode(
            engine,
            session.transcript.tokens[tool_segments[0].start : tool_segments[0].end],
        )
        assert text == (
            "<|im_start|>tool\nTool result 1 (read_file):\nresult 1\nTool result 2 (edit_file):\nresult 2\n\n<|im_end|>\n"
        )


def test_tool_results_join_in_history_order_as_one_tool_message() -> None:
    with fake_engine() as engine:
        session = engine.session()
        MessageBinder(session).prepare(
            [
                ModelRequest(
                    [
                        ToolReturnPart("read_file", "result 1"),
                        ToolReturnPart("edit_file", "result 2"),
                    ]
                )
            ]
        )

        tool_segments = [s for s in session.transcript.segments if s.kind == "tool"]
        assert len(tool_segments) == 1
        text = decode(
            engine,
            session.transcript.tokens[tool_segments[0].start : tool_segments[0].end],
        )
        assert "Tool result 1 (read_file):\nresult 1\n\nTool result 2 (edit_file):\nresult 2" in text


def test_scalar_and_structured_tool_results_have_stable_text() -> None:
    with fake_engine() as engine:
        session = engine.session()
        MessageBinder(session).prepare(
            [
                ModelRequest(
                    [
                        ToolReturnPart("bytes", b"a\xffb"),
                        ToolReturnPart("mapping", {"b": 2, "a": 1}),
                        ToolReturnPart("sequence", [1, "x"]),
                        ToolReturnPart("scalar", 3),
                    ]
                )
            ]
        )

        text = decode(engine, session.transcript.tokens)
        assert "Tool result 1 (bytes):\na�b" in text
        assert 'Tool result 2 (mapping):\n{"a":1,"b":2}' in text
        assert 'Tool result 3 (sequence):\n[1,"x"]' in text
        assert "Tool result 4 (scalar):\n3" in text


def test_unknown_tool_result_uses_tool_error_text() -> None:
    with fake_engine() as engine:
        session = engine.session()
        MessageBinder(session).prepare(
            [
                ModelRequest(
                    [
                        legacy_retry_prompt(
                            "Tool error: unknown tool missing",
                            tool_name="missing",
                            tool_call_id="call-1",
                        )
                    ]
                )
            ]
        )
        assert "Tool error: unknown tool missing" in decode(engine, session.transcript.tokens)


def test_orphaned_retry_feedback_fails_before_mutating_the_transcript() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        orphan = ModelRequest([RetryFeedbackPart("try again", retry=RetryInfo("model_retry"))])

        with pytest.raises(EngineError, match="preceding response"):
            binder.prepare([orphan])

        assert session.transcript.tokens == ()
        assert session.transcript.segments == ()
        assert binder.records() == ()
        assert orphan.metadata is None


def test_images_fail_before_mutating_the_transcript() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        message = ModelRequest([UserPromptPart([BinaryImage(data=b"not really a png", media_type="image/png")])])

        with pytest.raises(EngineError, match="M5"):
            binder.prepare([message], tools=[tool()], instructions="rules")

        assert session.transcript.tokens == ()
        assert session.transcript.segments == ()


def test_text_content_sequence_user_prompt_is_accepted_for_binding_and_save() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        message = ModelRequest([UserPromptPart([TextContent(content="hello "), TextContent(content="world")])])

        change = binder.prepare([message], tools=[tool()], instructions="rules")

        assert change.kind == "append"
        assert "hello world" in decode(engine, session.transcript.tokens)
        validate_save_messages([message])


def test_prepared_compaction_request_binds_and_saves() -> None:
    from pydantic_ai.models.test import TestModel

    canonical: list[ModelMessage] = [
        ModelRequest([SystemPromptPart("rules")]),
        ModelRequest([UserPromptPart("hi")]),
        ModelResponse([TextPart("ok")]),
        ModelRequest([CompactionPart(content="29 cleared", kind="truncation")]),
        ModelResponse([TextPart("done")]),
    ]
    prepared = TestModel().prepare_messages(canonical, None)

    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        change = binder.prepare(prepared, tools=[tool()], instructions="rules")

        assert change.kind == "append"
        assert "29 cleared" in decode(engine, session.transcript.tokens)
        adopted = binder.adopt(canonical)
        assert len(adopted) == len(canonical)
    validate_save_messages(prepared)
    validate_save_messages(canonical)


def test_prepared_instruction_delta_recovers_canonical_key() -> None:
    delta = InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource("using-superpowers")), content="# Skill\nbody"
    )
    canonical: list[ModelMessage] = [
        ModelRequest([UserPromptPart("hi")]),
        ModelResponse([TextPart("ok")]),
        ModelRequest([ToolReturnPart("load_capability", {"message": "loaded"}, tool_call_id="call-1"), delta]),
    ]
    prepared = deepcopy(canonical)
    last = cast("ModelRequest", prepared[-1])
    last.parts = [
        ToolReturnPart("load_capability", {"message": "loaded"}, tool_call_id="call-1"),
        SystemPromptPart(delta.render(inline_system=True)),
    ]

    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare(prepared, tools=[tool()], instructions="rules")
        [bound_delta] = [
            record.key for record in binder.records() if record.key == (prepared[-1].metadata or {}).get("ds4.key")
        ]

        adopted = binder.adopt(canonical)

        assert len(adopted) == len(canonical)
        assert (adopted[-1].metadata or {}).get("ds4.key") == bound_delta
        assert isinstance(adopted[-1].parts[-1], InstructionDeltaPart)
        assert [record.key for record in binder.records()] == [
            (message.metadata or {}).get("ds4.key") for message in adopted
        ]
    validate_save_messages(prepared)
    validate_save_messages(canonical)


def test_merged_prepared_diff_recovers_separate_canonical_delta() -> None:
    import hashlib

    from pydantic_ai.models.test import TestModel
    from pydantic_ai.profiles import ModelProfile

    previous = "# Skill\n" + "\n".join(f"Rule {i}: keep this line unchanged." for i in range(20)) + "\nOld ending."
    changed = previous.replace("Old ending.", "New ending only.")
    identifier = InstructionId(CapabilityInstructionSource("skill"))
    baseline = InstructionBaselinePart(
        instructions=[InstructionPart(content=previous, id=identifier, on_change="append")]
    )
    delta = InstructionDeltaPart(
        id=identifier,
        content=changed,
        base_hash=hashlib.sha256(previous.encode()).hexdigest(),
    )
    canonical: list[ModelMessage] = [
        ModelRequest([UserPromptPart("go"), baseline], instructions=previous),
        ModelResponse([TextPart("ok")]),
        ModelRequest([UserPromptPart("again"), delta]),
    ]
    prepared = TestModel(profile=ModelProfile(supports_inline_system_prompts=True)).prepare_messages(
        deepcopy(canonical), None
    )
    separate: list[ModelMessage] = [
        *canonical[:-1],
        ModelRequest([UserPromptPart("again")]),
        ModelRequest([delta]),
    ]

    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        binder.prepare(prepared, tools=[tool()], instructions=previous)
        bound_keys = [record.key for record in binder.records()]

        adopted = binder.adopt(separate, publish=False)

        assert [(message.metadata or {}).get("ds4.key") for message in adopted] == bound_keys
        assert isinstance(adopted[-1], ModelRequest)
        assert isinstance(adopted[-1].parts[-1], InstructionDeltaPart)
        assert [record.key for record in binder.records()] == bound_keys


def test_request_compaction_part_projects_and_renders_like_prepared_history() -> None:
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.profiles import ModelProfile

    canonical: list[ModelMessage] = [
        ModelRequest([UserPromptPart("hi")]),
        ModelResponse([TextPart("ok")]),
        ModelRequest(
            [
                ToolReturnPart("write_file", "wrote", tool_call_id="call-1"),
                CompactionPart(content="75 earlier tool results were cleared to save context.", kind="truncation"),
            ]
        ),
    ]
    profile = ModelProfile(supports_tools=True, supports_inline_system_prompts=True)
    prepared = TestModel(profile=profile).prepare_messages(deepcopy(canonical), None)

    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare(prepared, tools=[tool()], instructions="rules")
        bound_keys = [record.key for record in binder.records()]

        adopted = binder.adopt(canonical)

        assert [record.key for record in binder.records()] == bound_keys
        assert [(message.metadata or {}).get("ds4.key") for message in adopted] == bound_keys
        empty = TranscriptReplacement((), ())
        canonical_rendered = binder.render_request(cast("ModelRequest", canonical[-1]), prefix=empty)
        prepared_rendered = binder.render_request(cast("ModelRequest", prepared[-1]), prefix=empty)
        assert canonical_rendered.tokens == prepared_rendered.tokens
        text = decode(engine, canonical_rendered.tokens)
        assert (
            "<pyai:conversation_summary>75 earlier tool results were cleared to save context.</pyai:conversation_summary>"
            in text
        )
        assert "Earlier messages in the conversation were left out" in text


def test_cleared_tool_results_note_recovery_stays_bound_for_compaction() -> None:
    from ds4py.capabilities.compaction_tail import plan_tail

    def cleared(count: int) -> ModelRequest:
        return ModelRequest(
            [
                CompactionPart(
                    content=(
                        f"{count} earlier tool results were cleared to save context. "
                        "Call the tool again if you need its result."
                    ),
                    kind="truncation",
                    metadata={"pydantic-ai-harness.compaction.cleared-results.v1": count},
                )
            ]
        )

    canonical: list[ModelMessage] = [
        ModelRequest([UserPromptPart("hi")]),
        ModelResponse([TextPart("ok")]),
        cleared(36),
        ModelResponse([TextPart("done")]),
    ]

    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare(canonical, tools=[tool()], instructions="rules")
        original_key = binder.records()[2].key
        rewritten: list[ModelMessage] = [canonical[0], canonical[1], cleared(37), canonical[3]]

        tail = plan_tail(binder, rewritten)

        adopted = tail.snapshot[2]
        assert isinstance(adopted, ModelRequest)
        adopted_part = adopted.parts[0]
        assert isinstance(adopted_part, CompactionPart)
        assert adopted_part.content == (
            "37 earlier tool results were cleared to save context. Call the tool again if you need its result."
        )
        assert adopted_part.metadata == {"pydantic-ai-harness.compaction.cleared-results.v1": 37}
        assert (adopted.metadata or {}).get("ds4.key") == original_key
        assert [record.key for record in binder.records()] == [
            (message.metadata or {}).get("ds4.key") for message in canonical
        ]


def test_bound_merged_request_recovers_separate_history_for_compaction() -> None:
    from ds4py.capabilities.compaction_tail import plan_tail

    merged = ModelRequest(
        [
            CompactionPart(
                content="37 earlier tool results were cleared to save context. Call the tool again if you need its result.",
                kind="truncation",
                metadata={"pydantic-ai-harness.compaction.cleared-results.v1": 37},
            ),
            UserPromptPart("summary"),
        ]
    )
    bound: list[ModelMessage] = [merged, ModelResponse([TextPart("ok")])]

    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare(bound, tools=[tool()], instructions="rules")
        bound_key = binder.records()[0].key
        separate: list[ModelMessage] = [
            ModelRequest(
                [
                    CompactionPart(
                        content="37 earlier tool results were cleared to save context. Call the tool again if you need its result.",
                        kind="truncation",
                    )
                ]
            ),
            ModelRequest([UserPromptPart("summary")], metadata={"ds4.key": "older-summary-key"}),
            ModelResponse([TextPart("ok")]),
        ]

        tail = plan_tail(binder, separate)

        assert (tail.snapshot[0].metadata or {}).get("ds4.key") == bound_key
        assert next(record.key for record in binder.records()) == bound_key


@pytest.mark.parametrize("source_kind", ["operator", "user"])
def test_merged_nudges_after_instruction_baseline_recover_for_compaction(source_kind: str) -> None:
    from pydantic_ai.messages import OperatorSource, UserSource, _clean_message_history
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.profiles import ModelProfile
    from pydantic_ai_harness.detect_loops import LoopNudgePart

    from ds4py.capabilities.compaction_tail import plan_tail

    source = OperatorSource(source_kind="operator") if source_kind == "operator" else UserSource(source_kind="user")

    def nudge() -> LoopNudgePart:
        return LoopNudgePart(
            content="You have called shell 5 times",
            pattern="repeated_call",
            tool_names=("shell",),
            source=source,
        )

    canonical: list[ModelMessage] = [
        ModelRequest([UserPromptPart("go")]),
        ModelResponse([ToolCallPart("shell", {}, tool_call_id="c0")]),
        ModelRequest([ToolReturnPart("shell", "same", tool_call_id="c0")]),
        ModelRequest([nudge()]),
        ModelResponse([ToolCallPart("shell", {}, tool_call_id="c1")]),
        ModelRequest([ToolReturnPart("shell", "same", tool_call_id="c1")]),
        ModelRequest([nudge(), InstructionBaselinePart(instructions=[])]),
        ModelResponse([ToolCallPart("shell", {}, tool_call_id="c2")]),
        ModelRequest([ToolReturnPart("shell", "same", tool_call_id="c2")]),
        ModelRequest([nudge()]),
        ModelResponse([TextPart("ok")]),
    ]
    profile = ModelProfile(supports_tools=True, supports_inline_system_prompts=True)
    prepared = TestModel(profile=profile).prepare_messages(_clean_message_history(deepcopy(canonical)), None)

    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        binder.prepare(prepared, tools=[tool("shell")], instructions="rules")
        expected_keys = [record.key for record in binder.records()]

        tail = plan_tail(binder, canonical)

        assert [record.key for record in binder.records()] == expected_keys
        assert [(message.metadata or {}).get("ds4.key") for message in tail.snapshot] == expected_keys
        assert len(tail.snapshot) == len(prepared)
        assert any(
            isinstance(part, LoopNudgePart)
            for message in tail.snapshot
            if isinstance(message, ModelRequest)
            for part in message.parts
        )


def test_reconcile_requests_recovers_keyed_candidate_with_unbound_key() -> None:
    from ds4py.binding_reconciliation import reconcile_requests

    bound = ModelRequest([UserPromptPart("recover me")], metadata={"ds4.key": "bound"})
    records = [BoundMessage("bound", "hash-bound", 0, 1)]
    candidate = ModelRequest([UserPromptPart("recover me")], metadata={"ds4.key": "stale"})

    merged = reconcile_requests([bound], records, [candidate])

    assert len(merged) == 1
    assert (merged[0].metadata or {}).get("ds4.key") == "bound"
    assert [cast("UserPromptPart", part).content for part in merged[0].parts] == ["recover me"]


@pytest.mark.parametrize("marked", [False, True], ids=["unmarked", "marked"])
def test_bound_merged_request_recovers_changed_cleared_results_count(marked: bool) -> None:
    from ds4py.capabilities.compaction_tail import plan_tail

    def cleared(count: int, *, marked: bool) -> CompactionPart:
        return CompactionPart(
            content=(
                f"{count} earlier tool results were cleared to save context. "
                "Call the tool again if you need its result."
            ),
            kind="truncation",
            metadata={"pydantic-ai-harness.compaction.cleared-results.v1": count} if marked else None,
        )

    merged = ModelRequest([cleared(37, marked=True), UserPromptPart("summary")])
    bound: list[ModelMessage] = [merged, ModelResponse([TextPart("ok")])]

    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare(bound, tools=[tool()], instructions="rules")
        bound_key = binder.records()[0].key
        separate: list[ModelMessage] = [
            ModelRequest([cleared(38, marked=marked)]),
            ModelRequest([UserPromptPart("summary")], metadata={"ds4.key": "older-summary-key"}),
            ModelResponse([TextPart("ok")]),
        ]

        tail = plan_tail(binder, separate)

        adopted = tail.snapshot[0]
        assert isinstance(adopted, ModelRequest)
        adopted_part = adopted.parts[0]
        assert isinstance(adopted_part, CompactionPart)
        assert adopted_part.content == (
            "38 earlier tool results were cleared to save context. Call the tool again if you need its result."
        )
        expected_metadata = {"pydantic-ai-harness.compaction.cleared-results.v1": 38} if marked else None
        assert adopted_part.metadata == expected_metadata
        assert (adopted.metadata or {}).get("ds4.key") == bound_key
        assert len(tail.snapshot) == len(bound)


def test_reconcile_requests_checks_later_missing_request_of_equal_size() -> None:
    from ds4py.binding_reconciliation import reconcile_requests

    first = ModelRequest([UserPromptPart("first"), UserPromptPart("decoy")], metadata={"ds4.key": "first"})
    second = ModelRequest([UserPromptPart("second-a"), UserPromptPart("second-b")], metadata={"ds4.key": "second"})
    records = [
        BoundMessage("first", "hash-first", 0, 1),
        BoundMessage("second", "hash-second", 1, 2),
    ]
    candidates: list[ModelMessage] = [
        ModelRequest([UserPromptPart("second-a")]),
        ModelRequest([UserPromptPart("second-b")]),
    ]

    merged = reconcile_requests([first, second], records, candidates)

    assert len(merged) == 1
    assert (merged[0].metadata or {}).get("ds4.key") == "second"
    assert [cast("UserPromptPart", part).content for part in merged[0].parts] == ["second-a", "second-b"]


def test_prepared_goal_retry_feedback_recovers_canonical_key() -> None:
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.profiles import ModelProfile

    feedback = RetryFeedbackPart(
        content="Goal not met: repair the page",
        retry=RetryInfo(cause="model_retry"),
    )
    canonical: list[ModelMessage] = [
        ModelRequest([UserPromptPart("hi")]),
        ModelResponse([TextPart("done")]),
        ModelRequest([feedback]),
    ]
    profile = ModelProfile(supports_tools=True, supports_inline_system_prompts=True)

    class _AnnouncingTestModel(TestModel):
        _announces_lookalike_notes = True

    prepared = _AnnouncingTestModel(profile=profile).prepare_messages(deepcopy(canonical), None)

    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare(prepared, tools=[tool()], instructions="rules")
        bound_keys = [record.key for record in binder.records()]

        adopted = binder.adopt(canonical)

        assert [record.key for record in binder.records()] == bound_keys
        assert [(message.metadata or {}).get("ds4.key") for message in adopted] == bound_keys
        assert isinstance(adopted[-1].parts[0], RetryFeedbackPart)
        assert binder.project_request(canonical, bound=True) == binder.project_request(prepared, bound=True)


def test_image_in_content_sequence_still_fails() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        message = ModelRequest(
            [
                UserPromptPart(
                    [
                        TextContent(content="look "),
                        BinaryImage(data=b"not really a png", media_type="image/png"),
                    ]
                )
            ]
        )

        with pytest.raises(EngineError, match="M5"):
            binder.prepare([message], tools=[tool()], instructions="rules")

        with pytest.raises(EngineError, match="M5"):
            validate_save_messages([message])

        assert session.transcript.tokens == ()
        assert session.transcript.segments == ()


def test_rejected_non_integer_truncate_leaves_checkpoint_usable() -> None:
    with fake_engine() as engine:
        session = engine.session()
        session.append_tokens([1, 2, 3, 4], "user")
        list(session.run_round(max_tokens=0))
        session.checkpoint("kept")
        session.append_tokens([5, 6], "user")
        list(session.run_round(max_tokens=0))
        before = session.transcript.tokens

        with pytest.raises(TypeError):
            session.truncate(cast("Any", 2.0))

        assert session.transcript.tokens == before
        assert session.history.checkpoint_tokens == {"kept": 4}
        session.truncate(4)
        plan = session.plan()
        assert plan.kind == "restore"
        assert plan.checkpoint == "kept"
        list(session.run_round(max_tokens=0))


def test_canonicalize_exact_merged_requests_restores_bound_keys() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        first, second = user("summary"), user("retained constraints")
        messages: list[ModelMessage] = [first, second, ModelResponse([TextPart("answer")])]
        binder.prepare(messages)
        merged = ModelRequest([*first.parts, *second.parts])
        canonical = binder.canonicalize([merged, messages[2]])
        assert canonical == messages
        assert canonical[0] is not messages[0]
        assert canonical[1] is not messages[1]
        assert binder.prepare(canonical).kind == "unchanged"
        canonical[0].parts = []
        assert binder.canonicalize([merged])[0].parts == messages[0].parts


def test_canonicalize_leaves_nonmatching_view_only_requests_untouched() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        binder.prepare([user("summary"), user("retained constraints")])
        changed = ModelRequest([UserPromptPart("summary"), UserPromptPart("different view")])
        view: list[ModelMessage] = [changed]
        assert binder.canonicalize(view) is view
        assert view[0] is changed


@pytest.mark.parametrize("parts_equal", [True, False], ids=["identical", "changed-part-metadata"])
def test_adopt_writes_request_bookkeeping_only_for_changed_parts(
    monkeypatch: pytest.MonkeyPatch, parts_equal: bool
) -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        bound = ModelRequest(
            [UserPromptPart("hello")],
            instructions="bound instructions",
            metadata={"ds4.key": "request"},
        )
        candidate = deepcopy(bound)
        candidate.instructions = "processed instructions"
        if not parts_equal:
            part = candidate.parts[0]
            assert isinstance(part, UserPromptPart)
            part.timestamp += timedelta(seconds=1)
        candidate.metadata = {**(candidate.metadata or {}), "processed": True}
        record = BoundMessage("request", _content_hash(bound), 0, 1)
        binder._records = [record]
        binder._bound_messages = [bound]
        writes: list[tuple[int, int, dict[str, object]]] = []

        def track_write(start: int, end: int, metadata: dict[str, object]) -> None:
            writes.append((start, end, metadata))

        monkeypatch.setattr(session.history, "annotate_range", track_write)

        [adopted] = binder.adopt([candidate])

        assert isinstance(adopted, ModelRequest)
        assert adopted.instructions == "bound instructions"
        assert (adopted.metadata or {})["processed"] is True
        assert len(writes) == (not parts_equal)
        if parts_equal:
            assert binder._records[0] is record
            assert binder._bound_messages[0] is bound
        else:
            assert binder._records[0] is not record
            assert binder._bound_messages[0] is not bound
            assert binder._bound_messages[0].parts == candidate.parts


def test_canonicalize_does_not_discard_changed_framework_parts() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        first, second = user("summary"), user("retained")
        binder.prepare([first, second])
        changed = ModelRequest([*first.parts, *second.parts, InstructionBaselinePart(instructions=[])])
        view: list[ModelMessage] = [changed]
        assert binder.canonicalize(view) is view
