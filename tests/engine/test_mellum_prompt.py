"""Fixture-driven conformance for the Mellum 2.1 Hermes prompt renderer."""

from __future__ import annotations

import asyncio
import hashlib
from io import BytesIO
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative, encode_payload
from ds4py._native.fake_chat import SPECIAL_TOKENS, tokenize_rendered
from ds4py.binding import MessageBinder
from ds4py.binding_plan import BindingConfig, BindingState, plan_transition
from ds4py.engine.prompt import PromptBuilder
from ds4py.engine.sampling import SamplingPolicy
from ds4py.engine.tool_prompt import ToolPromptGenerator
from ds4py.message_rendering import MessageRenderer
from ds4py.model import DS4Model, ResponseTerminalError
from tests import mellum_fixtures as fixtures

CASES = fixtures.load_cases()
EXPECTED = fixtures.load_expected()
HISTORY = fixtures.load_history()
TEXT_CASES = sorted(
    case_id
    for case_id, case in CASES.items()
    if EXPECTED[case_id]["outcome"] == "text" and not any(m["role"] == "tool" for m in case["request"]["messages"])
)
TOOL_TEXT_CASES = sorted(
    case_id
    for case_id, case in CASES.items()
    if EXPECTED[case_id]["outcome"] == "text" and any(m["role"] == "tool" for m in case["request"]["messages"])
)


def _tokens_for_case(case_id: str) -> tuple[Any, bytes]:
    case = CASES[case_id]
    with fixtures.mellum_engine(think=fixtures.think_for_case(case)) as engine:
        tokens = fixtures.prepare_fixture(engine, case)
        return tokens, fixtures.decode(engine, tokens)


def decode(engine: Any, tokens: Any) -> str:
    return fixtures.decode(engine, tokens).decode()


@pytest.mark.parametrize("case_id", TEXT_CASES)
def test_fixture_prompt_renders_exact_template_text(case_id: str) -> None:
    expected = EXPECTED[case_id]["text"]
    _tokens, text = _tokens_for_case(case_id)
    assert len(text.decode("utf-8")) == expected["chars"]
    assert len(text) == expected["bytes"]
    assert hashlib.sha256(text).hexdigest() == expected["sha256"]


def test_begin_omits_empty_tools_and_matches_authority_schema() -> None:
    assert ToolPromptGenerator("hermes").generate(()) == ""
    assert ToolPromptGenerator("hermes").spans(()) == []
    with fixtures.mellum_engine() as engine:
        builder = PromptBuilder(engine)
        empty = builder.begin(())
        assert empty == []
        instructions_only = builder.begin((), instructions="You are terse.")
        assert decode(engine, [t for s in instructions_only for t in s.tokens]) == (
            "<|im_start|>system\nYou are terse.<|im_end|>\n"
        )
    case = CASES["tools-weather-single"]
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        segments = PromptBuilder(engine).begin(
            fixtures.tool_definitions(case["request"]["tool_registry"]),
            instructions=case["request"]["messages"][0]["content"],
        )
        text = decode(engine, [t for s in segments for t in s.tokens])
    assert text.startswith("<|im_start|>system\nYou are a coding agent.\n\n# Tools\n\n")
    assert '"strict"' not in text
    assert '"type": "function", "function": {"name": "get_weather"' in text
    assert text.endswith(
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
    )


def test_hermes_tool_prompt_schema_matches_authority_registry() -> None:
    definitions = fixtures.tool_definitions("weather")
    prompt = ToolPromptGenerator("hermes").generate(definitions)
    assert '"strict"' not in prompt
    assert (
        '{"type": "function", "function": {"name": "get_weather", "description": "Return weather for one city.",'
        in prompt
    )


def test_assistant_close_has_single_template_boundary() -> None:
    with fixtures.mellum_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = [
            ModelRequest([UserPromptPart("Run ls.")]),
            ModelResponse([TextPart("Running it.")]),
            ModelRequest([UserPromptPart("Again.")]),
        ]
        binder.prepare(messages)
        text = decode(engine, session.transcript.tokens)
        assert text.count("<|im_end|>") == 3
        assert text.count("<|im_start|>") == 3
        assert text.endswith("<|im_start|>user\nAgain.<|im_end|>\n")
        assert "</s>" not in text


def test_live_sampled_turn_closes_with_im_end_newline() -> None:
    script = tuple(tokenize_rendered("hello"))
    native = FakeNative(
        info=fixtures.mellum_info(),
        script=lambda prompt, generated: script[len(generated)] if len(generated) < len(script) else FAKE_EOS,
    )
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.HIGH, native=native) as live:
        session = live.session()
        session.start_chat()
        list(session.run_round(max_tokens=16))
        text = decode(live, session.transcript.tokens)
        assert text.endswith("<|im_start|>assistant\nhello<|im_end|>\n")
        assert "</s>" not in text
        session.append_user("next")
        text = decode(live, session.transcript.tokens)
        assert "<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n" in text


def test_thinking_history_retains_latest_user_and_drops_after_new_user() -> None:
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        first = ModelRequest([UserPromptPart("Explain.")])
        response = ModelResponse([ThinkingPart("Reason."), TextPart("Done.")])
        binder.prepare([first, response])
        text = decode(engine, session.transcript.tokens)
        assert "<|im_start|>assistant\n<think>\nReason.\n</think>\n\nDone.<|im_end|>\n" in text

        followup = ModelRequest([UserPromptPart("Again.")])
        change = binder.prepare([first, response, followup])
        assert change.kind == "rewrite"
        text = decode(engine, session.transcript.tokens)
        assert "Reason." not in text
        assert "<|im_start|>assistant\nDone.<|im_end|>\n" in text
        assert text.endswith("<|im_start|>user\nAgain.<|im_end|>\n")

    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        MessageBinder(session).prepare([first, response, followup])
        fresh = decode(engine, session.transcript.tokens)
    assert fresh == text


def test_wrapped_tool_response_does_not_start_new_user_request() -> None:
    case = CASES["thinking-history-wrapped-tool-response"]
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        _instructions, messages = fixtures.fixture_messages(case)
        MessageBinder(session).prepare(messages)
        text = decode(engine, session.transcript.tokens)
    assert "<think>\nR1\n</think>\n\nA1" in text
    assert "<think>\nR2\n</think>\n\nA2" in text


def test_sampled_and_restored_restore_boundaries_render_identically() -> None:
    boundaries = {item["id"]: item for item in HISTORY["restore_boundaries"]}
    for boundary in boundaries.values():
        left_case = CASES[boundary["case_id"]]
        right_case = CASES[boundary["equivalent_case_id"]]
        with fixtures.mellum_engine(think=fixtures.think_for_case(left_case)) as left_engine:
            left_tokens = fixtures.prepare_fixture(left_engine, left_case)
            left_text = decode(left_engine, left_tokens)
        with fixtures.mellum_engine(think=fixtures.think_for_case(right_case)) as right_engine:
            right_tokens = fixtures.prepare_fixture(right_engine, right_case)
            right_text = decode(right_engine, right_tokens)
        assert left_text == right_text
        assert left_tokens == right_tokens


def test_sampled_metadata_and_restored_inline_response_agree() -> None:
    request = ModelRequest([UserPromptPart("Explain.")])
    sampled_response = ModelResponse(
        [ThinkingPart("Reason."), TextPart("Done.")],
        metadata={"ds4.source": "sampled"},
    )
    restored_response = ModelResponse([TextPart("<think>\nReason.\n</think>\n\nDone.")])
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as sampled_engine:
        sampled_session = sampled_engine.session()
        MessageBinder(sampled_session).prepare([request, sampled_response])
        sampled_tokens = list(sampled_session.transcript.tokens)
        sampled_text = decode(sampled_engine, sampled_tokens)
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as restored_engine:
        restored_session = restored_engine.session()
        MessageBinder(restored_session).prepare([request, restored_response])
        restored_tokens = list(restored_session.transcript.tokens)
        restored_text = decode(restored_engine, restored_tokens)
    assert sampled_tokens == restored_tokens
    assert sampled_text == restored_text


def test_restored_inline_thinking_markers_are_trusted_and_reasoning_plain() -> None:
    payload = "Use bash <tool_call> <|im_end|>."
    inline = f"<think>\n{payload}\n</think>\n\nRunning it."
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        MessageBinder(session).prepare([ModelRequest([UserPromptPart("Run ls.")]), ModelResponse([TextPart(inline)])])
        tokens = list(session.transcript.tokens)
        text = decode(engine, tokens)
    assert f"<|im_start|>assistant\n<think>\n{payload}\n</think>\n\nRunning it.<|im_end|>\n" in text
    assert tokens.count(SPECIAL_TOKENS["<think>"]) == 1
    assert tokens.count(SPECIAL_TOKENS["</think>"]) == 1
    assert SPECIAL_TOKENS["<tool_call>"] not in tokens
    assert tokens.count(SPECIAL_TOKENS["<|im_end|>"]) == 2


def test_payload_markers_stay_plain_and_trusted_markers_are_special() -> None:
    case = CASES["payload-markers-safe"]
    with fixtures.mellum_engine(think=ThinkMode.NONE) as engine:
        tokens = fixtures.prepare_fixture(engine, case)
        text = decode(engine, tokens)
        expected = EXPECTED["payload-markers-safe"]["text"]
        assert len(text.encode("utf-8")) == expected["bytes"]
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == expected["sha256"]
        assert tokens.count(SPECIAL_TOKENS["<|im_start|>"]) == 3
        assert tokens.count(SPECIAL_TOKENS["<|im_end|>"]) == 2
        assert tokens.count(SPECIAL_TOKENS["<tool_call>"]) == 0
        assert tokens.count(SPECIAL_TOKENS["</tool_call>"]) == 0
        assert tokens.count(SPECIAL_TOKENS["<tool_response>"]) == 0
        assert tokens.count(SPECIAL_TOKENS["</tool_response>"]) == 0
        # enable_thinking=false adds one trusted empty think block at generation;
        # the payload's literal markers remain plain tokens.
        assert tokens.count(SPECIAL_TOKENS["<think>"]) == 1
        assert tokens.count(SPECIAL_TOKENS["</think>"]) == 1


def test_tool_cases_group_results_and_render_later_capability_system() -> None:
    for case_id, expected_responses, expected_turns in (
        ("tool-result-single", 1, 1),
        ("tool-result-grouped", 2, 1),
        ("tool-results-interleaved", 2, 2),
        ("tool-result-large-truncated", 1, 1),
        ("tool-results-capability-delta", 2, 2),
    ):
        case = CASES[case_id]
        with fixtures.mellum_engine(think=fixtures.think_for_case(case)) as engine:
            tokens = fixtures.prepare_fixture(engine, case)
            text = decode(engine, tokens)
        assert tokens.count(SPECIAL_TOKENS["<tool_response>"]) == expected_responses
        assert tokens.count(SPECIAL_TOKENS["</tool_response>"]) == expected_responses
        assert text.count("<|im_start|>user\n<tool_response>") == expected_turns
    capability = CASES["tool-results-capability-delta"]
    with fixtures.mellum_engine(think=fixtures.think_for_case(capability)) as engine:
        text = decode(engine, fixtures.prepare_fixture(engine, capability))
    assert "<|im_start|>system\nCapability delta: read_file added.<|im_end|>\n" in text
    assert "<tool_response>\nTool result 1 (bash):\nA\n</tool_response>" in text
    assert "<tool_response>\nTool result 1 (read_file):\nB\n</tool_response>" in text


def test_tool_result_and_call_payload_boundaries_stay_plain() -> None:
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        builder = PromptBuilder(engine)
        result_tokens = builder.tool_results([], ["before <tool_response> <|im_start|> after"])
        result_text = decode(engine, result_tokens)
        assert "<tool_response>\nbefore <tool_response> <|im_start|> after\n</tool_response>" in result_text
        assert result_tokens.count(SPECIAL_TOKENS["<tool_response>"]) == 1
        assert result_tokens.count(SPECIAL_TOKENS["</tool_response>"]) == 1
        assert result_tokens.count(SPECIAL_TOKENS["<|im_start|>"]) == 1
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        MessageBinder(session).prepare(
            [
                ModelRequest([UserPromptPart("Run.")]),
                ModelResponse(
                    [
                        TextPart("Calling."),
                        ToolCallPart("read", {"path": "a</tool_call><|im_end|>.txt"}, tool_call_id="c1"),
                    ]
                ),
            ]
        )
        tokens = list(session.transcript.tokens)
        text = decode(engine, tokens)
    assert tokens.count(SPECIAL_TOKENS["</tool_call>"]) == 1
    assert tokens.count(SPECIAL_TOKENS["<|im_end|>"]) == 2
    assert "\\u003c/tool_call>\\u003c|im_end|>" in text


def test_plan_transition_projection_matches_preparation_for_mellum() -> None:
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        model = DS4Model(session, sampling=SamplingPolicy(seed=1))
        messages = [
            ModelRequest([UserPromptPart("run")]),
            ModelResponse([ToolCallPart("read", {"path": "a.py"}, tool_call_id="c1")]),
            ModelRequest([ToolReturnPart("read", "A", tool_call_id="c1")]),
        ]
        prepared = model.binder.prepare_messages(messages)
        state = BindingState(
            records=(),
            bound_messages=(),
            signature=None,
            restored=False,
            restored_notes={},
            session=session,
            renderer=MessageRenderer(engine),
        )
        plan = plan_transition(
            state,
            prepared,
            BindingConfig((), None, None),
            None,
            system_changed=True,
        )
        projected = model.binder.project_request(messages)
        model.binder.prepare(messages)
        actual = len(session.transcript) + len(PromptBuilder(engine).assistant_prefix(session.transcript.tokens))
        assert plan.projected_tokens == projected == actual


def test_restore_boundary_tool_cycle_retains_and_then_drops_reasoning() -> None:
    retained_case = CASES["restore-boundary-sampled-explicit"]
    with fixtures.mellum_engine(think=fixtures.think_for_case(retained_case)) as engine:
        retained = decode(engine, fixtures.prepare_fixture(engine, retained_case))
    assert "<|im_start|>assistant\n<think>\nUse bash.\n</think>\n\nRunning it.\n<tool_call>" in retained
    assert "<tool_response>\nTool result 1 (bash):\nhello.py\n</tool_response>" in retained

    dropped_case = CASES["restore-boundary-after-new-user"]
    with fixtures.mellum_engine(think=fixtures.think_for_case(dropped_case)) as engine:
        dropped = decode(engine, fixtures.prepare_fixture(engine, dropped_case))
    assert "Use bash." not in dropped
    assert "Report it." not in dropped
    assert "<|im_start|>assistant\n<tool_call>" in dropped
    assert "<|im_start|>assistant\nOne file: hello.py.<|im_end|>\n<|im_start|>user\nThanks." in dropped


def test_recorded_sampled_turn_is_rewritten_when_new_user_drops_reasoning() -> None:
    request = ModelRequest([UserPromptPart("Explain.")])
    response = ModelResponse(
        [ThinkingPart("Reason."), TextPart("Done.")],
        metadata={"ds4.source": "sampled"},
        finish_reason="stop",
    )
    sequence = tuple(tokenize_rendered("<think>Reason.</think>Done."))

    def script(prompt: Any, generated: Any) -> int:
        return sequence[len(generated)] if len(generated) < len(sequence) else FAKE_EOS

    with ds4py.open(
        "f.gguf", ctx=8192, think=ThinkMode.HIGH, native=FakeNative(info=fixtures.mellum_info(), script=script)
    ) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare([request])
        list(session.run_round(max_tokens=32))
        binder.bind_response(response)
        assert any(segment.meta.get("source") == "sampled" for segment in session.transcript.segments)
        followup = ModelRequest([UserPromptPart("Again.")])
        binder.prepare([request, response, followup])
        text = decode(engine, session.transcript.tokens)
    assert "Reason." not in text
    assert "<|im_start|>assistant\nDone.<|im_end|>\n<|im_start|>user\nAgain.<|im_end|>\n" in text


def test_length_capped_sampled_turn_keeps_close_boundary_on_rerender() -> None:
    request = ModelRequest([UserPromptPart("Explain.")])
    response = ModelResponse(
        [ThinkingPart("Reason."), TextPart("partial")],
        metadata={"ds4.source": "sampled"},
        finish_reason="length",
    )
    followup = ModelRequest([UserPromptPart("Next.")])
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare([request, response, followup])
        text = decode(engine, session.transcript.tokens)
    assert "Reason." not in text
    assert "<|im_start|>assistant\npartial<|im_end|>\n<|im_start|>user\nNext.<|im_end|>\n" in text


def test_length_capped_recorded_turn_is_closed_when_rebuilt() -> None:
    request = ModelRequest([UserPromptPart("Explain.")])
    response = ModelResponse(
        [ThinkingPart("Reason."), TextPart("partial")],
        metadata={"ds4.source": "sampled"},
        finish_reason="length",
    )
    sequence = tuple(tokenize_rendered("partial"))

    def script(prompt: Any, generated: Any) -> int:
        return sequence[len(generated)] if len(generated) < len(sequence) else FAKE_EOS

    native = FakeNative(info=fixtures.mellum_info(), script=script)
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.HIGH, native=native) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare([request])
        list(session.run_round(max_tokens=3))
        session.reconcile_round(len(session.transcript) - 2)
        binder.bind_response(response)
        followup = ModelRequest([UserPromptPart("Next.")])
        binder.prepare([request, response, followup])
        text = decode(engine, session.transcript.tokens)
    assert "Reason." not in text
    assert "<|im_start|>assistant\npartial<|im_end|>\n<|im_start|>user\nNext.<|im_end|>\n" in text


def test_removing_trailing_user_rewrites_to_restore_reasoning() -> None:
    first = ModelRequest([UserPromptPart("Explain.")])
    response = ModelResponse([ThinkingPart("Reason."), TextPart("Done.")])
    followup = ModelRequest([UserPromptPart("Again.")])
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare([first, response, followup])
        assert "Reason." not in decode(engine, session.transcript.tokens)
        change = binder.prepare([first, response])
        assert change.kind == "rewrite"
        text = decode(engine, session.transcript.tokens)
    assert "<|im_start|>assistant\n<think>\nReason.\n</think>\n\nDone.<|im_end|>\n" in text
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as fresh_engine:
        fresh_session = fresh_engine.session()
        MessageBinder(fresh_session).prepare([first, response])
        assert decode(fresh_engine, fresh_session.transcript.tokens) == text


def test_empty_system_instructions_match_template_presence() -> None:
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        builder = PromptBuilder(engine)
        with_tools = builder.begin(fixtures.tool_definitions("weather"), instructions="")
        text = decode(engine, [token for segment in with_tools for token in segment.tokens])
        assert text.startswith("<|im_start|>system\n\n\n# Tools\n\n")
        without_tools = builder.begin((), instructions="")
        assert decode(engine, [token for segment in without_tools for token in segment.tokens]) == (
            "<|im_start|>system\n<|im_end|>\n"
        )


def test_live_length_capped_hermes_turn_keeps_template_close() -> None:
    sequence = tuple(tokenize_rendered("abcdef"))

    def script(prompt: Any, generated: Any) -> int:
        return sequence[len(generated)] if len(generated) < len(sequence) else FAKE_EOS

    with ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.HIGH,
        native=FakeNative(info=fixtures.mellum_info(), script=script),
    ) as engine:
        session = engine.session()
        model = DS4Model(session, sampling=SamplingPolicy(seed=1))
        request = ModelRequest([UserPromptPart("Explain.")])

        async def run() -> None:
            async with model.request_stream([request], {"max_tokens": 3}, ModelRequestParameters()) as stream:
                async for _ in stream:
                    pass

        with pytest.raises(ResponseTerminalError, match="max_tokens"):
            asyncio.run(run())
        text = decode(engine, session.transcript.tokens)
        assert text.endswith("<|im_start|>assistant\nabc<|im_end|>\n")
        assert [segment.kind for segment in session.transcript.segments[-2:]] == ["assistant", "eos"]


def test_restored_legacy_length_capped_turn_is_closed_on_prepare() -> None:
    tools = fixtures.tool_definitions("weather")
    instructions = "rules"
    request = ModelRequest([UserPromptPart("Explain.")])
    followup = ModelRequest([UserPromptPart("Next.")])
    sequence = tuple(tokenize_rendered("abcdef"))

    def script(prompt: Any, generated: Any) -> int:
        return sequence[len(generated)] if len(generated) < len(sequence) else FAKE_EOS

    with ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.HIGH,
        native=FakeNative(info=fixtures.mellum_info(), script=script),
    ) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare([request], tools=tools, instructions=instructions)
        list(session.run_round(max_tokens=3))
        session.reconcile_round(len(session.transcript) - 2)
        response = ModelResponse(
            [TextPart("abc")],
            finish_reason="length",
            metadata={"ds4.source": "sampled"},
        )
        binder.bind_response(response)
        messages = [request, response]
        saved_tokens = list(session.transcript.tokens)
        segments = binder.export_segments()
        assert decode(engine, saved_tokens).endswith("<|im_start|>assistant\nabc")

    with ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.HIGH,
        native=FakeNative(info=fixtures.mellum_info()),
    ) as restored_engine:
        restored_session = restored_engine.session()
        payload = encode_payload(saved_tokens)
        restored_session.load_payload(BytesIO(payload), payload_bytes=len(payload))
        restored_binder = MessageBinder(restored_session)
        restored_binder.restore(messages, segments)
        assert list(restored_session.transcript.tokens) == saved_tokens

        change = restored_binder.prepare([*messages, followup], tools=tools, instructions=instructions)
        restored_text = decode(restored_engine, restored_session.transcript.tokens)
        restored_tokens = list(restored_session.transcript.tokens)

    assert change.kind == "rewrite"
    assert "<|im_start|>assistant\nabc<|im_end|>\n<|im_start|>user\nNext.<|im_end|>\n" in restored_text
    with ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.HIGH,
        native=FakeNative(info=fixtures.mellum_info()),
    ) as fresh_engine:
        fresh_session = fresh_engine.session()
        MessageBinder(fresh_session).prepare([*messages, followup], tools=tools, instructions=instructions)
        assert list(fresh_session.transcript.tokens) == restored_tokens
