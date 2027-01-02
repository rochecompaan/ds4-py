"""Mellum Hermes provenance restore, recorded-segment replay, and re-render parity."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative, encode_payload
from ds4py._native.fake_chat import SPECIAL_TOKENS, tokenize_rendered
from ds4py.binding import MessageBinder
from ds4py.binding_provenance import _content_hash
from tests import mellum_fixtures as fixtures

CASES = fixtures.load_cases()
HISTORY = fixtures.load_history()
TOOLS = fixtures.tool_definitions("weather")
INSTRUCTIONS = "rules"


def _restore_boundary_cases() -> tuple[str, ...]:
    ids: set[str] = set()
    for boundary in HISTORY["restore_boundaries"]:
        ids.add(boundary["case_id"])
        equivalent = boundary.get("equivalent_case_id")
        if isinstance(equivalent, str):
            ids.add(equivalent)
    return tuple(sorted(ids))


RESTORE_BOUNDARY_CASES = _restore_boundary_cases()
RESTORE_CASES = (
    "assistant-thinking-dropped",
    "assistant-inline-thinking-retained",
    "thinking-history-wrapped-tool-response",
    "hermes-tool-calls-multiple-assistant",
    "tool-result-grouped",
    "tool-result-single",
    "tool-results-interleaved",
    "tool-results-capability-delta",
    "later-system-capability",
    *RESTORE_BOUNDARY_CASES,
)


def decode(engine: Any, tokens: Any) -> str:
    return b"".join(engine.token_text(token) for token in tokens).decode()


def restore_copy(engine: Any, tokens: list[int], segments: Any, messages: list[Any]) -> tuple[Any, Any]:
    restored = ds4py.open(
        "f.gguf",
        ctx=8192,
        think=engine.think,
        native=FakeNative(info=fixtures.mellum_info()),
    )
    session = restored.session()
    payload = encode_payload(tokens)
    session.load_payload(BytesIO(payload), payload_bytes=len(payload))
    binder = MessageBinder(session)
    binder.restore(messages, segments)
    assert list(session.transcript.tokens) == tokens
    return restored, session


def test_provenance_restore_replays_and_rewrites_recorded_sampled_reasoning() -> None:
    request = ModelRequest([UserPromptPart("Explain.")])
    followup = ModelRequest([UserPromptPart("Again.")])
    sequence = tuple(tokenize_rendered("<think>R1</think>A1"))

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
        binder.prepare([request], tools=TOOLS, instructions=INSTRUCTIONS)
        list(session.run_round(max_tokens=64))
        response = ModelResponse(
            [ThinkingPart("R1"), TextPart("A1")],
            finish_reason="stop",
            metadata={"ds4.source": "sampled"},
        )
        binder.bind_response(response)
        retained_tokens = list(session.transcript.tokens)
        retained_text = decode(engine, retained_tokens)
        assert "<think>R1</think>A1" in retained_text
        assert (response.metadata or {}).get("ds4.sampled")

        binder.prepare([request, response, followup], tools=TOOLS, instructions=INSTRUCTIONS)
        dropped_tokens = list(session.transcript.tokens)
        dropped_segments = binder.export_segments()
        dropped_messages = [request, response, followup]
        assert "R1" not in decode(engine, dropped_tokens)

    restored, restored_session = restore_copy(engine, dropped_tokens, dropped_segments, dropped_messages)
    try:
        restored_binder = MessageBinder(restored_session)
        restored_binder.restore(dropped_messages, dropped_segments)
        unchanged = restored_binder.prepare(dropped_messages, tools=TOOLS, instructions=INSTRUCTIONS)
        assert unchanged.kind == "unchanged"
        assert list(restored_session.transcript.tokens) == dropped_tokens

        restored_binder.prepare([request, response], tools=TOOLS, instructions=INSTRUCTIONS)
        replayed_tokens = list(restored_session.transcript.tokens)
        replayed_text = decode(restored, replayed_tokens)
    finally:
        restored.close()

    assert replayed_tokens == retained_tokens
    assert replayed_text == retained_text


def test_restore_cases_cover_every_authority_restore_boundary() -> None:
    boundary_ids = {
        case_id
        for boundary in HISTORY["restore_boundaries"]
        for case_id in (boundary["case_id"], boundary.get("equivalent_case_id"))
        if isinstance(case_id, str)
    }
    assert set(RESTORE_BOUNDARY_CASES) == boundary_ids
    assert boundary_ids <= set(RESTORE_CASES)
    assert set(RESTORE_CASES) <= set(CASES)


@pytest.mark.parametrize("case_id", RESTORE_CASES)
def test_authority_history_survives_provenance_restore_and_rerender(case_id: str) -> None:
    case = CASES[case_id]
    think = fixtures.think_for_case(case)
    instructions, messages = fixtures.fixture_messages(case)
    definitions = fixtures.tool_definitions(case["request"]["tool_registry"])

    with fixtures.mellum_engine(think=think) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare(messages, tools=definitions, instructions=instructions)
        saved_tokens = list(session.transcript.tokens)
        segments = binder.export_segments()

    with fixtures.mellum_engine(think=think) as restored_engine:
        restored_session = restored_engine.session()
        payload = encode_payload(saved_tokens)
        restored_session.load_payload(BytesIO(payload), payload_bytes=len(payload))
        restored_binder = MessageBinder(restored_session)
        restored_binder.restore(messages, segments)
        assert list(restored_session.transcript.tokens) == saved_tokens

        followup = ModelRequest([UserPromptPart("Follow up.")])
        next_messages = [*messages, followup]
        restored_binder.prepare(next_messages, tools=definitions, instructions=instructions)
        restored_tokens = list(restored_session.transcript.tokens)

    with fixtures.mellum_engine(think=think) as fresh_engine:
        fresh_session = fresh_engine.session()
        MessageBinder(fresh_session).prepare(next_messages, tools=definitions, instructions=instructions)
        assert list(fresh_session.transcript.tokens) == restored_tokens


def test_recorded_segments_missing_hermes_close_are_repaired_on_render() -> None:
    request = ModelRequest([UserPromptPart("Explain.")])
    response = ModelResponse(
        [TextPart("A1")],
        finish_reason="stop",
        metadata={"ds4.source": "sampled"},
    )
    content_hash = _content_hash(response)
    response.metadata = {
        **(response.metadata or {}),
        "ds4.sampled": {
            "content_hash": content_hash,
            "segments": [{"kind": "assistant", "tokens": tokenize_rendered("A1")}],
        },
    }
    with fixtures.mellum_engine(think=ThinkMode.HIGH) as engine:
        session = engine.session()
        MessageBinder(session).prepare([request, response], tools=TOOLS, instructions=INSTRUCTIONS)
        tokens = list(session.transcript.tokens)
        text = decode(engine, tokens)
    assert text.endswith("<|im_start|>assistant\nA1<|im_end|>\n")
    assert tokens.count(SPECIAL_TOKENS["<|im_end|>"]) == 3
