import json
from copy import deepcopy
from typing import cast

import pytest
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)

from ds4py._pydantic_ai_compat import legacy_retry_prompt
from ds4py.binding_provenance import (
    PreparedRequestViewProvenance,
    RequestViewMessageProvenance,
    _content_hash,
    _digest,
    message_content_hash,
    prepare_provenance,
    prepare_request_view_provenance,
    validate_messages,
)
from ds4py.errors import EngineError
from ds4py.message_metadata import DS4_CONTEXT_PAGING, DS4_KEY, DS4_VIEW_OF
from ds4py.store import SaveRecord, SegmentProvenance


def _request(text: str, key: str, **metadata: object) -> ModelRequest:
    return ModelRequest([UserPromptPart(text)], metadata={DS4_KEY: key, **metadata})


def _response(text: str, key: str) -> ModelResponse:
    return ModelResponse([TextPart(text)], metadata={DS4_KEY: key})


def _segment(message: ModelRequest | ModelResponse, start: int, kind: str = "user") -> SegmentProvenance:
    metadata = cast("dict[str, object]", message.metadata)
    return SegmentProvenance(start, start + 1, kind, cast("str", metadata[DS4_KEY]), _content_hash(message), "test")


def _valid_input() -> tuple[
    list[ModelRequest | ModelResponse], list[ModelRequest | ModelResponse], list[SegmentProvenance]
]:
    canonical = [
        _request("old request", "old"),
        _response("omitted answer", "answer"),
        _request("live request", "live"),
    ]
    notice = _request("paging notice", "notice-view", **{DS4_CONTEXT_PAGING: "notice"})
    retained = deepcopy(canonical[0])
    replacement = _request(
        "short live request",
        "live-view",
        **{DS4_CONTEXT_PAGING: "recovery", DS4_VIEW_OF: "live"},
    )
    request_view = [notice, retained, replacement]
    segments = [
        _segment(notice, 0, "system"),
        _segment(retained, 1),
        _segment(replacement, 2),
    ]
    return canonical, request_view, segments


def _prepare(
    canonical: list[ModelRequest | ModelResponse],
    request_view: list[ModelRequest | ModelResponse],
    segments: list[SegmentProvenance],
) -> PreparedRequestViewProvenance:
    return prepare_request_view_provenance(
        canonical_messages=canonical,
        request_view=request_view,
        segments=segments,
        loaded=len(segments),
    )


def test_prepare_request_view_validates_segments_and_builds_immutable_mapping() -> None:
    canonical, request_view, segments = _valid_input()

    prepared = _prepare(canonical, request_view, segments)

    assert tuple(record.key for record in prepared.prepared.records) == ("notice-view", "old", "live-view")
    assert prepared.prepared.bound_messages == tuple(request_view)
    assert prepared.messages == (
        RequestViewMessageProvenance("notice-view", None, "notice"),
        RequestViewMessageProvenance("old", "old", None),
        RequestViewMessageProvenance("live-view", "live", "recovery"),
    )
    assert canonical[1].metadata == {DS4_KEY: "answer"}


def test_public_hash_and_validator_are_canonical_operations() -> None:
    message = _request("content", "key")

    assert message_content_hash(message) == _content_hash(message)
    assert message_content_hash(message) != message_content_hash(_request("changed", "key"))
    assert validate_messages([message]) is None


def test_retry_feedback_content_changes_public_hash() -> None:
    retry = RetryInfo("model_retry", attempt=1)
    first = ModelRequest([RetryFeedbackPart("first failure", retry=retry)])
    second = ModelRequest([RetryFeedbackPart("second failure", retry=retry)])

    assert validate_messages([first, second]) is None
    assert message_content_hash(first) != message_content_hash(second)


def test_previous_retry_feedback_save_validates_against_legacy_hash() -> None:
    message = ModelRequest(
        [RetryFeedbackPart("try again", retry=RetryInfo("model_retry", attempt=1))],
        metadata={DS4_KEY: "retry"},
    )
    dumped = ModelMessagesTypeAdapter.dump_python([message], warnings=False)[0]
    legacy_projection = {
        "kind": "request",
        "parts": [{"kind": "retry-feedback", "content": dump_part["content"]} for dump_part in dumped["parts"]],
    }
    legacy_hash = _digest(legacy_projection)
    segment = SegmentProvenance(0, 1, "user", "retry", legacy_hash, "test")

    prepared = prepare_provenance([message], [segment], loaded=1)

    assert prepared.records[0].content_hash == legacy_hash
    assert prepared.bound_messages == (message,)


def test_previous_instruction_delta_save_validates_against_legacy_hash() -> None:
    delta = InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource("using-superpowers")),
        content="# Skill\nbody",
    )
    message = ModelRequest(
        [UserPromptPart("hi"), delta],
        metadata={DS4_KEY: "delta"},
    )
    dumped = ModelMessagesTypeAdapter.dump_python([message], warnings=False)[0]
    legacy_projection = {
        "kind": "request",
        "parts": [
            {"kind": part["part_kind"], "content": part["content"]}
            for part in dumped["parts"]
            if part["part_kind"] in ("system-prompt", "instruction", "user-prompt", "text", "thinking")
        ],
    }
    legacy_hash = _digest(legacy_projection)
    segment = SegmentProvenance(0, 1, "user", "delta", legacy_hash, "test")

    prepared = prepare_provenance([message], [segment], loaded=1)

    assert prepared.records[0].content_hash == legacy_hash
    assert prepared.bound_messages == (message,)


def test_tool_return_retry_outcome_changes_hash_without_affecting_ordinary_outcomes() -> None:
    success = ModelRequest([ToolReturnPart("read", "same", tool_call_id="call", outcome="success")])
    failed = ModelRequest([ToolReturnPart("read", "same", tool_call_id="call", outcome="failed")])
    retried = ModelRequest([ToolReturnPart("read", "same", tool_call_id="call", outcome="retried")])

    assert message_content_hash(success) == message_content_hash(failed)
    assert message_content_hash(success) != message_content_hash(retried)


@pytest.mark.parametrize("tool_name", ["read", None])
def test_pre_079_serialized_retry_save_validates_against_legacy_hash(tool_name: str | None) -> None:
    old = ModelRequest(
        [legacy_retry_prompt("try again", tool_name=tool_name, tool_call_id="legacy-call")],
        metadata={DS4_KEY: "legacy-retry"},
    )
    legacy_hash = message_content_hash(old)
    record = SaveRecord.from_dict(
        {
            "version": 2,
            "session_id": "legacy-session",
            "conversation_id": "legacy-session",
            "run_id": "legacy-run",
            "step_index": 0,
            "model_id": 1,
            "quant_bits": 4,
            "ctx": 4096,
            "title": "legacy",
            "created_at": "2026-01-01T00:00:00Z",
            "last_used": "2026-01-01T00:00:00Z",
            "payload_bytes": 1,
            "tokens": 1,
            "tokens_sha256": "0" * 64,
            "segments": [
                {
                    "start": 0,
                    "end": 1,
                    "kind": "tool",
                    "key": "legacy-retry",
                    "content_hash": legacy_hash,
                    "source": "test",
                }
            ],
            "request_view": json.loads(ModelMessagesTypeAdapter.dump_json([old])),
        }
    )

    assert record.request_view is not None
    migrated = record.request_view[0]
    assert migrated.parts[0].part_kind != "retry-prompt"
    prepared = prepare_provenance(record.request_view, record.segments, loaded=1)

    assert prepared.records[0].content_hash == legacy_hash
    assert prepared.bound_messages == (migrated,)


def test_arbitrary_additional_canonical_messages_are_valid() -> None:
    canonical, request_view, segments = _valid_input()
    canonical.insert(0, _request("separate old request", "separate-old"))
    canonical.append(_response("future canonical answer", "future-answer"))

    prepared = _prepare(canonical, request_view, segments)

    assert [item.canonical_key for item in prepared.messages] == [None, "old", "live"]


def test_duplicate_view_key_fails_atomically() -> None:
    canonical, request_view, segments = _valid_input()
    original = deepcopy(request_view)
    request_view[2].metadata = {DS4_KEY: "old", DS4_CONTEXT_PAGING: "recovery", DS4_VIEW_OF: "live"}

    with pytest.raises(EngineError, match="duplicate message key"):
        _prepare(canonical, request_view, segments)

    assert request_view[0] == original[0]
    assert request_view[1] == original[1]


def test_out_of_order_segment_keys_fail() -> None:
    canonical, request_view, segments = _valid_input()
    request_view[1], request_view[2] = request_view[2], request_view[1]

    with pytest.raises(EngineError, match="out of snapshot order"):
        _prepare(canonical, request_view, segments)


def test_mismatched_segment_hash_fails() -> None:
    canonical, request_view, segments = _valid_input()
    segments[1] = SegmentProvenance(1, 2, "user", "old", "0" * 64, "test")

    with pytest.raises(EngineError, match=r"content hash.*does not match"):
        _prepare(canonical, request_view, segments)


def test_stale_hash_with_resident_instruction_parts_raises_provenance_error() -> None:
    message = ModelRequest(
        [UserPromptPart("request"), InstructionBaselinePart(instructions=[])],
        metadata={DS4_KEY: "old"},
    )
    segment = SegmentProvenance(0, 1, "user", "old", "0" * 64, "test")

    with pytest.raises(EngineError, match=r"content hash.*does not match"):
        prepare_provenance([message], [segment], loaded=1)


def test_keyed_segment_must_resolve_to_one_view_message() -> None:
    canonical, request_view, segments = _valid_input()
    del request_view[1]

    with pytest.raises(EngineError, match="absent from the snapshot"):
        _prepare(canonical, request_view, segments)


@pytest.mark.parametrize("marker", [None, "", "future", 1])
def test_malformed_paging_markers_fail(marker: object) -> None:
    canonical, request_view, segments = _valid_input()
    request_view[0].metadata = {DS4_KEY: "notice-view", DS4_CONTEXT_PAGING: marker}

    with pytest.raises(EngineError, match="paging marker"):
        _prepare(canonical, request_view, segments)


def test_notice_cannot_have_a_canonical_target() -> None:
    canonical, request_view, segments = _valid_input()
    request_view[0].metadata = {DS4_KEY: "notice-view", DS4_CONTEXT_PAGING: "notice", DS4_VIEW_OF: "old"}

    with pytest.raises(EngineError, match=r"notice.*target"):
        _prepare(canonical, request_view, segments)


@pytest.mark.parametrize("target", [None, "", "missing", 1])
def test_recovery_requires_an_existing_canonical_target(target: object) -> None:
    canonical, request_view, segments = _valid_input()
    metadata = {DS4_KEY: "live-view", DS4_CONTEXT_PAGING: "recovery"}
    if target is not None:
        metadata[DS4_VIEW_OF] = target
    request_view[2].metadata = metadata

    with pytest.raises(EngineError, match=r"recovery.*target"):
        _prepare(canonical, request_view, segments)


def test_replacement_requires_a_fresh_view_only_key() -> None:
    canonical, request_view, segments = _valid_input()
    request_view[2].metadata = {DS4_KEY: "live", DS4_CONTEXT_PAGING: "recovery", DS4_VIEW_OF: "live"}
    segments[2] = _segment(request_view[2], 2)

    with pytest.raises(EngineError, match="fresh view key"):
        _prepare(canonical, request_view, segments)


def test_unmarked_message_must_have_the_same_canonical_key_and_hash() -> None:
    canonical, request_view, segments = _valid_input()
    request_view[1] = _request("tampered", "old")
    segments[1] = _segment(request_view[1], 1)

    with pytest.raises(EngineError, match=r"unmarked view message.*canonical"):
        _prepare(canonical, request_view, segments)


def test_unmarked_message_cannot_claim_a_replacement_target() -> None:
    canonical, request_view, segments = _valid_input()
    request_view[1].metadata = {DS4_KEY: "old", DS4_VIEW_OF: "old"}

    with pytest.raises(EngineError, match=r"unmarked view message.*target"):
        _prepare(canonical, request_view, segments)


def test_duplicate_canonical_keys_fail_independently_of_segments() -> None:
    canonical, request_view, segments = _valid_input()
    canonical[1].metadata = {DS4_KEY: "old"}

    with pytest.raises(EngineError, match=r"canonical.*duplicate message key"):
        _prepare(canonical, request_view, segments)
