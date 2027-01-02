"""Classify current feedback and read legacy retries without exposing deprecated classes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, TypeIs, cast

from pydantic_ai import messages as _messages
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    RetryFeedbackPart,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)

from ds4py.message_metadata import DS4_LEGACY_RETRY

if TYPE_CHECKING:
    from datetime import datetime

    from pydantic_ai.messages import ModelMessage, ModelRequestPart


class LegacyRetryPromptPart(Protocol):
    """The fields ds4 reads from a pre-2.79 retry-prompt part."""

    content: object
    tool_name: str | None
    tool_call_id: str
    timestamp: datetime


def is_legacy_retry_prompt(value: object) -> TypeIs[LegacyRetryPromptPart]:
    """Match the stable serialized kind used by legacy saved histories."""
    part_kind = getattr(value, "part_kind", None)
    return isinstance(part_kind, str) and part_kind == "retry-prompt"


def is_framework_feedback(value: object) -> TypeIs[ToolReturnPart | RetryFeedbackPart | LegacyRetryPromptPart]:
    """Match tool results and output retries that continue a model turn."""
    return isinstance(value, (ToolReturnPart, RetryFeedbackPart)) or is_legacy_retry_prompt(value)


def is_framework_added_part(part: object) -> bool:
    """Whether Pydantic AI added a transient framing part to a prepared request."""
    from pydantic_ai.models import _FrameworkAdded  # noqa: PLC0415

    return isinstance(part, _FrameworkAdded)


def retry_feedback_wire_parts(part: RetryFeedbackPart) -> tuple[str, str]:
    """Return the projection kind and text Pydantic AI prepares for retry feedback."""
    from pydantic_ai.models import _retry_feedback_speaks_for_the_harness  # noqa: PLC0415

    text = part.model_response()
    if _retry_feedback_speaks_for_the_harness(part):
        return "system-prompt", text
    return "user-prompt", text


def capability_wire_parts(part: InstructionCapabilityPart) -> tuple[SystemPromptPart | UserPromptPart, ...]:
    """Return the system and user parts Pydantic AI prepares for a capability."""
    from pydantic_ai.models import render_capability_part  # noqa: PLC0415

    return tuple(render_capability_part(part).parts)


def instruction_state_wire_messages(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Render instruction changes with the same history state as Pydantic AI."""
    from pydantic_ai.models import _has_instruction_state, _project_instruction_state  # noqa: PLC0415

    if not _has_instruction_state(messages):
        return list(messages)
    return _project_instruction_state(messages, inline_system=True, prefix=None)


def legacy_retry_prompt(
    content: str,
    *,
    tool_name: str | None,
    tool_call_id: str,
    timestamp: datetime | None = None,
) -> ModelRequestPart:
    """Construct a legacy part only in fixtures for old saved histories."""
    part_type = vars(_messages)["RetryPromptPart"]
    fields: dict[str, object] = {"tool_name": tool_name, "tool_call_id": tool_call_id}
    if timestamp is not None:
        fields["timestamp"] = timestamp
    return cast("ModelRequestPart", part_type(content, **fields))


def preserve_legacy_retry_metadata(messages: Sequence[ModelMessage], raw_messages: object) -> None:
    """Retain old retry projections that 2.79 changes during stored-history migration."""
    if not isinstance(raw_messages, Sequence) or isinstance(raw_messages, (str, bytes, bytearray)):
        return
    for message, raw_message in zip(messages, raw_messages, strict=False):
        if not isinstance(raw_message, Mapping):
            continue
        raw_parts = raw_message.get("parts")
        if not isinstance(raw_parts, Sequence) or isinstance(raw_parts, (str, bytes, bytearray)):
            continue
        legacy: dict[str, dict[str, object]] = {}
        for index, raw_part in enumerate(raw_parts):
            if not isinstance(raw_part, Mapping) or raw_part.get("part_kind") != "retry-prompt":
                continue
            tool_name = raw_part.get("tool_name")
            tool_call_id = raw_part.get("tool_call_id")
            if (isinstance(tool_name, str) or tool_name is None) and isinstance(tool_call_id, str):
                legacy[str(index)] = {
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                    "content": raw_part.get("content"),
                }
        if legacy:
            metadata = dict(message.metadata or {})
            metadata[DS4_LEGACY_RETRY] = legacy
            message.metadata = metadata


__all__ = [
    "LegacyRetryPromptPart",
    "capability_wire_parts",
    "instruction_state_wire_messages",
    "is_framework_added_part",
    "is_framework_feedback",
    "is_legacy_retry_prompt",
    "legacy_retry_prompt",
    "preserve_legacy_retry_metadata",
    "retry_feedback_wire_parts",
]
