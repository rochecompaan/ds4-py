"""Classify current feedback and read legacy retries without exposing deprecated classes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, TypeIs, cast

from pydantic_ai import messages as _messages
from pydantic_ai.messages import RetryFeedbackPart, ToolReturnPart

if TYPE_CHECKING:
    from datetime import datetime

    from pydantic_ai.messages import ModelRequestPart


class LegacyRetryPromptPart(Protocol):
    """The fields ds4 reads from a pre-2.79 retry-prompt part."""

    content: str
    tool_name: str
    tool_call_id: str
    timestamp: datetime


def is_legacy_retry_prompt(value: object) -> TypeIs[LegacyRetryPromptPart]:
    """Match the stable serialized kind used by legacy saved histories."""
    part_kind = getattr(value, "part_kind", None)
    return isinstance(part_kind, str) and part_kind == "retry-prompt"


def is_framework_feedback(value: object) -> TypeIs[ToolReturnPart | RetryFeedbackPart | LegacyRetryPromptPart]:
    """Match tool results and output retries that continue a model turn."""
    return isinstance(value, (ToolReturnPart, RetryFeedbackPart)) or is_legacy_retry_prompt(value)


def legacy_retry_prompt(
    content: str,
    *,
    tool_name: str,
    tool_call_id: str,
    timestamp: datetime | None = None,
) -> ModelRequestPart:
    """Construct a legacy part only in fixtures for old saved histories."""
    part_type = vars(_messages)["RetryPromptPart"]
    fields: dict[str, object] = {"tool_name": tool_name, "tool_call_id": tool_call_id}
    if timestamp is not None:
        fields["timestamp"] = timestamp
    return cast("ModelRequestPart", part_type(content, **fields))


__all__ = ["LegacyRetryPromptPart", "is_framework_feedback", "is_legacy_retry_prompt", "legacy_retry_prompt"]
