"""Prove instruction capability parts render and validate like instruction text."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelRequest,
    OperatorSource,
    OperatorText,
    UserPromptPart,
)

from ds4py.binding_provenance import message_content_hash, validate_messages
from ds4py.message_rendering import MessageRenderer

if TYPE_CHECKING:
    from ds4py.engine.prompt import PromptBuilder


@dataclass(kw_only=True)
class _WrapUpPart(InstructionCapabilityPart, namespace="test", name="wrap_up"):
    pass


def test_instruction_capability_part_validates_and_hashes() -> None:
    part = _WrapUpPart(
        content=OperatorText("Wrap up now."),
        source=OperatorSource(),
        scope="request",
    )
    message = ModelRequest(parts=[part, UserPromptPart("Finish the task.")])

    validate_messages([message])

    assert message_content_hash(message)


def test_instruction_capability_part_renders_as_system_text() -> None:
    part = _WrapUpPart(
        content=OperatorText("Wrap up now."),
        source=OperatorSource(),
        scope="request",
    )
    message = ModelRequest(parts=[part])
    rendered: list[tuple[str, str]] = []

    class _Builder:
        def message(self, prefix: tuple[int, ...], role: str, text: str) -> tuple[int, ...]:
            rendered.append((role, text))
            return (len(prefix) + 1,)

    renderer = object.__new__(MessageRenderer)
    segments = renderer.request_segments(cast("PromptBuilder", _Builder()), (), message)

    assert rendered == [("system", "Wrap up now.")]
    assert [segment.kind for segment in segments] == ["system"]
