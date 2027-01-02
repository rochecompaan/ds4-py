"""Load copied Mellum 2.1 authority fixtures and build model-free prompts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FakeNative
from ds4py.engine.prompt import PromptBuilder
from ds4py.engine.session import Engine
from ds4py.engine.tool_prompt import ToolDefinition

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "mellum2_1_thinking"


def load_meta() -> dict[str, Any]:
    return dict(json.loads((FIXTURE_ROOT / "cases.json").read_text(encoding="utf-8"))["meta"])


def load_cases() -> dict[str, dict[str, Any]]:
    document = json.loads((FIXTURE_ROOT / "cases.json").read_text(encoding="utf-8"))
    return dict(document["cases"])


def load_expected() -> dict[str, dict[str, Any]]:
    document = json.loads((FIXTURE_ROOT / "expected.json").read_text(encoding="utf-8"))
    return dict(document["expected"])


def load_registries() -> dict[str, list[dict[str, Any]]]:
    document = json.loads((FIXTURE_ROOT / "tool_registries.json").read_text(encoding="utf-8"))
    return dict(document["registries"])


def load_history() -> dict[str, Any]:
    return dict(json.loads((FIXTURE_ROOT / "history.json").read_text(encoding="utf-8")))


def load_hermes() -> dict[str, Any]:
    return dict(json.loads((FIXTURE_ROOT / "hermes.json").read_text(encoding="utf-8")))


def tool_definitions(registry_name: str) -> list[ToolDefinition]:
    return [
        ToolDefinition(
            item["function"]["name"],
            item["function"]["description"],
            item["function"]["parameters"],
        )
        for item in load_registries()[registry_name]
    ]


def mellum_info() -> Any:
    return replace(
        FakeNative()._info,
        family="hermes",
        is_qwen4=True,
        is_mellum=True,
        is_qwen4_35b=False,
    )


def mellum_engine(*, think: int = ThinkMode.NONE) -> Engine:
    return ds4py.open("f.gguf", ctx=8192, think=think, native=FakeNative(info=mellum_info()))


def _tool_call_part(call: dict[str, Any], index: int) -> ToolCallPart:
    function = call["function"]
    return ToolCallPart(
        function["name"],
        function.get("arguments", {}),
        tool_call_id=call.get("id", f"call_{index}"),
    )


def fixture_messages(case: dict[str, Any]) -> tuple[str | None, list[ModelMessage]]:
    messages = case["request"]["messages"]
    instructions: str | None = None
    start = 0
    if messages and messages[0]["role"] == "system":
        content = messages[0]["content"]
        assert isinstance(content, str)
        instructions = content
        start = 1
    canonical: list[ModelMessage] = []
    index = start
    call_index = 0
    call_names: dict[str, str] = {}
    while index < len(messages):
        message = messages[index]
        role = message["role"]
        if role == "user":
            canonical.append(ModelRequest([UserPromptPart(message["content"])]))
            index += 1
        elif role == "assistant":
            parts: list[Any] = []
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str):
                parts.append(ThinkingPart(reasoning))
            content = message.get("content")
            if isinstance(content, str) and content:
                parts.append(TextPart(content))
            for call in message.get("tool_calls", ()):
                call_index += 1
                part = _tool_call_part(call, call_index)
                call_names[part.tool_call_id] = part.tool_name
                parts.append(part)
            canonical.append(ModelResponse(parts))
            index += 1
        elif role == "tool":
            returns: list[Any] = []
            while index < len(messages) and messages[index]["role"] == "tool":
                tool_message = messages[index]
                tool_call_id = tool_message.get("tool_call_id", f"call_{index}")
                returns.append(
                    ToolReturnPart(
                        call_names.get(tool_call_id, "unknown"),
                        tool_message["content"],
                        tool_call_id=tool_call_id,
                    )
                )
                index += 1
            canonical.append(ModelRequest(returns))
        elif role == "system":
            canonical.append(ModelRequest([SystemPromptPart(message["content"])]))
            index += 1
        else:
            raise AssertionError(f"unsupported fixture role: {role!r}")
    return instructions, canonical


def prepare_fixture(engine: Engine, case: dict[str, Any]) -> list[int]:
    from ds4py.binding import MessageBinder

    instructions, messages = fixture_messages(case)
    definitions = tool_definitions(case["request"]["tool_registry"])
    session = engine.session()
    MessageBinder(session).prepare(messages, tools=definitions, instructions=instructions)
    tokens = list(session.transcript.tokens)
    if case["request"]["add_generation_prompt"]:
        tokens.extend(PromptBuilder(engine).assistant_prefix(session.transcript.tokens))
    return tokens


def decode(engine: Engine, tokens: list[int] | tuple[int, ...]) -> bytes:
    return b"".join(engine.token_text(token) for token in tokens)


def text_metadata(text: str) -> dict[str, object]:
    encoded = text.encode("utf-8")
    return {
        "chars": len(text),
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def think_for_case(case: dict[str, Any]) -> int:
    enabled = case["request"]["chat_template_kwargs"].get("enable_thinking", True)
    return ThinkMode.HIGH if enabled else ThinkMode.NONE
