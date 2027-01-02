"""Render the pinned Mellum 2.1 Hermes chat-template contract as trusted spans."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .tool_syntax.render import render_tool_call
from .tool_syntax.text import escape_tool_text

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .tool_prompt import ToolDefinition

type HermesSpan = tuple[str, bool]

TOOL_PREFIX = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
TOOL_SUFFIX = (
    "\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)
THINK_OPEN = "<think>\n"
THINK_CLOSE = "\n</think>\n\n"


@dataclass(frozen=True)
class HermesToolCall:
    """One restored assistant tool call for template history."""

    name: str
    arguments: Mapping[str, object] | str | None
    raw: str | None = None


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False, allow_nan=False)


def _tool_schema(tool: ToolDefinition) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def tool_block_spans(tools: Sequence[ToolDefinition]) -> list[HermesSpan]:
    """Return the populated template tool block, or nothing when no tools exist."""
    if not tools:
        return []
    spans: list[HermesSpan] = [(TOOL_PREFIX, True)]
    for tool in tools:
        spans.append(("\n", True))
        spans.append((_json_text(_tool_schema(tool)), False))
    spans.append((TOOL_SUFFIX, True))
    return spans


def system_spans(tools: Sequence[ToolDefinition], instructions: str | None) -> list[HermesSpan]:
    """Render the initial system turn, sharing it with the template tool block."""
    has_system = instructions is not None
    content = instructions if has_system else ""
    tool_spans = tool_block_spans(tools)
    if tool_spans:
        spans: list[HermesSpan] = [("<|im_start|>system\n", True)]
        if has_system:
            spans.extend(((content, False), ("\n\n", True)))
        spans.extend(tool_spans)
        spans.append(("<|im_end|>\n", True))
        return spans
    if has_system:
        return [("<|im_start|>system\n", True), (content, False), ("<|im_end|>\n", True)]
    return []


def role_message_spans(role: str, content: str) -> list[HermesSpan]:
    """Render one user or later system message with a plain payload."""
    name = "system" if role in ("system", "developer") else "user"
    return [(f"<|im_start|>{name}\n", True), (content, False), ("<|im_end|>\n", True)]


def tool_result_spans(results: Iterable[str]) -> list[HermesSpan]:
    """Render adjacent tool results as one user turn with one block per result."""
    texts = list(results)
    if not texts:
        return []
    spans: list[HermesSpan] = [("<|im_start|>user", True)]
    for result in texts:
        escaped = escape_tool_text(result, "</tool_response>")
        spans.extend(
            (
                ("\n<tool_response>\n", True),
                (escaped, False),
                ("\n</tool_response>", True),
            )
        )
    spans.append(("<|im_end|>\n", True))
    return spans


def message_close_spans() -> list[HermesSpan]:
    return [("<|im_end|>\n", True)]


def _tool_call_spans(call: HermesToolCall) -> list[HermesSpan]:
    markup = call.raw if call.raw is not None else render_tool_call("hermes", call.name, call.arguments)
    if markup.startswith("<tool_call>") and markup.endswith("</tool_call>"):
        inner = markup[len("<tool_call>") : -len("</tool_call>")]
        return [("<tool_call>", True), (inner, False), ("</tool_call>", True)]
    return [(markup, False)]


def _assistant_content(content: str, reasoning_content: str | None) -> tuple[str, str, str]:
    """Return emitted content, reasoning, and the template content truthiness."""
    if reasoning_content is not None:
        return content, reasoning_content, content
    if "</think>" in content:
        reasoning = content.split("</think>", maxsplit=1)[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        body = content.rsplit("</think>", maxsplit=1)[-1].lstrip("\n")
        return body, reasoning, body
    return content, "", content


def assistant_spans(
    content: str,
    reasoning_content: str | None = None,
    tool_calls: Sequence[HermesToolCall] = (),
    *,
    retain_reasoning: bool = False,
    include_frame: bool = True,
) -> list[HermesSpan]:
    """Render one assistant turn with template think-block and tool-call framing."""
    body, reasoning, content_for_newline = _assistant_content(content, reasoning_content)
    spans: list[HermesSpan] = [("<|im_start|>assistant\n", True)] if include_frame else []
    if retain_reasoning and reasoning:
        spans.extend(
            (
                (THINK_OPEN, True),
                (reasoning.strip("\n"), False),
                (THINK_CLOSE, True),
            )
        )
        emitted = body.lstrip("\n")
    else:
        emitted = body
    spans.append((emitted, False))
    for index, call in enumerate(tool_calls):
        if index == 0:
            if content_for_newline:
                spans.append(("\n", True))
        else:
            spans.append(("\n", True))
        spans.extend(_tool_call_spans(call))
    if include_frame:
        spans.append(("<|im_end|>\n", True))
    return spans
