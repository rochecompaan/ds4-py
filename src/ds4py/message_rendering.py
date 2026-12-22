"""Render canonical harness messages into engine token segments."""

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, TypeIs, cast

from pydantic_ai.messages import (
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from ds4py._pydantic_ai_compat import LegacyRetryPromptPart, is_legacy_retry_prompt
from ds4py.engine.chat_markers import chat_markers
from ds4py.engine.prompt import PromptBuilder, RenderedSegment
from ds4py.engine.tool_syntax.render import render_tool_call
from ds4py.engine.vision import parts_of
from ds4py.errors import VisionUnsupported
from ds4py.media import contains_image, tool_chat_parts, user_chat_parts
from ds4py.message_metadata import DS4_SAMPLED, DS4_SOURCE

if TYPE_CHECKING:
    from ds4py.engine.session import Engine
    from ds4py.engine.transcript import Segment, TranscriptView
    from ds4py.engine.vision import ChatPart, VisionImage, VisionSpan

DSML_FAMILIES = ("deepseek4", "deepseek41")


class RenderTarget(Protocol):
    @property
    def transcript(self) -> TranscriptView: ...

    def append_tokens(
        self,
        tokens: Sequence[int],
        kind: str,
        meta: Mapping[str, object] | None = None,
    ) -> Segment: ...

    def append_vision_spans(self, spans: Sequence[VisionSpan]) -> None: ...

    def append_vision_images(self, images: Sequence[VisionImage]) -> None: ...


def stable_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Mapping) or (isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value)


def _is_sampled(message: ModelResponse) -> bool:
    return bool((message.metadata or {}).get(DS4_SOURCE) == "sampled")


def _content_parts(message: ModelResponse) -> list[object]:
    return [part for part in message.parts if not isinstance(part, (TextPart, ThinkingPart)) or part.content]


def _is_item_sequence(value: object) -> TypeIs[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _is_token_id(value: object) -> TypeIs[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _last_subsequence_index(haystack: Sequence[int], needle: Sequence[int]) -> int:
    for index in range(len(haystack) - len(needle), -1, -1):
        if haystack[index : index + len(needle)] == needle:
            return index
    return -1


def _dsml_calls_tag(family: str) -> str:
    return " calls" if family == "deepseek41" else "tool_calls"


def _recorded_sampled_segments(
    message: ModelResponse,
    content_hash: str,
) -> list[RenderedSegment] | None:
    """Return exact sampled IDs when they still belong to this response content."""
    record = (message.metadata or {}).get(DS4_SAMPLED)
    if record is None:
        return None
    if not isinstance(record, Mapping):
        raise ValueError("sampled response record must be a mapping")
    if record.get("content_hash") != content_hash:
        return None
    raw_segments = record.get("segments")
    if not _is_item_sequence(raw_segments):
        raise ValueError("sampled response segments must be a sequence")
    segments = []
    for raw_segment in raw_segments:
        if not isinstance(raw_segment, Mapping):
            raise ValueError("sampled response segment must be a mapping")
        kind = raw_segment.get("kind")
        if kind not in {"assistant", "eos"}:
            raise ValueError("sampled response segment kind must be assistant or eos")
        raw_tokens = raw_segment.get("tokens")
        if not _is_item_sequence(raw_tokens):
            raise ValueError("sampled response segment tokens must be a sequence")
        if not all(_is_token_id(token) for token in raw_tokens):
            raise ValueError("sampled response token IDs must be non-negative integers")
        tokens = list(cast("Sequence[int]", raw_tokens))
        segments.append(RenderedSegment(kind, tokens))
    return segments


def _retry_text(part: LegacyRetryPromptPart | RetryFeedbackPart | ToolReturnPart) -> str:
    text = stable_text(part.content)
    return text if text.startswith("Tool error:") else "Tool error: " + text


class MessageRenderer:
    """Render one message history without owning prefix-binding state."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def _require_vision_encoder(self) -> None:
        if not self.engine.has_vision_encoder():
            raise VisionUnsupported("image input requires M5 vision support")

    def request_segments(  # noqa: C901, PLR0915 - Message-part rendering handles every harness request part.
        self,
        builder: PromptBuilder,
        prefix: Sequence[int],
        message: ModelRequest,
    ) -> list[RenderedSegment]:
        segments: list[RenderedSegment] = []

        def append(role: str, text: str) -> None:
            nonlocal prefix
            tokens = builder.message(prefix, role, text)
            if tokens:
                segments.append(RenderedSegment(role, tokens))
                prefix = (*prefix, *tokens)

        def append_results(results: list[str]) -> None:
            nonlocal prefix
            tokens = builder.tool_results(prefix, results)
            if tokens:
                segments.append(RenderedSegment("tool", tokens))
                prefix = (*prefix, *tokens)

        def append_parts(role: str, chat_parts: Sequence[ChatPart]) -> None:
            nonlocal prefix
            text_parts, images = parts_of(chat_parts)
            if not images:
                tokens = builder.message(prefix, role, text_parts[0])
                if tokens:
                    segments.append(RenderedSegment(role, tokens))
                    prefix = (*prefix, *tokens)
                return
            self._require_vision_encoder()
            tokens, spans = builder.multimodal_render(prefix, role, text_parts, images)
            if tokens:
                segments.append(RenderedSegment(role, tokens, spans, images))
                prefix = (*prefix, *tokens)

        parts = list(message.parts)
        index = 0
        while index < len(parts):
            part = parts[index]
            if isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
                # Framework bookkeeping: the request's ``instructions`` carry the
                # prefix these parts describe, and no model is sent them.
                index += 1
            elif isinstance(part, (SystemPromptPart, InstructionPart)):
                append("system", part.content)
                index += 1
            elif isinstance(part, UserPromptPart):
                if isinstance(part.content, str):
                    append("user", part.content)
                else:
                    append_parts("user", user_chat_parts(part.content))
                index += 1
            else:
                group: list[object] = []
                has_image = False
                while index < len(parts) and (
                    isinstance(parts[index], (ToolReturnPart, RetryFeedbackPart))
                    or is_legacy_retry_prompt(parts[index])
                ):
                    current = parts[index]
                    if isinstance(current, ToolReturnPart) and current.outcome != "retried":
                        has_image = has_image or contains_image(current.content)
                    group.append(current)
                    index += 1
                if has_image:
                    append_parts("tool", self._tool_group_parts(group))
                else:
                    results = [
                        f"Tool result {position} ({current.tool_name}):\n{stable_text(current.content)}"
                        if isinstance(current, ToolReturnPart) and current.outcome != "retried"
                        else _retry_text(cast("LegacyRetryPromptPart | RetryFeedbackPart | ToolReturnPart", current))
                        for position, current in enumerate(group, start=1)
                    ]
                    append_results(results)
        return segments

    @staticmethod
    def _tool_group_parts(group: Sequence[object]) -> list[ChatPart]:
        """Build ordered text/image chat parts for one image-containing tool group."""
        combined: list[ChatPart] = []
        counter = 0
        for current in group:
            if combined:
                combined.append("\n\n")
            if isinstance(current, ToolReturnPart) and current.outcome != "retried":
                counter += 1
                label = f"Tool result {counter} ({current.tool_name}):\n"
                decoded = list(tool_chat_parts(current.content))
                if decoded and isinstance(decoded[0], str):
                    combined.append(label + decoded[0])
                    combined.extend(decoded[1:])
                else:
                    combined.append(label)
                    combined.extend(decoded)
            else:
                combined.append(
                    _retry_text(cast("LegacyRetryPromptPart | RetryFeedbackPart | ToolReturnPart", current))
                )
        return combined

    def _dsml_calls(self, parts: Sequence[ToolCallPart], sampled: bool) -> str:
        family = self.engine.info.family
        calls = _dsml_calls_tag(family)
        stanzas = []
        for part in parts:
            details = part.provider_details or {}
            raw = details.get("ds4py.raw")
            if sampled and isinstance(raw, str):
                stanzas.append(raw)
                continue
            markup = render_tool_call(family, part.tool_name, part.args)
            stanzas.append("\n".join(markup.split("\n")[1:-1]))
        return f"<｜DSML｜{calls}>\n{'\n'.join(stanzas)}\n</｜DSML｜{calls}>"

    @staticmethod
    def _append_call_markup(
        spans: list[tuple[str, bool]],
        family: str,
        markup: str,
    ) -> None:
        if family == "hermes" and any(text for text, _ in spans):
            spans.append(("\n", True))
        if family == "mistral5":
            # ``[TOOL_CALLS]name[ARGS]{json}``: only the delimiters are trusted
            # control tokens; the name and JSON payload stay plain text so an
            # embedded ``[TOOL_CALLS]`` inside a string cannot become a token.
            split = markup.index("[ARGS]", len("[TOOL_CALLS]"))
            name = markup[len("[TOOL_CALLS]") : split]
            spans.append(("[TOOL_CALLS]", True))
            spans.append((name, False))
            spans.append(("[ARGS]", True))
            spans.append((markup[split + len("[ARGS]") :], False))
            return
        spans.append((markup, True))

    @staticmethod
    def _sampled_thinking_spans(content: str, family: str) -> tuple[list[tuple[str, bool]], bool]:
        if family == "hermes":
            return [("<think>\n", True), (content, False), ("\n</think>\n\n", True)], False
        return [(content, True)], True

    def _response_text(self, parts: Sequence[object], index: int, sampled: bool) -> str:
        """Keep a sampled DSML opener only in the tool-call group that owns it."""
        text = cast("TextPart", parts[index]).content
        family = self.engine.info.family
        follows_tool_call = (
            sampled
            and family in DSML_FAMILIES
            and index + 1 < len(parts)
            and isinstance(parts[index + 1], ToolCallPart)
        )
        if not follows_tool_call:
            return text
        calls = _dsml_calls_tag(family)
        return text.removesuffix(f"<｜DSML｜{calls}>")

    @staticmethod
    def _assistant_prefix(
        builder: PromptBuilder,
        prefix: Sequence[int],
        parts: Sequence[object],
        sampled: bool,
    ) -> tuple[list[int], bool]:
        """Return the native assistant opener and whether it leaves thinking open."""
        if not sampled:
            return [], False
        assistant_prefix = builder.assistant_prefix(prefix)
        markers = chat_markers(builder.engine.info)
        think_open = builder.engine.tokenize(markers.think_open.decode(), rendered=True)
        think_close = builder.engine.tokenize(markers.think_close.decode(), rendered=True)
        opens_thinking = _last_subsequence_index(assistant_prefix, think_open) > _last_subsequence_index(
            assistant_prefix, think_close
        )
        in_thinking = opens_thinking and bool(parts) and not isinstance(parts[0], ThinkingPart)
        return assistant_prefix, in_thinking

    @staticmethod
    def _assistant_end(builder: PromptBuilder, message: ModelResponse, sampled: bool) -> list[int]:
        """Reproduce the absent native EOS on a length-capped sampled response."""
        if sampled and message.finish_reason == "length":
            return []
        return builder.append_assistant_end()

    def _recorded_response_segments(
        self,
        builder: PromptBuilder,
        prefix: Sequence[int],
        message: ModelResponse,
        content_hash: str,
    ) -> list[RenderedSegment] | None:
        if not _is_sampled(message):
            return None
        recorded = _recorded_sampled_segments(message, content_hash)
        if recorded is None:
            return None
        parts = _content_parts(message)
        assistant_prefix, _ = self._assistant_prefix(builder, prefix, parts, sampled=True)
        return [RenderedSegment("assistant_prefix", assistant_prefix), *recorded]

    def response_segments(  # noqa: PLR0915 - Response rendering handles every message-part family.
        self,
        builder: PromptBuilder,
        prefix: Sequence[int],
        message: ModelResponse,
    ) -> list[RenderedSegment]:
        spans: list[tuple[str, bool]] = []
        sampled = _is_sampled(message)
        family = self.engine.info.family
        markers = chat_markers(self.engine.info)
        parts = _content_parts(message)
        assistant_prefix, in_thinking = self._assistant_prefix(builder, prefix, parts, sampled)

        def close_thinking() -> None:
            nonlocal in_thinking
            if sampled and in_thinking:
                spans.append((markers.think_close.decode(), True))
                in_thinking = False

        index = 0
        while index < len(parts):
            part = parts[index]
            if isinstance(part, TextPart):
                close_thinking()
                spans.append((self._response_text(parts, index, sampled), sampled))
                index += 1
            elif isinstance(part, ThinkingPart):
                if sampled:
                    thinking_spans, in_thinking = self._sampled_thinking_spans(part.content, family)
                    spans.extend(thinking_spans)
                else:
                    spans.extend(
                        (
                            (markers.think_open.decode(), True),
                            (part.content, False),
                            (markers.think_close.decode(), True),
                        )
                    )
                index += 1
            elif family in DSML_FAMILIES:
                close_thinking()
                end = index
                while end < len(parts) and isinstance(parts[end], ToolCallPart):
                    end += 1
                tool_parts = [part for part in parts[index:end] if isinstance(part, ToolCallPart)]
                if len(tool_parts) != end - index:
                    raise AssertionError("DSML tool-call group contains a non-tool part")
                spans.append((self._dsml_calls(tool_parts, sampled), True))
                index = end
            else:
                close_thinking()
                if not isinstance(part, ToolCallPart):
                    raise AssertionError("tool-only message part expected")
                details = part.provider_details or {}
                raw = details.get("ds4py.raw")
                markup = (
                    raw
                    if sampled and isinstance(raw, str)
                    else render_tool_call(
                        family,
                        part.tool_name,
                        part.args,
                    )
                )
                self._append_call_markup(spans, family, markup)
                index += 1
        if sampled:
            body = []
            for text, rendered in spans:
                if text:
                    body.extend(builder.engine.tokenize(text, rendered=rendered))
            segments = [
                RenderedSegment("assistant_prefix", assistant_prefix),
                RenderedSegment("assistant", body),
            ]
        else:
            segments = [
                RenderedSegment(
                    "assistant",
                    builder.restored_assistant(prefix, spans),
                )
            ]
        end = self._assistant_end(builder, message, sampled)
        if end:
            segments.append(RenderedSegment("eos", end))
        return segments

    def append(
        self,
        target: RenderTarget,
        message: ModelMessage,
        key: str,
        content_hash: str,
    ) -> tuple[int, int]:
        """Append one message and return its start and end token positions."""
        start = len(target.transcript)
        builder = PromptBuilder(self.engine)
        if isinstance(message, ModelRequest):
            segments = self.request_segments(builder, target.transcript.tokens, message)
        else:
            segments = self._recorded_response_segments(builder, target.transcript.tokens, message, content_hash)
            if segments is None:
                segments = self.response_segments(builder, target.transcript.tokens, message)
        meta = {"key": key, "content_hash": content_hash, "source": "rendered"}
        sampled = isinstance(message, ModelResponse) and _is_sampled(message)
        for segment in segments:
            if segment.tokens:
                segment_meta = None if sampled and segment.kind == "assistant_prefix" else meta
                target.append_tokens(segment.tokens, segment.kind, segment_meta)
                if segment.vision_spans:
                    target.append_vision_spans(segment.vision_spans)
                if segment.vision_images:
                    target.append_vision_images(segment.vision_images)
        return start, len(target.transcript)

    def preflight(self, messages: Iterable[ModelMessage]) -> None:
        family = self.engine.info.family
        for message in messages:
            if not isinstance(message, ModelResponse):
                continue
            sampled = _is_sampled(message)
            saw_call = separated = False
            for part in message.parts:
                if isinstance(part, TextPart):
                    separated = separated or (saw_call and bool(part.content))
                    continue
                if not isinstance(part, ToolCallPart):
                    continue
                if separated:
                    raise ValueError("cannot restore a tool call after ordinary text following a call")
                saw_call = True
                details = part.provider_details or {}
                if sampled and isinstance(details.get("ds4py.raw"), str):
                    continue
                render_tool_call(family, part.tool_name, part.args)
