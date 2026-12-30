"""Atomic Mistral ``[TOOL_CALLS]``/``[ARGS]`` tool-call parser.

Tekken emits one or more adjacent calls terminated by EOS:

    [TOOL_CALLS]name[ARGS]{"argument": "value"}
    [TOOL_CALLS]other[ARGS]{}

The parser recognizes ``[TOOL_CALLS]`` only outside thinking, accumulates the
complete adjacent group as raw bytes, and parses it atomically at end of turn.
Consuming a complete JSON value keeps delimiters inside string arguments
(including source code containing another ``[TOOL_CALLS]``) literal.

The JSON body is parsed with ``json.JSONDecoder.raw_decode`` (``strict=True``)
plus small post-validators for NUL, lone surrogates, nesting depth, and
top-level duplicate/empty keys; the adjacent-call header and atomicity are kept
on bytes.
"""

import json
import re
from types import MappingProxyType
from typing import Never, override

from .base import ToolParser
from .model import Snapshot, ToolCall

_TOOL_CALLS = b"[TOOL_CALLS]"
_ARGS = b"[ARGS]"
_ASCII_SPACE = b" \t\r\n"
_MAX_DEPTH = 256
_GROUP_ERROR = "expected [TOOL_CALLS]name[ARGS] followed by one JSON object"
_MISSING_EOS = "missing end of turn after tool call"

_LEFT_BRACKET = ord("[")
_LEFT_BRACE = ord("{")

# A lone surrogate in a decoded string maps to U+FFFD; valid pairs were already
# combined by the stdlib decoder into their astral code point.
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _reject_constant(value: str) -> Never:
    raise ValueError(f"invalid JSON constant: {value}")


class _Pairs(list[tuple[str, object]]):
    """A JSON object's ordered ``(key, value)`` members, distinct from a JSON array."""


def _object_pairs(pairs: list[tuple[str, object]]) -> _Pairs:
    return _Pairs(pairs)


_DECODER = json.JSONDecoder(
    strict=True,
    parse_constant=_reject_constant,
    object_pairs_hook=_object_pairs,
)


class _Rejected(Exception):
    """Internal: a parsed Mistral argument tree failed post-validation."""


def _skip_space(data: bytes, position: int) -> int:
    while position < len(data) and data[position] in _ASCII_SPACE:
        position += 1
    return position


def _sanitize_string(text: str) -> str:
    if "\x00" in text:
        raise _Rejected
    return _SURROGATE.sub("\ufffd", text)


def _finalize(value: object, depth: int) -> object:
    """Convert ``_Pairs`` to dicts and reject NUL/surrogates/deep nesting."""
    if isinstance(value, _Pairs):
        if depth >= _MAX_DEPTH:
            raise _Rejected
        return {_sanitize_string(key): _finalize(child, depth + 1) for key, child in value}
    if isinstance(value, list):
        if depth >= _MAX_DEPTH:
            raise _Rejected
        return [_finalize(child, depth + 1) for child in value]
    if isinstance(value, str):
        return _sanitize_string(value)
    return value


def _top_level_args(value: object) -> dict[str, object]:
    """Build the top-level args object, rejecting duplicate and empty keys."""
    if not isinstance(value, _Pairs):
        raise _Rejected
    result: dict[str, object] = {}
    for raw_key, child in value:
        key = _sanitize_string(raw_key)
        if not key or key in result:
            raise _Rejected
        result[key] = _finalize(child, 0)
    return result


def _parse_call(  # noqa: PLR0911 - One return per header/decoding failure form.
    data: bytes,
    position: int,
) -> tuple[int, ToolCall] | None:
    call_start = position
    position = _skip_space(data, position)
    if not data.startswith(_TOOL_CALLS, position):
        return None
    position += len(_TOOL_CALLS)
    position = _skip_space(data, position)
    name_start = position
    while position < len(data) and data[position] != _LEFT_BRACKET and data[position] not in _ASCII_SPACE:
        position += 1
    name_end = position
    position = _skip_space(data, position)
    if name_end == name_start or not data.startswith(_ARGS, position):
        return None
    position += len(_ARGS)
    position = _skip_space(data, position)
    if position >= len(data) or data[position] != _LEFT_BRACE:
        return None
    try:
        name = data[name_start:name_end].decode("utf-8")
    except UnicodeDecodeError:
        return None
    try:
        text = data[position:].decode("utf-8")
        value, consumed = _DECODER.raw_decode(text)
    except ValueError, RecursionError:
        return None
    try:
        args = _top_level_args(value)
    except _Rejected:
        return None
    end = position + len(text[:consumed].encode("utf-8"))
    try:
        raw = data[call_start:end].decode("utf-8")
    except UnicodeDecodeError:
        return None
    return end, ToolCall(name, MappingProxyType(args), raw)


class Mistral(ToolParser):
    """Accumulate an adjacent ``[TOOL_CALLS]`` group and parse it atomically."""

    def __init__(self, think_open: bytes = b"[THINK]", think_close: bytes = b"[/THINK]") -> None:
        super().__init__(think_open, think_close)

    @override
    def _opening_forms(self) -> tuple[tuple[bytes, bool], ...]:
        return ((_TOOL_CALLS, False),)

    @override
    def _capture_family(self) -> object:
        return None

    @override
    def _restore_family(self, state: object) -> None:
        if state is not None:
            raise TypeError("Mistral requires no family state")

    @override
    def _new_fork(self) -> Mistral:
        return type(self)(think_open=self.think_open, think_close=self.think_close)

    @override
    def _start(self, implicit_invoke: bool) -> None:
        self.state = "STRUCTURAL"
        self._active = True
        self.raw.extend(_TOOL_CALLS)
        self.parse_pos = len(self.raw)

    @override
    def _parse(self) -> None:
        # Bytes accumulate in raw; the group parses once at end of turn.
        pass

    @override
    def finish(self, *, end_of_turn: bool = False) -> Snapshot:
        if self.state in ("DONE", "ERROR"):
            return self._snapshot()
        if self._active:
            self._finish_active(end_of_turn=end_of_turn)
        # A partial [TOOL_CALLS] marker is ordinary text, not an error.
        return self._snapshot()

    @override
    def _finish_active(self, *, end_of_turn: bool = False) -> None:
        self._parse_group()
        if self.state == "ERROR":
            return
        if not end_of_turn:
            self._fail(_MISSING_EOS)

    def _parse_group(self) -> None:
        data = bytes(self.raw)
        position = 0
        while True:
            position = _skip_space(data, position)
            if position >= len(data):
                break
            result = _parse_call(data, position)
            if result is None:
                self._fail(_GROUP_ERROR)
                return
            position, call = result
            self._calls.append(call)
        self.state = "DONE"

    @override
    def wants_greedy_sampling(self) -> bool:
        return False
