"""Atomic Mistral ``[TOOL_CALLS]``/``[ARGS]`` tool-call parser.

Tekken emits one or more adjacent calls terminated by EOS:

    [TOOL_CALLS]name[ARGS]{"argument": "value"}
    [TOOL_CALLS]other[ARGS]{}

The parser recognizes ``[TOOL_CALLS]`` only outside thinking, accumulates the
complete adjacent group as raw bytes, and parses it atomically at end of turn.
Consuming a complete JSON value keeps delimiters inside string arguments
(including source code containing another ``[TOOL_CALLS]``) literal.
"""

from types import MappingProxyType
from typing import override

from .base import ToolParser
from .model import Snapshot, ToolCall

_TOOL_CALLS = b"[TOOL_CALLS]"
_ARGS = b"[ARGS]"
_ASCII_SPACE = b" \t\r\n"
_MAX_DEPTH = 256
_GROUP_ERROR = "expected [TOOL_CALLS]name[ARGS] followed by one JSON object"
_MISSING_EOS = "missing end of turn after tool call"

_QUOTE = ord('"')
_BACKSLASH = ord("\\")
_LEFT_BRACKET = ord("[")
_RIGHT_BRACKET = ord("]")
_LEFT_BRACE = ord("{")
_RIGHT_BRACE = ord("}")
_COLON = ord(":")
_COMMA = ord(",")
_MINUS = ord("-")
_DOT = ord(".")
_PLUS = ord("+")
_ZERO = ord("0")
_NINE = ord("9")
_LOWERCASE_A = ord("a")
_LOWERCASE_F = ord("f")
_UPPERCASE_A = ord("A")
_UPPERCASE_F = ord("F")
_LOWERCASE_E = ord("e")
_UPPERCASE_E = ord("E")
_LOWERCASE_U = ord("u")

_CONTROL_MAX = 0x1F
_MAX_CODEPOINT = 0x10FFFF
_HIGH_SURROGATE_FIRST = 0xD800
_HIGH_SURROGATE_LAST = 0xDBFF
_LOW_SURROGATE_FIRST = 0xDC00
_LOW_SURROGATE_LAST = 0xDFFF
_REPLACEMENT_CHAR = 0xFFFD
_UTF8_ONE_BYTE_MAX = 0x7F
_UTF8_TWO_BYTE_MAX = 0x7FF
_UTF8_THREE_BYTE_MAX = 0xFFFF

_ESCAPES = {
    ord('"'): ord('"'),
    ord("\\"): ord("\\"),
    ord("/"): ord("/"),
    ord("b"): 0x08,
    ord("f"): 0x0C,
    ord("n"): 0x0A,
    ord("r"): 0x0D,
    ord("t"): 0x09,
}


def _skip_space(data: bytes, position: int) -> int:
    while position < len(data) and data[position] in _ASCII_SPACE:
        position += 1
    return position


def _hex4(data: bytes, position: int) -> int | None:
    if position + 4 > len(data):
        return None
    value = 0
    for index in range(position, position + 4):
        byte = data[index]
        if _ZERO <= byte <= _NINE:
            digit = byte - _ZERO
        elif _LOWERCASE_A <= byte <= _LOWERCASE_F:
            digit = byte - _LOWERCASE_A + 10
        elif _UPPERCASE_A <= byte <= _UPPERCASE_F:
            digit = byte - _UPPERCASE_A + 10
        else:
            return None
        value = (value << 4) | digit
    return value


def _utf8_put(out: bytearray, codepoint: int) -> None:
    if codepoint > _MAX_CODEPOINT or _HIGH_SURROGATE_FIRST <= codepoint <= _LOW_SURROGATE_LAST:
        codepoint = _REPLACEMENT_CHAR
    if codepoint <= _UTF8_ONE_BYTE_MAX:
        out.append(codepoint)
    elif codepoint <= _UTF8_TWO_BYTE_MAX:
        out.append(0xC0 | (codepoint >> 6))
        out.append(0x80 | (codepoint & 0x3F))
    elif codepoint <= _UTF8_THREE_BYTE_MAX:
        out.append(0xE0 | (codepoint >> 12))
        out.append(0x80 | ((codepoint >> 6) & 0x3F))
        out.append(0x80 | (codepoint & 0x3F))
    else:
        out.append(0xF0 | (codepoint >> 18))
        out.append(0x80 | ((codepoint >> 12) & 0x3F))
        out.append(0x80 | ((codepoint >> 6) & 0x3F))
        out.append(0x80 | (codepoint & 0x3F))


def _append_escape(  # noqa: PLR0911 - Each escape/error form has one early return.
    data: bytes,
    position: int,
    out: bytearray,
) -> int | None:
    """Append the escape at ``position`` (its backslash); return the next position."""
    if position + 1 >= len(data):
        return None
    escape = data[position + 1]
    if escape != _LOWERCASE_U:
        mapped = _ESCAPES.get(escape)
        if mapped is None:
            return None
        out.append(mapped)
        return position + 2
    codepoint = _hex4(data, position + 2)
    if codepoint is None:
        return None
    position += 6
    if codepoint == 0:
        # Neither tool APIs nor request strings can represent embedded NUL.
        return None
    if _HIGH_SURROGATE_FIRST <= codepoint <= _HIGH_SURROGATE_LAST and _surrogate_pair_ahead(data, position):
        low = _hex4(data, position + 2)
        if low is None:
            return None
        if _LOW_SURROGATE_FIRST <= low <= _LOW_SURROGATE_LAST:
            codepoint = 0x10000 + ((codepoint - _HIGH_SURROGATE_FIRST) << 10) + (low - _LOW_SURROGATE_FIRST)
            position += 6
    _utf8_put(out, codepoint)
    return position


def _surrogate_pair_ahead(data: bytes, position: int) -> bool:
    return position + 1 < len(data) and data[position] == _BACKSLASH and data[position + 1] == _LOWERCASE_U


def _json_string(data: bytes, position: int) -> tuple[int, str] | None:
    """Decode a JSON string at ``position`` (its opening quote), per ds4_json.h."""
    if position >= len(data) or data[position] != _QUOTE:
        return None
    position += 1
    out = bytearray()
    while True:
        if position >= len(data):
            return None
        byte = data[position]
        if byte == _QUOTE:
            try:
                return position + 1, out.decode("utf-8")
            except UnicodeDecodeError:
                return None
        if byte <= _CONTROL_MAX:
            return None
        if byte != _BACKSLASH:
            out.append(byte)
            position += 1
            continue
        after = _append_escape(data, position, out)
        if after is None:
            return None
        position = after


def _json_number(  # noqa: PLR0912 - Number grammar + the oversized-int guard are one decision tree.
    data: bytes,
    position: int,
) -> tuple[int, object] | None:
    start = position
    if position < len(data) and data[position] == _MINUS:
        position += 1
    if position < len(data) and data[position] == _ZERO:
        position += 1
    elif position < len(data) and _ZERO < data[position] <= _NINE:
        position += 1
        while position < len(data) and _ZERO <= data[position] <= _NINE:
            position += 1
    else:
        return None
    is_float = False
    if position < len(data) and data[position] == _DOT:
        is_float = True
        position += 1
        if position >= len(data) or not _ZERO <= data[position] <= _NINE:
            return None
        while position < len(data) and _ZERO <= data[position] <= _NINE:
            position += 1
    if position < len(data) and data[position] in (_LOWERCASE_E, _UPPERCASE_E):
        is_float = True
        position += 1
        if position < len(data) and data[position] in (_PLUS, _MINUS):
            position += 1
        if position >= len(data) or not _ZERO <= data[position] <= _NINE:
            return None
        while position < len(data) and _ZERO <= data[position] <= _NINE:
            position += 1
    text = data[start:position].decode("ascii")
    try:
        return position, float(text) if is_float else int(text)
    except ValueError:
        # int()/float() can reject out-of-range spellings; treat them as an
        # invalid number so the group parses to the standard JSON error.
        return None


def _json_object(  # noqa: PLR0911 - Distinct exits for each member boundary/error.
    data: bytes,
    position: int,
    depth: int,
) -> tuple[int, dict[str, object]] | None:
    if depth >= _MAX_DEPTH:
        return None
    position += 1  # '{'
    position = _skip_space(data, position)
    if position < len(data) and data[position] == _RIGHT_BRACE:
        return position + 1, {}
    result: dict[str, object] = {}
    while True:
        key_result = _json_string(data, position)
        if key_result is None:
            return None
        position, key = key_result
        position = _skip_space(data, position)
        if position >= len(data) or data[position] != _COLON:
            return None
        position += 1
        value_result = _json_value(data, position, depth + 1)
        if value_result is None:
            return None
        position, value = value_result
        result[key] = value
        position = _skip_space(data, position)
        if position < len(data) and data[position] == _RIGHT_BRACE:
            return position + 1, result
        if position >= len(data) or data[position] != _COMMA:
            return None
        position += 1
        position = _skip_space(data, position)


def _json_array(data: bytes, position: int, depth: int) -> tuple[int, list[object]] | None:
    if depth >= _MAX_DEPTH:
        return None
    position += 1  # '['
    position = _skip_space(data, position)
    if position < len(data) and data[position] == _RIGHT_BRACKET:
        return position + 1, []
    result: list[object] = []
    while True:
        value_result = _json_value(data, position, depth + 1)
        if value_result is None:
            return None
        position, value = value_result
        result.append(value)
        position = _skip_space(data, position)
        if position < len(data) and data[position] == _RIGHT_BRACKET:
            return position + 1, result
        if position >= len(data) or data[position] != _COMMA:
            return None
        position += 1
        position = _skip_space(data, position)


def _json_value(data: bytes, position: int, depth: int) -> tuple[int, object] | None:  # noqa: PLR0911 - One early return per JSON value kind.
    position = _skip_space(data, position)
    if position >= len(data):
        return None
    byte = data[position]
    if byte == _QUOTE:
        return _json_string(data, position)
    if byte == _LEFT_BRACE:
        return _json_object(data, position, depth)
    if byte == _LEFT_BRACKET:
        return _json_array(data, position, depth)
    if data.startswith(b"true", position):
        return position + 4, True
    if data.startswith(b"false", position):
        return position + 5, False
    if data.startswith(b"null", position):
        return position + 4, None
    return _json_number(data, position)


def _parse_args(data: bytes, position: int) -> tuple[int, dict[str, object]] | None:  # noqa: PLR0911 - Distinct parse-failure exits.
    """Parse the top-level object, rejecting duplicate and empty keys."""
    position += 1  # '{'
    position = _skip_space(data, position)
    if position < len(data) and data[position] == _RIGHT_BRACE:
        return position + 1, {}
    args: dict[str, object] = {}
    while True:
        key_result = _json_string(data, position)
        if key_result is None:
            return None
        position, key = key_result
        position = _skip_space(data, position)
        if not key or key in args:
            return None
        if position >= len(data) or data[position] != _COLON:
            return None
        position += 1
        value_result = _json_value(data, position, 0)
        if value_result is None:
            return None
        position, value = value_result
        args[key] = value
        position = _skip_space(data, position)
        if position < len(data) and data[position] == _RIGHT_BRACE:
            return position + 1, args
        if position >= len(data) or data[position] != _COMMA:
            return None
        position += 1
        position = _skip_space(data, position)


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
    parsed = _parse_args(data, position)
    if parsed is None:
        return None
    end, args = parsed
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
