"""Incremental Qwen function/parameter tool-call parser."""

import json
import re
from typing import Never, override

from .delimiter import DelimiterParser
from .model import ToolArgument
from .text import unescape_tool_text

_ASCII_SPACE = b" \t\r\n"
_MAX_JSON_NUMBER_LENGTH = 64
_LF = 10
_CLOSE = b"</tool_call>"
_FUNCTION = b"<function="
_FUNCTION_CLOSE = b"</function>"
_PARAMETER = b"<parameter="
_PARAMETER_CLOSE = b"</parameter>"
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _parse_number(value: str) -> float | int:
    return float(value) if any(marker in value for marker in ".eE") else int(value)


def _reject_json_constant(value: str) -> Never:
    raise ValueError(f"invalid JSON constant: {value}")


def parse_qwen_value(text: str) -> tuple[object, bool]:
    """Return ``(value, is_string)`` under the pinned Qwen inference rules.

    After trimming leading space/tab and trailing space/tab/newline, full matches of
    ``agent_qwen_value_is_json``'s ASCII numeric grammar use its 64-byte cap. Other inputs
    use ``ds4_server.c:qwen_param_value_is_json``'s complete JSON rule, with strict parsing
    that keeps trailing content, top-level strings, NaN, and Infinity as text.
    """
    start = 0
    end = len(text)
    while start < end and text[start] in " \t":
        start += 1
    while end > start and text[end - 1] in " \t\n":
        end -= 1
    trimmed = text[start:end]
    if not trimmed:
        return text, True
    if _NUMBER.fullmatch(trimmed) is not None:
        if len(trimmed) < _MAX_JSON_NUMBER_LENGTH:
            return _parse_number(trimmed), False
        return text, True
    try:
        parsed = json.loads(trimmed, parse_constant=_reject_json_constant)
    except ValueError, RecursionError:
        return text, True
    if isinstance(parsed, str):
        return text, True
    return parsed, False


class Qwen(DelimiterParser):
    """Streaming Qwen function/parameter parser with C-compatible JSON inference."""

    _call_close = _FUNCTION_CLOSE
    _parameter_close = _PARAMETER_CLOSE
    _family = "Qwen"

    def __init__(
        self,
        *,
        structural_greedy: bool = True,
        think_open: bytes = b"<think>",
        think_close: bytes = b"</think>",
    ) -> None:
        super().__init__(think_open, think_close)
        self.structural_greedy = structural_greedy

    @override
    def wants_greedy_sampling(self) -> bool:
        return self.structural_greedy and super().wants_greedy_sampling()

    @override
    def _new_fork(self) -> Qwen:
        return Qwen(structural_greedy=self.structural_greedy)

    @override
    def _parse_call(self) -> bool:
        if not self.raw.startswith(_FUNCTION, self.parse_pos):
            if self._partial(_FUNCTION, self.parse_pos):
                return False
            self._fail("expected <function=...> in Qwen tool call")
            return False
        start = self.parse_pos + len(_FUNCTION)
        end = self.raw.find(b">", start)
        if end < 0:
            return False
        name = self._decode(self.raw[start:end].strip(_ASCII_SPACE), "Qwen function name")
        if name is None or name == "":
            if self.state != "ERROR":
                self._fail("Qwen tool call without function name")
            return False
        self._current_name = name
        self.parse_pos = end + 1
        return True

    @override
    def _parse_call_close(self) -> bool:
        after = self._skip_space(self.raw, self.parse_pos + len(_FUNCTION_CLOSE))
        if after >= len(self.raw) or self._partial(_CLOSE, after):
            return False
        if not self.raw.startswith(_CLOSE, after):
            self._fail("expected </tool_call> after </function>")
            return False
        self.parse_pos = after + len(_CLOSE)
        self._push_current()
        self._after_call = True
        return True

    @override
    def _parse_parameter(self) -> None:
        if not self.raw.startswith(_PARAMETER, self.parse_pos):
            if self._partial(_PARAMETER, self.parse_pos):
                return
            self._fail("expected <parameter=...> or </function> in Qwen tool call")
            return
        start = self.parse_pos + len(_PARAMETER)
        end = self.raw.find(b">", start)
        if end < 0:
            return
        name = self._decode(self.raw[start:end].strip(_ASCII_SPACE), "Qwen parameter name")
        if name is None or name == "":
            if self.state != "ERROR":
                self._fail("empty <parameter=> name in Qwen tool call")
            return
        self._param_name = name
        self.parse_pos = end + 1
        self._param_value_start = self.parse_pos
        self._param_scan_pos = self.parse_pos
        self.state = "PARAM_VALUE"

    @override
    def _parse_parameter_value(self) -> bool:
        end = self.raw.find(_PARAMETER_CLOSE, self._param_scan_pos)
        if end < 0:
            self._param_scan_pos = max(self._param_value_start, len(self.raw) - len(_PARAMETER_CLOSE) + 1)
            return False
        close_start = end
        start = self._param_value_start
        if start < end and self.raw[start] == _LF:
            start += 1
        if end > start and self.raw[end - 1] == _LF:
            end -= 1
        value_bytes = bytes(self.raw[start:end])
        text = self._decode(value_bytes, f"Qwen parameter {self._param_name!r}")
        if text is None:
            return True
        value, is_string = parse_qwen_value(text)
        if is_string:
            value = unescape_tool_text(text, _PARAMETER_CLOSE.decode())
        param_name = self._param_name
        if param_name is None:
            raise AssertionError("completed Qwen parameter requires a name")
        self._args[param_name] = ToolArgument(param_name, value, is_string)
        self._param_name = None
        self.parse_pos = close_start + len(_PARAMETER_CLOSE)
        self.state = "STRUCTURAL"
        return True
