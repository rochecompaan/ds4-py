"""Per-assistant-round parser, control matching, and display stream state."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ds4py._native.protocol import THINK_LEVEL_BASE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ds4py._native.protocol import EngineInfo

    from .tool_syntax.base import ToolParserState

from .chat_markers import chat_markers
from .decoder import Decoder, DecoderState

_MAX_CUSTOM_THINK_LEVEL = THINK_LEVEL_BASE + 100
from .events import Event, TextDelta, Thinking, ToolCalls, ToolSyntax
from .pause import ControlSpan, ControlSpanState
from .tool_syntax import make_parser


@dataclass(frozen=True)
class RoundStreamState:
    parser: ToolParserState
    decoder: DecoderState
    control: ControlSpanState
    sampled_tokens: tuple[int, ...]
    think_tokens: int
    finalized: bool
    control_pending: bytes
    last_state: str
    last_thinking: bool
    calls_emitted: bool


class RoundStream:
    def __init__(
        self,
        info: EngineInfo,
        think_mode: int,
        *,
        control: ControlSpan | None = None,
    ) -> None:
        thinking = int(think_mode) in (1, 2, 3, 4) or THINK_LEVEL_BASE < int(think_mode) <= _MAX_CUSTOM_THINK_LEVEL
        self.parser = make_parser(info)
        self.parser.in_think = thinking
        markers = chat_markers(info)
        self.markers = markers
        self.decoder = Decoder(thinking=thinking, think_open=markers.think_open, think_close=markers.think_close)
        self.control = control or ControlSpan()
        self.snapshot = self.parser.feed(b"")
        self.sampled_tokens: list[int] = []
        self.think_tokens = 0
        self.finalized = False
        self._control_pending = bytearray()
        self._last_state = self.snapshot.state
        self._last_thinking = thinking
        self._calls_emitted = False

    def capture(self) -> RoundStreamState:
        return RoundStreamState(
            self.parser.capture(),
            self.decoder.capture(),
            self.control.capture(),
            tuple(self.sampled_tokens),
            self.think_tokens,
            self.finalized,
            bytes(self._control_pending),
            self._last_state,
            self._last_thinking,
            self._calls_emitted,
        )

    def restore(self, state: RoundStreamState) -> None:
        self.parser.restore(state.parser)
        self.decoder.restore(state.decoder)
        self.control.restore(state.control)
        self.snapshot = self.parser._snapshot()
        self.sampled_tokens[:] = state.sampled_tokens
        self.think_tokens = state.think_tokens
        self.finalized = state.finalized
        self._control_pending = bytearray(state.control_pending)
        self._last_state = state.last_state
        self._last_thinking = state.last_thinking
        self._calls_emitted = state.calls_emitted

    def fork(self) -> RoundStream:
        stream = RoundStream.__new__(RoundStream)
        stream.parser = self.parser.fork()
        stream.decoder = self.decoder.fork()
        stream.control = self.control.fork()
        stream.markers = self.markers
        stream.sampled_tokens = []
        stream._control_pending = bytearray()
        stream.restore(self.capture())
        return stream

    @property
    def active_stop_sequences(self) -> list[bytes]:
        return self.control.active_stop_sequences

    @property
    def stop_sequence(self) -> bytes | None:
        return self.control.stop_sequence

    def _publish(
        self,
        deltas: Iterable[TextDelta],
        emit: Callable[[Event], None],
    ) -> None:
        if self.snapshot.in_think != self._last_thinking:
            self._last_thinking = self.snapshot.in_think
            emit(Thinking(self._last_thinking))
        if self.snapshot.state != self._last_state:
            self._last_state = self.snapshot.state
            emit(ToolSyntax(self._last_state))
        for delta in deltas:
            emit(delta)

    def _match_control(self, data: bytes) -> None:
        if data and self.control.sequences:
            self.control.feed(data)

    def _observe_control(self, data: bytes) -> None:
        # Control scans sampled bytes, not display deltas. Only actual think
        # markers outside argument values are withheld from the matcher.
        markers = (self.markers.think_open, self.markers.think_close)
        for byte in data:
            literal = self.parser.state == "PARAM_VALUE"
            thinking = self.parser.in_think
            self.parser._feed_byte(byte)
            if literal:
                if not thinking:
                    self._match_control(bytes([byte]))
                continue
            self._control_pending.append(byte)
            while self._control_pending:
                pending = bytes(self._control_pending)
                if pending in markers:
                    self._control_pending.clear()
                    break
                if any(marker.startswith(pending) for marker in markers):
                    break
                if not thinking:
                    self._match_control(bytes(self._control_pending[:1]))
                del self._control_pending[:1]
        self.snapshot = self.parser._snapshot()

    def _observe_text(self, data: bytes) -> None:
        """Observe one ordinary token of a family whose markers are control tokens."""
        self.parser.feed_text(data)
        if not self.parser.in_think:
            self._match_control(data)
        self.snapshot = self.parser._snapshot()

    def observe(self, token: int, data: bytes, emit: Callable[[Event], None]) -> None:
        self.sampled_tokens.append(token)
        was_thinking = self.snapshot.in_think
        if self.markers.control and data not in self.markers.control:
            self._observe_text(data)
            deltas = self.decoder.feed_text(data)
        else:
            self._observe_control(data)
            deltas = self.decoder.feed(data)
        if self.snapshot.in_think:
            self.think_tokens = self.think_tokens + 1 if was_thinking else 1
        else:
            self.think_tokens = 0
        self._publish(deltas, emit)

    def resume(self) -> None:
        """Retain matcher state and clear the matched stop before continuing."""
        self.control.resume()
        self.finalized = False

    def finalize(self, *, parser: bool, end_of_turn: bool = False, emit: Callable[[Event], None]) -> None:
        if self.finalized:
            return
        if parser:
            self.snapshot = self.parser.finish(end_of_turn=end_of_turn)
        deltas = self.decoder.finish()
        if not self.snapshot.in_think:
            self._match_control(bytes(self._control_pending))
        self._control_pending.clear()
        self.finalized = True
        self._publish(deltas, emit)

    @property
    def malformed(self) -> bool:
        return self.snapshot.state == "ERROR" or self.snapshot.dsml_in_think

    @property
    def complete(self) -> bool:
        return self.snapshot.state == "DONE" and not self.snapshot.dsml_in_think

    def emit_calls(self, emit: Callable[[Event], None]) -> None:
        if self._calls_emitted or not self.complete:
            return
        self._calls_emitted = True
        emit(ToolCalls(tuple(self.snapshot.calls)))
