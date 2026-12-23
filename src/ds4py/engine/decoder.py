"""Display-only assistant text decoder."""

import codecs
from dataclasses import dataclass

from .events import TextDelta

_PENDING_LIMIT = 16


@dataclass(frozen=True)
class DecoderState:
    thinking: bool
    pending: bytes
    utf8_state: tuple[bytes, int]


class Decoder:
    """Display-only UTF-8/think-marker decoding, local to one assistant round."""

    def __init__(
        self,
        *,
        thinking: bool = False,
        think_open: bytes = b"<think>",
        think_close: bytes = b"</think>",
    ) -> None:
        self.thinking = thinking
        self.think_open = think_open
        self.think_close = think_close
        self._markers = (think_open, think_close)
        self._pending = bytearray()
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def capture(self) -> DecoderState:
        return DecoderState(self.thinking, bytes(self._pending), self._utf8.getstate())

    def restore(self, state: DecoderState) -> None:
        self.thinking = state.thinking
        self._pending = bytearray(state.pending)
        self._utf8.reset()
        self._utf8.setstate(state.utf8_state)

    def fork(self) -> Decoder:
        decoder = Decoder(
            thinking=self.thinking,
            think_open=self.think_open,
            think_close=self.think_close,
        )
        decoder.restore(self.capture())
        return decoder

    @staticmethod
    def _emit(deltas: list[TextDelta], text: str, thinking: bool) -> None:
        if not text:
            return
        if deltas and deltas[-1].thinking == thinking:
            deltas[-1] = TextDelta(deltas[-1].text + text, thinking)
        else:
            deltas.append(TextDelta(text, thinking))

    def _decode(
        self,
        data: bytes,
        deltas: list[TextDelta],
        *,
        final: bool = False,
    ) -> None:
        text = self._utf8.decode(data, final=final)
        self._emit(deltas, text, self.thinking)

    def _marker_boundary(self, deltas: list[TextDelta]) -> None:
        # A valid codepoint cannot span an ASCII marker. If invalid bytes are
        # pending, attribute their deterministic replacement to the old side.
        self._decode(b"", deltas, final=True)
        self._utf8.reset()

    def feed(self, data: bytes) -> list[TextDelta]:
        """Return display deltas for sampled bytes; never mutate decode control."""
        deltas = []
        for byte in bytes(data):
            self._pending.append(byte)
            while self._pending:
                pending = bytes(self._pending)
                if pending in self._markers:
                    self._pending.clear()
                    self._marker_boundary(deltas)
                    self.thinking = pending == self.think_open
                    break
                if any(marker.startswith(pending) for marker in self._markers):
                    break
                first = bytes(self._pending[:1])
                del self._pending[0]
                self._decode(first, deltas)
            if len(self._pending) > _PENDING_LIMIT:
                raise RuntimeError("display marker buffer exceeded its bound")
        return deltas

    def feed_text(self, data: bytes) -> list[TextDelta]:
        """Return display deltas for bytes known to hold no control marker."""
        deltas: list[TextDelta] = []
        self._decode(data, deltas)
        return deltas

    def finish(self) -> list[TextDelta]:
        """Flush ambiguous marker bytes and incomplete UTF-8 deterministically."""
        deltas = []
        if self._pending:
            pending = bytes(self._pending)
            self._pending.clear()
            self._decode(pending, deltas)
        self._decode(b"", deltas, final=True)
        self._utf8.reset()
        return deltas
