"""Family think delimiters shared by display, parser, stop-scan, and summary."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ds4py._native.protocol import EngineInfo


@dataclass(frozen=True)
class ChatMarkers:
    """The literal open/close delimiters one family uses to bound thinking."""

    think_open: bytes
    think_close: bytes
    # Markers this family emits only as single control tokens. Other tokens that
    # spell the same bytes are quoted text. Empty means markers match by bytes.
    control: frozenset[bytes] = frozenset()


def chat_markers(info: EngineInfo) -> ChatMarkers:
    """Return the family's literal think delimiters.

    Mistral 5 Tekken uses ``[THINK]``/``[/THINK]``, always as dedicated control
    tokens; every existing family keeps the DeepSeek-style
    ``<think>``/``</think>`` bytes.
    """
    if info.is_mistral5:
        return ChatMarkers(
            b"[THINK]",
            b"[/THINK]",
            control=frozenset((b"[THINK]", b"[/THINK]", b"[TOOL_CALLS]", b"[ARGS]")),
        )
    return ChatMarkers(b"<think>", b"</think>")
