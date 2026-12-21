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


def chat_markers(info: EngineInfo) -> ChatMarkers:
    """Return the family's literal think delimiters.

    Mistral 5 Tekken uses ``[THINK]``/``[/THINK]``; every existing family keeps
    the DeepSeek-style ``<think>``/``</think>`` bytes.
    """
    if info.is_mistral5:
        return ChatMarkers(b"[THINK]", b"[/THINK]")
    return ChatMarkers(b"<think>", b"</think>")
