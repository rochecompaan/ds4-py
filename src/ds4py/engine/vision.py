"""Public image parts and immutable vision-span snapshots.

``VisionImage`` is the ordered image payload accepted by multimodal append;
``ChatPart`` is one text or image part of a message. ``VisionSpan`` snapshots
carry the native identity of one session-owned image without the raw embedding
data pointer, which the native session retains for its own lifetime.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

type ChatPart = str | VisionImage


@dataclass(frozen=True)
class VisionImage:
    """One encoded PNG/JPEG image and its media type."""

    data: bytes
    media_type: str


@dataclass(frozen=True)
class VisionSpan:
    """Immutable identity of one image embedded in a transcript.

    ``token_start`` is the absolute token offset of the first image placeholder;
    ``token_count`` is the number of placeholder tokens. ``fingerprint`` is the
    native 32-byte pixel identity used for parity and prefix matching.
    """

    token_start: int
    token_count: int
    layout: int
    grid_width: int
    grid_height: int
    width: int
    height: int
    content_width: int
    content_height: int
    fingerprint: bytes

    def shifted(self, delta: int) -> VisionSpan:
        """Return the same image in another token coordinate space."""
        return VisionSpan(
            self.token_start + delta,
            self.token_count,
            self.layout,
            self.grid_width,
            self.grid_height,
            self.width,
            self.height,
            self.content_width,
            self.content_height,
            self.fingerprint,
        )


def validate_vision_spans(spans: Sequence[VisionSpan], token_count: int) -> None:
    """Require non-overlapping, non-empty image spans within the token range."""
    previous_end = 0
    for span in spans:
        if span.token_count <= 0:
            raise ValueError("vision spans must cover at least one token")
        if span.token_start < previous_end:
            raise ValueError("vision spans must not overlap")
        if span.token_start + span.token_count > token_count:
            raise ValueError("vision spans must fit within the transcript")
        previous_end = span.token_start + span.token_count


def parts_of(parts: Sequence[ChatPart]) -> tuple[tuple[str, ...], tuple[VisionImage, ...]]:
    """Split one ordered message into alternating text parts and images.

    A message with ``n`` images has ``n + 1`` text parts; empty strings fill the
    gaps so sequence order maps exactly to the native text/image layout.
    """
    text_parts: list[str] = [""]
    images: list[VisionImage] = []
    for part in parts:
        if isinstance(part, str):
            text_parts[-1] += part
        elif isinstance(part, VisionImage):
            images.append(part)
            text_parts.append("")
        else:
            raise TypeError(f"chat parts must be str or VisionImage, not {type(part).__name__}")
    return tuple(text_parts), tuple(images)
