"""Public image parts, immutable vision-span snapshots, and session guards.

``VisionImage`` is the ordered image payload accepted by multimodal append;
``ChatPart`` is one text or image part of a message. ``VisionSpan`` snapshots
carry the native identity of one session-owned image without the raw embedding
data pointer, which the native session retains for its own lifetime. The
session-level helpers own the single image-state predicate used by the facade,
history, and summary paths.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ds4py.errors import VisionUnsupported

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ds4py._native.protocol import EngineHandle, SessionHandle

    from .session import Engine, Session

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


def covered_spans(spans: Sequence[VisionSpan], token_count: int) -> tuple[VisionSpan, ...]:
    """Return only the spans fully inside the given token prefix.

    Native restore targets may lag the Python transcript (a pending EOS), so
    callers filter span lists down to the prefix they are about to restore.
    """
    return tuple(span for span in spans if span.token_start + span.token_count <= token_count)


def image_conditioned(session: Session) -> bool:
    """True while the transcript has image spans or native image state remains.

    The Python span list is eager (set on append) while the native flag is lazy
    (set on sync); the union is the single predicate every guard uses so a
    truncate that drops Python spans cannot re-enable KV/checkpoint reuse while
    native image state lingers.
    """
    if session.history.vision_spans:
        return True
    return session._worker.call(lambda e, s: s.has_vision_state()).result()


def require_vision_encoder(session: Session) -> None:
    """Reject images before chat initialization when encoding is unavailable."""
    if session._worker.call(lambda e, s: e.has_vision_encoder()).result():
        return
    raise VisionUnsupported("image input requires M5 vision support")


def append_multimodal(
    engine: Engine,
    prefix: Sequence[int],
    role: str,
    text_parts: Sequence[str],
    images: Sequence[VisionImage],
) -> tuple[list[int], tuple[VisionSpan, ...]]:
    """Encode and append one multimodal message on the worker thread."""
    datas = [image.data for image in images]

    def fn(e: EngineHandle, s: SessionHandle) -> tuple[list[int], tuple[VisionSpan, ...]]:
        embeddings = []
        try:
            for data in datas:
                embeddings.append(e.encode_vision(data))
            return s.append_multimodal(role, text_parts, embeddings, prefix)
        except BaseException:
            for embedding in embeddings:
                embedding.close()
            raise

    return engine._worker.call(fn).result()


def render_multimodal(
    engine: Engine,
    prefix: Sequence[int],
    role: str,
    text_parts: Sequence[str],
    images: Sequence[VisionImage],
) -> tuple[list[int], tuple[VisionSpan, ...]]:
    """Compute a pure multimodal render without registering in the session.

    Encodes each image, computes the token delta and immutable span snapshots,
    and frees the transient embeddings. The live session's pool and span set are
    untouched; :func:`append_multimodal` registers the same images on commit.
    """
    datas = [image.data for image in images]
    return engine._worker.call(lambda e, s: e.render_multimodal(prefix, role, text_parts, datas)).result()


def register_vision(engine: Engine, images: Sequence[VisionImage]) -> None:
    """Encode and register images in the session pool without a token layout.

    Used by the commit step after a pure render: the encoded embeddings join the
    retained pool so a later ``set_vision_spans`` can rebuild span positions by
    fingerprint. Ownership transfers only on success.
    """
    datas = [image.data for image in images]

    def fn(e: EngineHandle, s: SessionHandle) -> None:
        embeddings = []
        try:
            for data in datas:
                embeddings.append(e.encode_vision(data))
            s.register_vision(embeddings)
        except BaseException:
            for embedding in embeddings:
                embedding.close()
            raise

    engine._worker.call(fn).result()
