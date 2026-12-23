"""ctypes adapters for native vision encoding and multimodal message append."""

import ctypes as C
import math
import threading
from typing import TYPE_CHECKING

from ds4py.engine.vision import VisionSpan
from ds4py.errors import EngineError, VisionUnsupported

from . import structs
from ._results import bool_result, int_result

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .api import NativeEngine, NativeSession
    from .loader import Library

_EMBEDDING_ERROR_CAP = 512

# The complete native ABI surface a vision session needs. Both pinned headers
# (upstream and FORK) provide every symbol, so a partial library is rejected
# before chat initialization rather than allowed to fail mid-transcript.
REQUIRED_VISION_SYMBOLS: tuple[str, ...] = (
    "ds4_engine_vision_encode_memory",
    "ds4_engine_vision_encode_file",
    "ds4_vision_embedding_free",
    "ds4_chat_append_multimodal_message",
    "ds4_session_sync_multimodal",
    "ds4_engine_embd_dim",
    "ds4_session_has_vision_state",
)


def snapshot(span: structs.VisionSpan) -> VisionSpan:
    """Derive an immutable public snapshot from one native span."""
    embedding = span.embedding
    return VisionSpan(
        span.token_start,
        embedding.token_count,
        embedding.layout,
        embedding.grid_width,
        embedding.grid_height,
        embedding.width,
        embedding.height,
        embedding.content_width,
        embedding.content_height,
        bytes(embedding.fingerprint),
    )


class NativeVisionEmbedding:
    """Owning wrapper for one native ``ds4_vision_embedding``.

    Exactly one owner holds the backing float buffer at a time. A successful
    multimodal append transfers ownership into a session-retained span via
    :meth:`transfer`; a failed append keeps ownership with the wrapper, whose
    :meth:`close` releases it exactly once.
    """

    def __init__(self, lib: Library, data: structs.VisionEmbedding) -> None:
        self._lib = lib
        self._data = data
        self._owned = True
        self._thread = threading.get_ident()

    @property
    def data(self) -> structs.VisionEmbedding:
        """The owned native struct value (borrowed; do not free the pointer)."""
        return self._data

    @property
    def token_count(self) -> int:
        return int(self._data.token_count)

    def transfer(self) -> structs.VisionEmbedding:
        """Relinquish ownership so a session span frees the data later."""
        if not self._owned:
            raise EngineError("vision embedding is already owned by a session span")
        self._owned = False
        return self._data

    def close(self) -> None:
        if self._owned:
            self._lib.fn("ds4_vision_embedding_free")(C.byref(self._data))
            self._owned = False

    def __del__(self) -> None:
        # Off-thread finalizers must not call C; leave any remaining allocation
        # to the owning worker's explicit close/transfer.
        if self._owned and threading.get_ident() == self._thread:
            self.close()


def _finalize_embedding(engine: NativeEngine, out: structs.VisionEmbedding) -> NativeVisionEmbedding:
    """Validate one encoded embedding, freeing and raising on a bad result.

    The native buffer holds ``token_count`` rows of the engine embedding width;
    every float is checked so a NaN/Inf result never reaches the transcript.
    A missing ``ds4_engine_embd_dim`` fails closed: the exact width is required
    to validate safely, and both pinned headers provide it.
    """
    if not out.data or out.token_count == 0:
        engine._lib.fn("ds4_vision_embedding_free")(C.byref(out))
        raise VisionUnsupported("vision encoder produced an empty embedding")
    if not engine._lib.has("ds4_engine_embd_dim"):
        engine._lib.fn("ds4_vision_embedding_free")(C.byref(out))
        raise VisionUnsupported("this native library does not expose ds4_engine_embd_dim")
    width = int_result(engine._call("ds4_engine_embd_dim"))
    if width <= 0:
        engine._lib.fn("ds4_vision_embedding_free")(C.byref(out))
        raise VisionUnsupported("vision encoder reported an invalid embedding width")
    count = int(out.token_count) * width
    for index in range(count):
        if not math.isfinite(out.data[index]):
            engine._lib.fn("ds4_vision_embedding_free")(C.byref(out))
            raise VisionUnsupported("vision encoder produced a non-finite embedding")
    return NativeVisionEmbedding(engine._lib, out)


def encode_memory(engine: NativeEngine, data: bytes) -> NativeVisionEmbedding:
    """Encode in-memory PNG/JPEG bytes into an owning embedding; worker only."""
    if not engine._lib.has("ds4_engine_vision_encode_memory"):
        raise VisionUnsupported("this native library does not expose vision encoding")
    if not data:
        raise VisionUnsupported("image data must not be empty")
    encoded = (C.c_uint8 * len(data)).from_buffer_copy(data)
    out = structs.VisionEmbedding()
    error = C.create_string_buffer(_EMBEDDING_ERROR_CAP)
    status = engine._call(
        "ds4_engine_vision_encode_memory",
        encoded,
        len(data),
        C.byref(out),
        error,
        len(error),
    )
    if not status:
        raise VisionUnsupported(error.value.decode(errors="replace"))
    return _finalize_embedding(engine, out)


def encode_file(engine: NativeEngine, path: str) -> NativeVisionEmbedding:
    """Encode a PNG/JPEG file into an owning embedding; worker only."""
    if not engine._lib.has("ds4_engine_vision_encode_file"):
        raise VisionUnsupported("this native library does not expose vision encoding")
    out = structs.VisionEmbedding()
    error = C.create_string_buffer(_EMBEDDING_ERROR_CAP)
    status = engine._call(
        "ds4_engine_vision_encode_file",
        path.encode(),
        C.byref(out),
        error,
        len(error),
    )
    if not status:
        raise VisionUnsupported(error.value.decode(errors="replace"))
    return _finalize_embedding(engine, out)


def append_multimodal_delta(
    engine: NativeEngine,
    prefix: Sequence[int],
    role: str,
    text_parts: Sequence[str],
    embeddings: Sequence[NativeVisionEmbedding],
) -> tuple[list[int], list[structs.VisionSpan]]:
    """Append one multimodal message; ownership transfers only on success.

    Returns the appended token delta and the session-owned native spans. On
    failure the embeddings remain owned by the caller, which must close them.
    """
    if not engine._lib.has("ds4_chat_append_multimodal_message"):
        raise VisionUnsupported("this native library does not expose multimodal append")
    original = tuple(prefix)
    tokens = structs.Tokens()
    image_count = len(embeddings)
    text_array = (C.c_char_p * (image_count + 1))(*[part.encode() for part in text_parts])
    emb_array = (structs.VisionEmbedding * image_count)(*[emb.data for emb in embeddings]) if image_count else None
    spans_array = (structs.VisionSpan * image_count)() if image_count else None
    error = C.create_string_buffer(_EMBEDDING_ERROR_CAP)
    try:
        push = engine._lib.fn("ds4_tokens_push")
        for token in original:
            push(C.byref(tokens), token)
        status = engine._call(
            "ds4_chat_append_multimodal_message",
            C.byref(tokens),
            role.encode(),
            text_array,
            emb_array,
            image_count,
            spans_array,
            error,
            len(error),
        )
        if not status:
            # Native restores each already-transferred embedding on rollback, so
            # every wrapper still owns its data and the caller frees them all.
            raise EngineError(error.value.decode(errors="replace"))
        size = len(original)
        if tokens.len < size or (original and tuple(tokens.v[:size]) != original):
            raise EngineError("ds4_chat_append_multimodal_message changed the supplied chat prefix")
        if tokens.len == size:
            return [], []
        spans: list[structs.VisionSpan] = list(spans_array[:image_count]) if spans_array is not None else []
        for embedding in embeddings:
            embedding.transfer()
        return list(tokens.v[size : tokens.len]), spans
    finally:
        engine._lib.fn("ds4_tokens_free")(C.byref(tokens))


def render_multimodal_delta(
    engine: NativeEngine,
    prefix: Sequence[int],
    role: str,
    text_parts: Sequence[str],
    embeddings: Sequence[NativeVisionEmbedding],
) -> tuple[list[int], tuple[VisionSpan, ...]]:
    """Compute a pure multimodal render and free the transient embeddings.

    Unlike :func:`append_multimodal_delta`, the returned snapshots own no native
    data: on success the transferred span buffers are freed after their metadata
    is read, and on an empty delta (where ``append_multimodal_delta`` transfers
    nothing) the still-owned embeddings are closed directly. The live session is
    never registered, so a discarded projection encodes without leaking.
    """
    delta, spans = append_multimodal_delta(engine, prefix, role, text_parts, embeddings)
    try:
        snapshots = tuple(snapshot(span) for span in spans)
        return list(delta), snapshots
    finally:
        for span in spans:
            engine._lib.fn("ds4_vision_embedding_free")(C.byref(span.embedding))
        # On an empty delta append_multimodal_delta transferred nothing, so the
        # embeddings are still owned here and must be closed deterministically.
        for embedding in embeddings:
            embedding.close()


def has_vision_state(session: NativeSession) -> bool:
    """Return the native session's image-state flag; absent symbols mean no state."""
    lib = session._lib
    if not lib.has("ds4_session_has_vision_state"):
        return False
    return bool_result(lib.fn("ds4_session_has_vision_state")(session.raw))
