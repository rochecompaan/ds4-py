"""Thread-safe token history with segment boundaries."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
from threading import Lock
from types import MappingProxyType

from .vision import VisionImage, VisionSpan, validate_vision_spans

KINDS = (
    "system",
    "user",
    "assistant_prefix",
    "assistant",
    "tool",
    "eos",
    "note",
    "reminder",
    "compaction",
)


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    kind: str
    meta: Mapping[str, object]

    def shifted(self, delta: int) -> Segment:
        """Return the same provenance in another token coordinate space."""
        return replace(self, start=self.start + delta, end=self.end + delta)


def validate_segment_coverage(segments: Sequence[Segment], token_count: int) -> None:
    """Require positive contiguous ranges covering exactly the supplied tokens."""
    expected = 0
    for segment in segments:
        if segment.start != expected or segment.end <= segment.start:
            raise ValueError("replacement segments must cover the tokens without gaps from token zero")
        expected = segment.end
    if expected != token_count:
        raise ValueError(f"replacement segments cover {expected} tokens, not the {token_count} tokens present")


@dataclass(frozen=True)
class TranscriptReplacement:
    """Validated tokens and provenance that replace a chat transcript.

    ``vision_images`` is always parallel to ``vision_spans``: ``None`` marks a
    span that is already registered in the native pool (no bytes to re-register),
    while a real :class:`~ds4py.engine.vision.VisionImage` marks a newly rendered
    image that the commit step must register.
    """

    tokens: tuple[int, ...]
    segments: tuple[Segment, ...]
    vision_spans: tuple[VisionSpan, ...] = ()
    vision_images: tuple[VisionImage | None, ...] = ()

    def __post_init__(self) -> None:
        if not self.vision_images and self.vision_spans:
            # Spans loaded from live history are already registered; pad with
            # None so the image list stays parallel to the span list.
            object.__setattr__(self, "vision_images", tuple([None] * len(self.vision_spans)))
        elif self.vision_images and len(self.vision_images) != len(self.vision_spans):
            raise ValueError("vision_images must be empty or exactly parallel to vision_spans")

    def slice(self, start_tokens: int, end_tokens: int | None = None) -> TranscriptReplacement:
        """Return a relative token slice, clipping provenance at its boundaries."""
        validate_segment_coverage(self.segments, len(self.tokens))
        validate_vision_spans(self.vision_spans, len(self.tokens))
        end = len(self.tokens) if end_tokens is None else end_tokens
        if not 0 <= start_tokens <= end <= len(self.tokens):
            raise ValueError("slice positions are outside the transcript")
        kept_spans: list[VisionSpan] = []
        kept_images: list[VisionImage | None] = []
        for index, span in enumerate(self.vision_spans):
            if span.token_start >= start_tokens and span.token_start + span.token_count <= end:
                kept_spans.append(span.shifted(-start_tokens))
                kept_images.append(self.vision_images[index])
        return TranscriptReplacement(
            self.tokens[start_tokens:end],
            tuple(
                replace(segment, start=max(segment.start, start_tokens), end=min(segment.end, end)).shifted(
                    -start_tokens
                )
                for segment in self.segments
                if segment.end > start_tokens and segment.start < end and start_tokens < end
            ),
            tuple(kept_spans),
            tuple(kept_images),
        )

    @staticmethod
    def concat(*parts: TranscriptReplacement) -> TranscriptReplacement:
        """Join relative, fully covered values without touching live history."""
        tokens: list[int] = []
        segments: list[Segment] = []
        spans: list[VisionSpan] = []
        images: list[VisionImage | None] = []
        for part in parts:
            validate_segment_coverage(part.segments, len(part.tokens))
            validate_vision_spans(part.vision_spans, len(part.tokens))
            segments.extend(segment.shifted(len(tokens)) for segment in part.segments)
            spans.extend(span.shifted(len(tokens)) for span in part.vision_spans)
            images.extend(part.vision_images)
            tokens.extend(part.tokens)
        return TranscriptReplacement(tuple(tokens), tuple(segments), tuple(spans), tuple(images))

    def register_images(self) -> tuple[VisionImage, ...]:
        """The newly rendered images this replacement must register on commit."""
        return tuple(image for image in self.vision_images if image is not None)


class TranscriptView:
    """Live, read-only observations of session-owned history."""

    def __init__(self, transcript: Transcript) -> None:
        self._transcript = transcript

    @property
    def tokens(self) -> tuple[int, ...]:
        return self._transcript.tokens

    @property
    def segments(self) -> tuple[Segment, ...]:
        return self._transcript.segments

    @property
    def vision_spans(self) -> tuple[VisionSpan, ...]:
        return self._transcript.vision_spans

    @property
    def vision_images(self) -> tuple[VisionImage | None, ...]:
        return self._transcript.vision_images

    @property
    def chat(self) -> bool:
        return self._transcript.chat

    def snapshot(self) -> tuple[int, int]:
        """Return one coherent ``(revision, length)`` observation."""
        return self._transcript.snapshot()

    def __len__(self) -> int:
        return len(self._transcript)


class Transcript:
    def __init__(self) -> None:
        self._lock = Lock()
        self._tokens: list[int] = []
        self._segments: list[Segment] = []
        self._vision_spans: list[VisionSpan] = []
        self._vision_images: list[VisionImage | None] = []
        self._chat = False
        self._revision = 0

    @property
    def revision(self) -> int:
        """Monotonic count of committed history mutations."""
        with self._lock:
            return self._revision

    def snapshot(self) -> tuple[int, int]:
        """Return one coherent ``(revision, length)`` observation."""
        with self._lock:
            return self._revision, len(self._tokens)

    @property
    def tokens(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._tokens)

    @property
    def segments(self) -> tuple[Segment, ...]:
        with self._lock:
            return tuple(self._segments)

    @property
    def vision_spans(self) -> tuple[VisionSpan, ...]:
        with self._lock:
            return tuple(self._vision_spans)

    @property
    def vision_images(self) -> tuple[VisionImage | None, ...]:
        with self._lock:
            return tuple(self._vision_images)

    @property
    def chat(self) -> bool:
        with self._lock:
            return self._chat

    def set_chat(self) -> None:
        with self._lock:
            self._chat = True
            self._revision += 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._tokens)

    def append(self, tokens: Sequence[int], kind: str, meta: Mapping[str, object] | None = None) -> Segment:
        with self._lock:
            if kind not in KINDS:
                raise ValueError(f"unknown segment kind: {kind}")
            added = list(tokens)
            if not added:
                raise ValueError("a segment must contain tokens")
            start = len(self._tokens)
            segment = Segment(
                start,
                start + len(added),
                kind,
                MappingProxyType(dict(meta) if meta is not None else {}),
            )
            self._tokens.extend(added)
            self._segments.append(segment)
            self._revision += 1
            return segment

    def append_vision_spans(self, spans: Sequence[VisionSpan], images: Sequence[VisionImage] | None = None) -> None:
        """Record absolute image spans and the bytes of newly rendered images.

        ``images`` parallels ``spans`` for newly rendered images; ``None`` fills
        already-registered spans with no bytes, so the span and image lists stay
        one-to-one.
        """
        if images is not None and len(images) != len(spans):
            raise ValueError("vision images must be empty or exactly parallel to vision spans")
        with self._lock:
            self._vision_spans.extend(spans)
            if images is not None:
                self._vision_images.extend(images)
            else:
                self._vision_images.extend([None] * len(spans))

    def extend(self, tokens: Sequence[int]) -> None:
        with self._lock:
            added = list(tokens)
            if not added:
                return
            if not self._segments:
                raise ValueError("cannot extend without a segment")
            self._tokens.extend(added)
            self._segments[-1] = replace(self._segments[-1], end=len(self._tokens))
            self._revision += 1

    def annotate(self, start: int, *, kinds: tuple[str, ...], meta: Mapping[str, object]) -> None:
        """Merge provenance into existing ranges without changing token history."""
        with self._lock:
            self._segments = [
                replace(
                    segment,
                    meta=MappingProxyType({**segment.meta, **meta}),
                )
                if segment.start >= start and segment.kind in kinds
                else segment
                for segment in self._segments
            ]
            self._revision += 1

    def annotate_range(self, start: int, end: int, meta: Mapping[str, object]) -> None:
        """Merge provenance into one message range without changing token history."""
        with self._lock:
            self._segments = [
                replace(segment, meta=MappingProxyType({**segment.meta, **meta}))
                if segment.start >= start and segment.end <= end
                else segment
                for segment in self._segments
            ]
            self._revision += 1

    def replace(
        self,
        tokens: Sequence[int],
        segments: Sequence[Segment],
        vision_spans: Sequence[VisionSpan] = (),
        vision_images: Sequence[VisionImage | None] = (),
    ) -> None:
        """Atomically replace all tokens and provenance with a validated chat history."""
        with self._lock:
            replacement_tokens, replacement_segments = list(tokens), list(segments)
            replacement_spans = list(vision_spans)
            validate_segment_coverage(replacement_segments, len(replacement_tokens))
            validate_vision_spans(replacement_spans, len(replacement_tokens))
            replacement_images = list(vision_images) if vision_images else [None] * len(replacement_spans)
            self._tokens = replacement_tokens
            self._segments = replacement_segments
            self._vision_spans = replacement_spans
            self._vision_images = replacement_images
            self._chat = True
            self._revision += 1

    def install(self, segments: Sequence[Segment]) -> None:
        """Replace provenance over tokens a native payload already established.

        The loaded KV is authoritative for the tokens; the saved ranges must
        describe them without gaps or overlap, and the transcript is a chat
        transcript from then on.
        """
        with self._lock:
            installed = list(segments)
            validate_segment_coverage(installed, len(self._tokens))
            self._segments = installed
            self._chat = True
            self._revision += 1

    def reset(self) -> None:
        """Drop all tokens, segments, and chat initialization."""
        with self._lock:
            self._tokens.clear()
            self._segments.clear()
            self._vision_spans.clear()
            self._vision_images.clear()
            self._chat = False
            self._revision += 1

    def append_group(self, replacement: TranscriptReplacement) -> None:
        """Atomically append one validated group of relative segments.

        Kinds, coverage, copied metadata and every resulting offset are checked
        before a single publication. Appends never change the chat flag.
        """
        with self._lock:
            tokens, segments = list(replacement.tokens), list(replacement.segments)
            validate_segment_coverage(segments, len(tokens))
            validate_vision_spans(replacement.vision_spans, len(tokens))
            for segment in segments:
                if segment.kind not in KINDS:
                    raise ValueError(f"unknown segment kind: {segment.kind}")
            start = len(self._tokens)
            installed = [
                Segment(
                    start + segment.start,
                    start + segment.end,
                    segment.kind,
                    MappingProxyType(dict(segment.meta)),
                )
                for segment in segments
            ]
            if not tokens:
                return
            self._tokens.extend(tokens)
            self._segments.extend(installed)
            self._vision_spans.extend(span.shifted(start) for span in replacement.vision_spans)
            # Committed spans are registered by the caller; the live transcript
            # keeps no re-register bytes (all None), matching the one-to-one list.
            self._vision_images.extend([None] * len(replacement.vision_spans))
            self._revision += 1

    def rollback(self, length: int) -> None:
        """Drop tokens appended after ``length`` without touching the chat flag."""
        with self._lock:
            self._drop_tail(length)
            self._revision += 1

    def truncate(self, n: int) -> None:
        with self._lock:
            self._drop_tail(n)
            if n == 0:
                self._chat = False
            self._revision += 1

    def _drop_tail(self, n: int) -> None:
        if not 0 <= n <= len(self._tokens):
            raise ValueError("truncate position is outside the transcript")
        del self._tokens[n:]
        kept_spans: list[VisionSpan] = []
        kept_images: list[VisionImage | None] = []
        for index, span in enumerate(self._vision_spans):
            if span.token_start + span.token_count <= n:
                kept_spans.append(span)
                kept_images.append(self._vision_images[index])
        self._vision_spans = kept_spans
        self._vision_images = kept_images
        while self._segments and self._segments[-1].start >= n:
            self._segments.pop()
        if self._segments and self._segments[-1].end > n:
            self._segments[-1] = replace(self._segments[-1], end=n)
