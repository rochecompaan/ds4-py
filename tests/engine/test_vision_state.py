"""Engine-level multimodal append, span propagation, and image-state guards."""

import threading
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FakeNative, FakeSession
from ds4py._native.fake_chat import IMAGE_TOKEN, VOCAB_SIZE
from ds4py._native.protocol import EngineInfo
from ds4py.binding import MessageBinder
from ds4py.capabilities.compaction_tail import plan_tail
from ds4py.engine.events import Interrupted, Token
from ds4py.engine.transcript import Segment, TranscriptReplacement
from ds4py.engine.vision import VisionImage, VisionSpan
from ds4py.engine.worker import SyncJob
from ds4py.errors import CheckpointError, EngineError, VisionUnsupported


def vision_info() -> EngineInfo:
    return EngineInfo(
        "mistral5-mini",
        10,
        "mistral5",
        False,
        False,
        False,
        True,
        4,
        1,
        VOCAB_SIZE,
        is_mistral5=True,
        mistral5_model_id="mistral-5-mini",
    )


def vision_native(**kwargs: Any) -> FakeNative:
    return FakeNative(info=vision_info(), **kwargs)


def vision_engine(*, cancel: threading.Event | None = None, **kwargs: Any) -> ds4py.Engine:
    return ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.NONE,
        native=vision_native(**kwargs),
        cancel=cancel,
    )


def user(text: str) -> ModelRequest:
    return ModelRequest([UserPromptPart(text)])


def replacement(tokens: Sequence[int], *segments: tuple[int, int, str]) -> TranscriptReplacement:
    return TranscriptReplacement(
        tuple(tokens),
        tuple(Segment(start, end, kind, MappingProxyType({})) for start, end, kind in segments),
    )


def test_ordered_chat_parts_append() -> None:
    with vision_engine() as engine:
        session = engine.session()
        img1 = VisionImage(b"aaa", "image/png")
        img2 = VisionImage(b"bbbb", "image/jpeg")
        session.append_user(["before", img1, "middle", img2, "after"])
        spans = session.vision_spans
        assert len(spans) == 2
        assert spans[0].token_start < spans[1].token_start
        assert spans[0].token_count == (len(b"aaa") % 16) + 1
        assert spans[1].token_count == (len(b"bbbb") % 16) + 1
        assert spans[0].fingerprint != spans[1].fingerprint
        tokens = session.transcript.tokens
        assert tokens.count(IMAGE_TOKEN) == spans[0].token_count + spans[1].token_count
        assert not session.file_payloads_supported()


def test_append_message_chat_parts() -> None:
    with vision_engine() as engine:
        session = engine.session()
        img = VisionImage(b"aaa", "image/png")
        session.append_message("user", ["hello", img])
        assert len(session.vision_spans) == 1
        # Legacy text signature remains byte-identical.
        session.append_message("assistant", "ok")
        assert len(session.vision_spans) == 1


def test_append_message_plain_string_parts() -> None:
    with vision_engine() as engine:
        session = engine.session()
        # A str-only ChatPart sequence joins into one plain-payload message.
        session.append_message("user", ["hello ", "world"])
        assert session.vision_spans == ()
        assert session.transcript.tokens


def test_rewind_and_append_suffix_drop_spans() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "first"])
        session.append_user("second")
        assert len(session.vision_spans) == 1
        # Truncate back before the image-bearing message.
        first_end = session.transcript.segments[0].end
        session.truncate(first_end)
        assert session.vision_spans == ()


def test_run_round_uses_multimodal_sync() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "describe"])
        events = list(session.run_round(max_tokens=4))
        assert any(isinstance(event, Token) for event in events)
        calls = session._worker.call(lambda e, s: cast("FakeSession", s).calls).result()
        # The image-bearing round syncs multimodally; the text system prefix
        # (start_chat) legitimately used the text-only sync fast path.
        assert any(call[0] == "sync_multimodal" for call in calls)


def test_plan_never_selects_native_restore() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        plan = session.plan()
        assert plan.kind != "restore"


def test_summary_with_images_before_and_after() -> None:
    def script(prompt: Sequence[int], generated: Sequence[int]) -> int:
        return 98 if not generated else 0

    with ds4py.open("f.gguf", ctx=4096, think=ThinkMode.NONE, native=vision_native(script=script)) as engine:
        session = engine.session()
        # Text-only summary uses the existing native snapshot fast path.
        session.append_user("hello")
        result = session.prepare_summary(2)
        assert result.summary == "a"
        # After an image is present, summary replays the multimodal prefix.
        session.append_user([VisionImage(b"a", "image/png"), "describe"])
        result = session.prepare_summary(2)
        assert result.summary == "a"
        assert len(session.vision_spans) == 1
        # The prior native prefix was text-only (the image was never synced), so
        # the summary restored that text-only prefix while Python spans survive.
        assert not session._worker.call(lambda e, s: cast("FakeSession", s).has_vision_state()).result()


def test_replacement_propagates_spans() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        spans = session.vision_spans
        assert len(spans) == 1
        tokens = session.transcript.tokens
        segments = session.transcript.segments
        session.replace_transcript(TranscriptReplacement(tokens, segments, spans), reason="test")
        assert session.vision_spans == spans


def test_failed_replacement_rollback_restores_spans() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        spans = session.vision_spans
        tokens = session.transcript.tokens
        segments = session.transcript.segments
        native = cast("FakeNative", engine.native)
        native.sync_fail = 1  # fail the replacement sync once, then recover
        with pytest.raises(EngineError, match="sync rejected"):
            session.replace_transcript(TranscriptReplacement(tokens, segments, spans), reason="test")
        # Python spans/tokens are unchanged and the session remains usable for a
        # subsequent plan; the native prefix was restored (text-only here, since
        # the image was never synced).
        assert session.vision_spans == spans
        assert session.transcript.tokens == tokens
        assert session.plan().kind != "restore"


def test_binder_render_request_preserves_spans() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        spans = session.vision_spans
        prefix = TranscriptReplacement(
            session.transcript.tokens,
            session.transcript.segments,
            spans,
        )
        binder = MessageBinder(session)
        rendered = binder.render_request(user("next"), prefix=prefix)
        assert rendered.vision_spans == spans


def test_checkpoint_raises_for_image_state() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        with pytest.raises(CheckpointError, match="image-conditioned"):
            session.checkpoint("k")


def test_save_load_payload_raise_for_image_state() -> None:
    import io

    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        with pytest.raises(VisionUnsupported, match="image-conditioned"):
            session.save_payload(io.BytesIO(), header=b"h")
        with pytest.raises(VisionUnsupported, match="image-conditioned"):
            session.load_payload(io.BytesIO(), payload_bytes=0)


def test_multimodal_sync_cancellation() -> None:
    cancel = threading.Event()
    with vision_engine(cancel=cancel) as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "describe"])
        cancel.set()
        events = list(session.run_round(max_tokens=4))
        assert any(isinstance(event, Interrupted) for event in events)


def test_vision_span_shifted_and_validation() -> None:
    span = VisionSpan(10, 4, 1, 4, 1, 1, 1, 1, 1, b"f" * 32)
    assert span.shifted(5).token_start == 15
    from ds4py.engine.vision import validate_vision_spans

    validate_vision_spans([span], 20)
    with pytest.raises(ValueError, match="fit within"):
        validate_vision_spans([span], 13)  # exceeds token range
    with pytest.raises(ValueError, match="overlap"):
        validate_vision_spans([span, VisionSpan(12, 4, 1, 4, 1, 1, 1, 1, 1, b"g" * 32)], 20)  # overlap


def test_partial_encode_failure_closes_earlier_embeddings() -> None:
    native = vision_native()
    native.encode_fail_after = 1  # the second image encode fails
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        with pytest.raises(VisionUnsupported, match="encode rejected"):
            session.append_user([VisionImage(b"a", "image/png"), VisionImage(b"b", "image/png")])
        # The first embedding was closed synchronously, not by GC/off-thread __del__.
        assert not native._vision_live


def test_summary_bottom_before_image_uses_multimodal_sync() -> None:
    def script(prompt: Sequence[int], generated: Sequence[int]) -> int:
        return 98 if not generated else 0

    native = vision_native(script=script)
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "describe"])
        before = len(session._worker.call(lambda e, s: cast("FakeSession", s).calls).result())
        result = session.prepare_summary(2)  # bottom is before the image
        assert result.summary == "a"
        calls = session._worker.call(lambda e, s: cast("FakeSession", s).calls).result()
        new_calls = calls[before:]
        # The summary sync itself is multimodal; the prior prefix was text-only
        # so its restore is a text sync (covered by the span filter).
        assert new_calls and new_calls[0][0] == "sync_multimodal"


def test_unsynced_append_keeps_payloads_and_plan_guarded() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        # No sync yet: Python spans exist but native has no image state.
        assert not session.file_payloads_supported()
        assert session.plan().kind != "restore"


def test_truncate_with_native_image_keeps_payloads_disabled() -> None:
    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        image_start = session.vision_spans[0].token_start
        list(session._job_events(SyncJob(session.transcript.tokens, vision_spans=session.vision_spans)))
        session.truncate(image_start)
        assert session.vision_spans == ()
        # Stale native image state must keep the payload guard closed.
        assert not session.file_payloads_supported()


def test_sync_chat_replays_system_prefix_without_cache_or_error() -> None:
    native = vision_native()
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        # First chat start writes the text-only system-prefix cache.
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        list(session._job_events(SyncJob(session.transcript.tokens, vision_spans=session.vision_spans)))
        session.truncate(0)
        assert session.vision_spans == ()
        assert session._worker.call(lambda e, s: cast("FakeSession", s).has_vision_state()).result()
        # Re-initializing chat must replay the prefix (no KV cache reuse) and
        # must not fail on stale native image state.
        session.append_user("next")
        assert session.transcript.chat


def test_compaction_tail_preserves_vision_spans() -> None:
    with vision_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages = [
            user("old"),
            ModelResponse([TextPart("a" * 20_000)]),  # large -> forces a cut
            user("recent"),
        ]
        binder.prepare(messages)
        # Inject an image span into the retained tail (after the cut).
        span = VisionSpan(len(session.transcript) - 1, 1, 1, 1, 1, 1, 1, 1, 1, b"f" * 32)
        session.history.append_vision_spans([span])
        tail = plan_tail(binder, messages)
        assert tail.bottom_tokens < len(session.transcript)  # a real cut happened
        assert tail.retained.vision_spans
        assert tail.retained.vision_spans[0].fingerprint == span.fingerprint


def _drop_first_user_replacement(session: ds4py.Session) -> TranscriptReplacement:
    """Build a replacement that drops the first user turn (and its image)."""
    tokens = session.transcript.tokens
    segments = session.transcript.segments
    spans = session.vision_spans
    first_user = next(segment for segment in segments if segment.kind == "user")
    dropped = first_user.end - first_user.start
    new_tokens = tokens[: first_user.start] + tokens[first_user.end :]
    new_segments = tuple(
        segment if segment.start < first_user.start else segment.shifted(-dropped)
        for segment in segments
        if segment.end <= first_user.start or segment.start >= first_user.end
    )
    new_spans = tuple(span.shifted(-dropped) for span in spans if span.token_start >= first_user.end)
    return TranscriptReplacement(tuple(new_tokens), new_segments, new_spans)


def test_pool_pruning_after_commit_frees_dropped_image() -> None:
    native = vision_native()
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "one"])
        session.append_user([VisionImage(b"b", "image/png"), "two"])
        assert len(native._vision_live) == 2
        # A committed replacement drops the first image and prunes its pool entry.
        session.replace_transcript(_drop_first_user_replacement(session), reason="compaction")
        assert len(native._vision_live) == 1
        assert len(session.vision_spans) == 1
    assert len(native._vision_live) == 0  # close freed the remaining image


def test_replacement_failure_retains_originals_in_pool() -> None:
    native = vision_native()
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "one"])
        session.append_user([VisionImage(b"b", "image/png"), "two"])
        native.sync_fail = 1  # the replacement sync fails once
        with pytest.raises(EngineError, match="sync rejected"):
            session.replace_transcript(_drop_first_user_replacement(session), reason="compaction")
        # Rollback retained both pool entries for the original span set.
        assert len(native._vision_live) == 2
        assert len(session.vision_spans) == 2
    assert len(native._vision_live) == 0


def test_close_frees_all_pooled_embeddings() -> None:
    native = vision_native()
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "one"])
        session.append_user([VisionImage(b"b", "image/png"), "two"])
        assert len(native._vision_live) == 2
    assert len(native._vision_live) == 0


def test_nonfinite_encode_does_not_commit_image() -> None:
    native = vision_native()
    native.encode_fail_after = 0  # the encoder returns a rejected result
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        with pytest.raises(VisionUnsupported):
            session.append_user([VisionImage(b"a", "image/png"), "hello"])
        # No image span or tokens were committed to the transcript.
        assert session.vision_spans == ()
        assert not native._vision_live


@pytest.mark.parametrize(
    "absent",
    [
        ("ds4_engine_embd_dim",),
        ("ds4_chat_append_multimodal_message", "ds4_session_sync_multimodal"),
        ("ds4_session_has_vision_state",),
    ],
)
def test_partial_vision_library_rejected_before_chat_init(absent: tuple[str, ...]) -> None:
    native = vision_native(absent=list(absent))
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        with pytest.raises(VisionUnsupported, match="image input requires M5 vision support"):
            session.append_user([VisionImage(b"a", "image/png"), "hello"])
        # Rejected before chat init: no transcript, no native prefill, no leak.
        assert not session.transcript.chat
        assert len(session.transcript) == 0
        assert session._worker.call(lambda e, s: s.pos()).result() == 0
        assert not native._vision_live


def test_out_of_range_restore_span_raises() -> None:
    from ds4py.engine.native_restore import restore_native_tokens

    with vision_engine() as engine:
        session = engine.session()
        span = VisionSpan(100, 1, 1, 1, 1, 1, 1, 1, 1, b"f" * 32)
        errors: list[BaseException] = []
        with pytest.raises(EngineError, match="do not fit"):
            session._worker.call(
                lambda e, s: restore_native_tokens(s, [1, 2, 3], valid=True, poison=errors.append, vision_spans=[span])
            ).result()
        assert errors  # the fail-closed restore poisoned on the mismatch


def test_empty_restore_clears_native_spans() -> None:
    from ds4py.engine.native_restore import restore_native_tokens

    with vision_engine() as engine:
        session = engine.session()
        session.append_user([VisionImage(b"a", "image/png"), "hello"])
        list(session._job_events(SyncJob(session.transcript.tokens, vision_spans=session.vision_spans)))
        assert session._worker.call(lambda e, s: cast("FakeSession", s).has_vision_state()).result()
        # An empty-prefix restore drops the retained native span set.
        session._worker.call(
            lambda e, s: restore_native_tokens(s, (), valid=False, poison=session._poison_worker, vision_spans=())
        ).result()
        assert not session._worker.call(lambda e, s: cast("FakeSession", s).has_vision_state()).result()


def test_initial_image_chat_skips_system_cache_and_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ds4py.store import SessionStore

    home = tmp_path / "home"
    monkeypatch.setenv("DS4PY_HOME", str(home))
    with vision_engine() as engine:
        session = engine.session()
        session._set_system_prefix_store(SessionStore())
        session.start_chat(has_vision=True)
        # The text-only system-prefix KV cache and in-memory checkpoint are skipped.
        assert session.history.checkpoint_tokens == {}
        sysprompt = home / "sysprompt"
        assert not sysprompt.exists() or not list(sysprompt.glob("*.kv"))


def test_binder_first_image_request_skips_cache_and_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai.messages import BinaryImage, ModelRequest, UserPromptPart

    from ds4py.binding import MessageBinder
    from ds4py.store import SessionStore

    home = tmp_path / "home"
    monkeypatch.setenv("DS4PY_HOME", str(home))
    with vision_engine() as engine:
        session = engine.session()
        session._set_system_prefix_store(SessionStore())
        binder = MessageBinder(session)
        message = ModelRequest(
            [UserPromptPart([BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x00", media_type="image/png"), "describe"])]
        )
        binder.prepare([message])
        assert session.history.checkpoint_tokens == {}
        sysprompt = home / "sysprompt"
        assert not sysprompt.exists() or not list(sysprompt.glob("*.kv"))


def test_replace_transcript_registers_replacement_images() -> None:
    from ds4py.engine.prompt import PromptBuilder

    native = vision_native()
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        image = VisionImage(b"\x89PNG\r\n\x1a\n" + b"\x00", "image/png")
        builder = PromptBuilder(engine)
        tokens, spans = builder.multimodal_render([], "user", ["describe", ""], [image])
        segments = (Segment(0, len(tokens), "user", MappingProxyType({})),)
        replacement = TranscriptReplacement(tuple(tokens), segments, spans, (image,))
        session.replace_transcript(replacement, reason="recovery")
        # The replacement introduced a newly rendered image: it must be registered
        # exactly once and the sync's set_vision_spans must rebuild by fingerprint.
        assert len(native._vision_live) == 1
        assert session.vision_spans == spans
        assert not session.file_payloads_supported()
