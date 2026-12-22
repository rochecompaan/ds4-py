"""Binder rendering of image messages through the multimodal append path."""

from typing import Any

import pytest
from pydantic_ai.messages import BinaryImage, ModelRequest, UserPromptPart

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FakeNative
from ds4py._native.fake_chat import IMAGE_TOKEN, VOCAB_SIZE
from ds4py._native.protocol import EngineInfo
from ds4py.binding import MessageBinder
from ds4py.errors import VisionUnsupported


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


def vision_engine(**kwargs: Any) -> ds4py.Engine:
    native = FakeNative(info=vision_info(), **kwargs)
    return ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native)


def image_message() -> ModelRequest:
    return ModelRequest(
        [UserPromptPart([BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x00", media_type="image/png"), "describe"])]
    )


def test_binder_renders_image_message_with_spans() -> None:
    with vision_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare([image_message()])
        spans = session.vision_spans
        assert len(spans) == 1
        assert spans[0].token_count > 0
        assert session.transcript.tokens.count(IMAGE_TOKEN) == spans[0].token_count
        # An image-conditioned transcript cannot use native payload fast paths.
        assert not session.file_payloads_supported()


def test_binder_rejects_image_on_non_vision_engine() -> None:
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=FakeNative()) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        with pytest.raises(VisionUnsupported, match="image input requires M5 vision support"):
            binder.prepare([image_message()])
        # Nothing committed: no tokens, no chat, no native prefill.
        assert len(session.transcript) == 0
        assert not session.transcript.chat
        assert session._worker.call(lambda e, s: s.pos()).result() == 0


def test_tool_return_image_renders_multimodally() -> None:
    from pydantic_ai.messages import ToolReturnPart

    with vision_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        request = ModelRequest(
            [
                UserPromptPart("find the diagram"),
                ToolReturnPart(
                    "view_image",
                    [BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x00", media_type="image/png")],
                    tool_call_id="t1",
                ),
            ]
        )
        binder.prepare([request])
        assert len(session.vision_spans) == 1
        assert session.transcript.tokens.count(IMAGE_TOKEN) == session.vision_spans[0].token_count


def test_mixed_text_image_tool_result_ordering() -> None:
    from pydantic_ai.messages import TextContent, ToolReturnPart

    with vision_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        request = ModelRequest(
            [
                UserPromptPart("inspect"),
                ToolReturnPart(
                    "view_image",
                    [
                        TextContent(content="found "),
                        BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x00", media_type="image/png"),
                        TextContent(content=" ok"),
                    ],
                    tool_call_id="t1",
                ),
            ]
        )
        binder.prepare([request])
        spans = session.vision_spans
        assert len(spans) == 1
        tokens = session.transcript.tokens
        # The image placeholder sits between the two text runs, before the close marker.
        image_index = tokens.index(IMAGE_TOKEN)
        assert image_index > 0
        assert tokens[image_index + spans[0].token_count - 1] == IMAGE_TOKEN


def test_projection_does_not_mutate_native_pool() -> None:
    native = FakeNative(info=vision_info())
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        # A measurement projection renders into scratch and must not register.
        binder.project_request([image_message()])
        assert not native._vision_live, "projection must free every transient embedding"
        # The commit is the first and only registration.
        binder.prepare([image_message()])
        assert len(native._vision_live) == 1
        assert len(session.vision_spans) == 1


def test_commit_registers_image_once() -> None:
    native = FakeNative(info=vision_info())
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.prepare([image_message()])
        assert len(native._vision_live) == 1
        # Re-planning the same committed request never re-registers.
        binder.prepare([image_message(), ModelRequest([UserPromptPart("follow up")])])
        assert len(native._vision_live) == 1
        assert len(session.vision_spans) == 1


def test_failed_plan_leaves_no_stale_pool_or_spans() -> None:
    native = FakeNative(info=vision_info())
    # Fail the commit-time registration encode (the second encode), not the pure
    # render: the first encode (projection) must succeed so the plan is built.
    native.encode_fail_after = 1
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        with pytest.raises(VisionUnsupported, match="encode rejected"):
            binder.prepare([image_message()])
        # Rolled back: the commit-time registration failure removed the image
        # boundary (tokens + spans + pool entries) atomically. The system prefix
        # from start_chat is unaffected.
        assert not session.vision_spans
        assert not native._vision_live
        assert session.transcript.tokens.count(IMAGE_TOKEN) == 0


def test_sequential_multi_turn_images_register_each_once() -> None:
    native = FakeNative(info=vision_info())
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        first = ModelRequest(
            [UserPromptPart([BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x00", media_type="image/png"), "one"])]
        )
        second = ModelRequest(
            [UserPromptPart([BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x01", media_type="image/png"), "two"])]
        )
        binder.prepare([first])
        assert len(native._vision_live) == 1
        assert len(session.vision_spans) == 1
        binder.prepare([first, second])
        assert len(native._vision_live) == 2, "second image must register exactly once"
        assert len(session.vision_spans) == 2
        assert (
            session.transcript.tokens.count(IMAGE_TOKEN)
            == session.vision_spans[0].token_count + session.vision_spans[1].token_count
        )


def test_two_image_single_turn_registers_both() -> None:
    native = FakeNative(info=vision_info())
    with ds4py.open("f.gguf", ctx=8192, think=ThinkMode.NONE, native=native) as engine:
        session = engine.session()
        binder = MessageBinder(session)
        message = ModelRequest(
            [
                UserPromptPart(
                    [
                        BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x00", media_type="image/png"),
                        "between",
                        BinaryImage(data=b"\x89PNG\r\n\x1a\n" + b"\x01", media_type="image/png"),
                    ]
                )
            ]
        )
        binder.prepare([message])
        assert len(native._vision_live) == 2
        assert len(session.vision_spans) == 2
        assert session.vision_spans[0].token_start < session.vision_spans[1].token_start
        # Reversed order keeps distinct fingerprints aligned with the images.
        first_fp = session.vision_spans[0].fingerprint
        second_fp = session.vision_spans[1].fingerprint
        assert first_fp != second_fp
