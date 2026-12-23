"""Image sessions save payload-less and replay multimodally (RED/GREEN)."""

import asyncio
from pathlib import Path
from typing import Any, Never

import pytest
from pydantic_ai.messages import BinaryImage, ModelMessage, ModelRequest, UserPromptPart

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FakeNative
from ds4py._native.fake_chat import VOCAB_SIZE
from ds4py._native.protocol import EngineInfo
from ds4py.engine.sampling import SamplingPolicy
from ds4py.engine.session import Session
from ds4py.model import DS4Model
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


def vision_engine(**kwargs: Any) -> ds4py.Engine:
    info = EngineInfo(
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
    return ds4py.open("f.gguf", ctx=100_000, think=ThinkMode.NONE, native=FakeNative(info=info, **kwargs))


def make_model(engine: ds4py.Engine) -> DS4Model:
    return DS4Model(engine.session(), sampling=SamplingPolicy(seed=1))


def image_request(data: bytes = PNG) -> ModelRequest:
    return ModelRequest([UserPromptPart([BinaryImage(data=data, media_type="image/png"), "describe"])])


def runtime(tmp_path: Path) -> AgentRuntime:
    project = tmp_path / "project"
    project.mkdir()
    engine = vision_engine()
    model = make_model(engine)
    return AgentRuntime(model, project, store=SessionStore(tmp_path / "home"))


def test_image_save_is_payloadless_and_removes_stale_kv(tmp_path: Path) -> None:
    instance = runtime(tmp_path)

    async def scenario() -> None:
        image = image_request()
        instance.model.binder.prepare([image])
        instance._messages = [image]
        # A stale KV from a hypothetical earlier text save must be removed.
        session_dir = instance.store.session_dir(instance.session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        instance.store.write_kv_atomic(session_dir / "session.kv", b"stale")

        saved = await instance.save()
        assert saved.payload_bytes == 0
        assert not (session_dir / "session.kv").exists()
        assert not instance.model.session.file_payloads_supported()

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_image_switch_renders_and_replays_without_native_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbid_native_load(*args: Any, **kwargs: Any) -> Never:
        raise AssertionError("native payload load must not run")

    monkeypatch.setattr(Session, "load_payload", forbid_native_load)
    instance = runtime(tmp_path)

    async def scenario() -> None:
        image = image_request()
        instance.model.binder.prepare([image])
        instance._messages = [image]
        saved = await instance.save()
        assert saved.payload_bytes == 0

        await instance.new()
        await instance.switch(saved.session_id)
        # Rendered restore starts empty; the image is not yet synced.
        assert instance.model.session.transcript.tokens == ()
        assert instance.messages == [image]
        recovered = instance.messages[0].parts[0]
        assert isinstance(recovered, UserPromptPart) and not isinstance(recovered.content, str)
        assert isinstance(recovered.content[0], BinaryImage) and recovered.content[0].data == PNG

        result = await instance.run("continue")
        assert result.output == "ok"
        # The image was re-encoded and synced multimodally on the replay.
        assert len(instance.model.session.vision_spans) == 1

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_text_only_save_still_uses_kv(tmp_path: Path) -> None:
    instance = runtime(tmp_path)

    async def scenario() -> None:
        message = ModelRequest([UserPromptPart("plain text")])
        instance.model.binder.prepare([message])
        instance._messages = [message]
        saved = await instance.save()
        assert saved.payload_bytes > 0
        session_dir = instance.store.session_dir(instance.session_id)
        assert (session_dir / "session.kv").is_file()

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_large_text_saved_in_the_session_media_directory_still_restores(tmp_path: Path) -> None:
    """Sessions saved before the shared media store keep blobs under ``steps/media``."""
    instance = runtime(tmp_path)

    async def scenario() -> None:
        message = ModelRequest([UserPromptPart("word " * 14_000)])
        instance.model.binder.prepare([message])
        instance._messages = [message]
        saved = await instance.save()
        shared = instance.store.root / "media"
        legacy = instance.store.session_dir(saved.session_id) / "steps" / "media"
        assert list(shared.glob("*.bin"))
        shared.rename(legacy)

        await instance.new()
        await instance.switch(saved.session_id)
        assert instance.messages == [message]
        # A new save publishes the text to the shared store again.
        await instance.save()
        assert list(shared.glob("*.bin"))

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_fork_keeps_image_state_without_second_store(tmp_path: Path) -> None:
    instance = runtime(tmp_path)

    async def scenario() -> None:
        image = image_request()
        instance.model.binder.prepare([image])
        instance._messages = [image]
        spans = instance.model.session.vision_spans
        await instance.fork()
        # Fork keeps the live image-conditioned transcript and spans.
        assert instance.model.session.vision_spans == spans
        assert not instance.model.session.file_payloads_supported()

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_real_file_step_store_large_image_save_switch_reload(tmp_path: Path) -> None:
    """A >64KiB image externalizes to the shared FileStepStore media store and reloads."""
    instance = runtime(tmp_path)
    large = b"\x89PNG\r\n\x1a\n" + b"\x00" * (70 * 1024)  # above the 64 KiB externalization threshold

    async def scenario() -> None:
        image = image_request(large)
        instance.model.binder.prepare([image])
        instance._messages = [image]
        saved = await instance.save()
        assert saved.payload_bytes == 0
        # The large image was externalized to the shared content-addressed store.
        media_dir = instance.store.root / "media"
        assert list(media_dir.glob("*.bin")), "large image must be externalized to the media store"

        await instance.new()
        await instance.switch(saved.session_id)
        recovered = instance.messages[0].parts[0]
        assert isinstance(recovered, UserPromptPart) and not isinstance(recovered.content, str)
        assert isinstance(recovered.content[0], BinaryImage) and recovered.content[0].data == large

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_media_backed_url_resolution_uses_the_shared_store(tmp_path: Path) -> None:
    """resolve_media_backed_urls resolves a media+sha256:// URL against the shared store."""
    import hashlib
    from collections.abc import Sequence

    from ds4py.errors import VisionUnsupported
    from ds4py.media import resolve_media_backed_urls

    instance = runtime(tmp_path)
    store = instance.model.session.media_store
    assert store is not None

    async def scenario() -> None:
        from pydantic_ai.messages import ImageUrl, ToolReturnPart

        uri = await store.put(PNG)
        assert uri == f"media+sha256://{hashlib.sha256(PNG).hexdigest()}"
        message = ModelRequest(
            [
                UserPromptPart(["look", ImageUrl(url=uri, media_type="image/png")]),
                ToolReturnPart("view", {"nested": [ImageUrl(url=uri, media_type="image/png")]}, tool_call_id="x"),
            ]
        )
        # Resolving leaves the original message and part objects untouched when nothing
        # changes, and the list identity is preserved.
        unchanged = ModelRequest([UserPromptPart("plain")])
        unchanged_part = unchanged.parts[0]
        unchanged_messages: list[ModelMessage] = [unchanged]
        await resolve_media_backed_urls(unchanged_messages, store)
        assert unchanged_messages[0] is unchanged  # no-resolution keeps message identity
        assert isinstance(unchanged_part, UserPromptPart) and unchanged_part.content == "plain"

        # A media-backed URL resolves to inline bytes; the original message keeps its
        # compact media URL, while only the resolved list item is replaced by a copy.
        original_message = message
        original_user_part = message.parts[0]
        messages: list[ModelMessage] = [message]
        await resolve_media_backed_urls(messages, store)
        resolved_message = messages[0]
        assert resolved_message is not original_message  # only resolved messages are copied
        assert isinstance(original_user_part, UserPromptPart) and not isinstance(original_user_part.content, str)
        assert isinstance(original_user_part.content[1], ImageUrl), "canonical message retains its media URL"
        user = resolved_message.parts[0]
        assert isinstance(user, UserPromptPart) and not isinstance(user.content, str)
        assert isinstance(user.content[1], BinaryImage) and user.content[1].data == PNG
        tool = resolved_message.parts[1]
        assert isinstance(tool, ToolReturnPart)
        from typing import cast

        tool_content = cast("dict[str, object]", tool.content)
        nested = tool_content["nested"]
        assert isinstance(nested, Sequence) and not isinstance(nested, (str, bytes, bytearray))
        assert isinstance(nested[0], BinaryImage)

        # Missing blobs raise VisionUnsupported with the URI context.
        missing = ModelRequest([UserPromptPart([ImageUrl(url=f"media+sha256://{'0' * 64}", media_type="image/png")])])
        with pytest.raises(VisionUnsupported, match="not in the media store"):
            await resolve_media_backed_urls([missing], store)

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_image_session_never_reuses_native_fast_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid every native payload/checkpoint/snapshot/system-prefix fast path for an image session."""
    from ds4py._native.fake import FakeSession

    for name in ("load_payload", "load_snapshot", "save_snapshot", "stage_payload"):

        def forbid(*args: object, _name: str = name, **kwargs: object) -> Never:
            raise AssertionError(f"native {_name} must not run for an image session")

        monkeypatch.setattr(FakeSession, name, forbid)

    instance = runtime(tmp_path)

    async def scenario() -> None:
        image = image_request()
        instance.model.binder.prepare([image])
        instance._messages = [image]
        saved = await instance.save()
        assert saved.payload_bytes == 0
        await instance.new()
        await instance.switch(saved.session_id)
        result = await instance.run("continue")
        assert result.output == "ok"
        assert len(instance.model.session.vision_spans) == 1

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_default_compactor_resolves_pending_media_before_projection(tmp_path: Path) -> None:
    """The default LLMCompaction owner resolves pending media-backed tool results before projecting."""
    from pydantic_ai.messages import ImageUrl, ModelResponse, ToolCallPart, ToolReturnPart
    from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
    from pydantic_ai.tools import RunContext
    from pydantic_ai.usage import RunUsage

    instance = runtime(tmp_path)
    store = instance.model.session.media_store
    assert store is not None

    async def scenario() -> None:
        uri = await store.put(PNG)
        messages = [
            ModelResponse([ToolCallPart("view_image", {}, tool_call_id="t1")]),
            ModelRequest(
                [ToolReturnPart("view_image", [ImageUrl(url=uri, media_type="image/png")], tool_call_id="t1")]
            ),
        ]
        ctx = RunContext(deps=None, model=instance.model, usage=RunUsage(), messages=messages)
        request_ctx = ModelRequestContext(
            model=instance.model,
            messages=messages,
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
        )
        await instance.components.compactor.before_model_request(ctx, request_ctx)
        resolved = ctx.messages[-1].parts[0]
        assert isinstance(resolved, ToolReturnPart)
        from typing import cast

        content = cast("list[object]", resolved.content)
        assert isinstance(content[0], BinaryImage)

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_agent_compaction_after_image_retains_spans(tmp_path: Path) -> None:
    """The full LLMCompaction flow retains retained-tail images and drops summary spans."""
    from test_runtime import scripted_rounds

    from ds4py.capabilities.compaction import LLMCompaction

    project = tmp_path / "project"
    project.mkdir()
    native = FakeNative(
        info=EngineInfo(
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
        ),
        script=scripted_rounds("durable state", "continued"),
    )
    engine = ds4py.open("f.gguf", ctx=100_000, think=ThinkMode.NONE, native=native)
    model = make_model(engine)
    instance = AgentRuntime(model, project, store=SessionStore(tmp_path / "home"))

    async def scenario() -> None:
        image = image_request()
        text = ModelRequest([UserPromptPart("x" * 14000)])
        instance.model.binder.prepare([text, image])
        instance._messages = [text, image]
        compactor = instance.components.compactor
        assert isinstance(compactor, LLMCompaction)
        result = await compactor.compact_messages(instance._messages, reason="manual")
        # The image was in the retained tail and must survive with its span.
        assert result.kept >= 1
        assert instance.model.session.vision_spans, "retained image span must survive compaction"
        assert not instance.model.session.file_payloads_supported()

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())


def test_agent_compaction_before_image_drops_span_and_prunes_pool(tmp_path: Path) -> None:
    """Compaction before the image drops its span and prunes the retained embedding."""
    from test_runtime import scripted_rounds

    from ds4py.capabilities.compaction import LLMCompaction

    project = tmp_path / "project"
    project.mkdir()
    native = FakeNative(
        info=EngineInfo(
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
        ),
        script=scripted_rounds("durable state", "continued"),
    )
    engine = ds4py.open("f.gguf", ctx=100_000, think=ThinkMode.NONE, native=native)
    model = make_model(engine)
    instance = AgentRuntime(model, project, store=SessionStore(tmp_path / "home"))

    async def scenario() -> None:
        image = image_request()
        text = ModelRequest([UserPromptPart("x" * 14000)])
        instance.model.binder.prepare([image, text])
        instance._messages = [image, text]
        assert len(instance.model.session.vision_spans) == 1
        assert len(native._vision_live) == 1
        compactor = instance.components.compactor
        assert isinstance(compactor, LLMCompaction)
        await compactor.compact_messages(instance._messages, reason="manual")
        # The image was dropped by compaction: no span remains and the session is
        # no longer image-conditioned. Retained embedding cleanup on close/reset is
        # covered by test_close_frees_all_pooled_embeddings.
        assert instance.model.session.vision_spans == ()
        assert instance.model.session.file_payloads_supported()

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(instance.close())
