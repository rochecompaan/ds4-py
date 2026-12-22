"""Image sessions save payload-less and replay multimodally (RED/GREEN)."""

import asyncio
from pathlib import Path
from typing import Any, Never

import pytest
from pydantic_ai.messages import BinaryImage, ModelRequest, UserPromptPart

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
