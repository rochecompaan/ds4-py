"""Model-boundary image decoding and the view_image capability (RED/GREEN)."""

import base64
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    TextContent,
    ToolReturnPart,
    UserPromptPart,
)

from ds4py.errors import VisionUnsupported
from ds4py.media import (
    MAX_IMAGE_BYTES,
    contains_image,
    decode_image,
    resolve_media_backed_urls,
    tool_chat_parts,
    user_chat_parts,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


def _png_url(data: bytes) -> str:
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def test_decode_binary_image_and_content() -> None:
    image = decode_image(BinaryImage(data=PNG, media_type="image/png"))
    assert image.data == PNG
    assert image.media_type == "image/png"
    jpeg = decode_image(BinaryContent(data=b"\xff\xd8\xff" + b"\x00", media_type="image/jpeg"))
    assert jpeg.media_type == "image/jpeg"


def test_decode_data_url_image() -> None:
    image = decode_image(ImageUrl(url=_png_url(PNG)))
    assert image.data == PNG
    assert image.media_type == "image/png"


def test_reject_http_url_without_fetch() -> None:
    with pytest.raises(VisionUnsupported, match="refusing to fetch"):
        decode_image(ImageUrl(url="https://example.com/image.png"))


def test_reject_media_backed_url_before_resolution() -> None:
    with pytest.raises(VisionUnsupported, match="was not resolved"):
        decode_image(ImageUrl(url="media+sha256://" + "0" * 64))


def test_reject_bad_media_type() -> None:
    with pytest.raises(VisionUnsupported, match="unsupported image media type"):
        decode_image(BinaryContent(data=PNG, media_type="image/gif"))
    with pytest.raises(VisionUnsupported, match="unsupported image media type"):
        decode_image(BinaryContent(data=b"RIFF", media_type="audio/wav"))


def test_reject_empty_and_oversized() -> None:
    with pytest.raises(VisionUnsupported, match="empty"):
        decode_image(BinaryImage(data=b"", media_type="image/png"))
    with pytest.raises(VisionUnsupported, match="exceeds"):
        decode_image(BinaryImage(data=b"\x89PNG" + b"\x00" * MAX_IMAGE_BYTES, media_type="image/png"))


def test_user_chat_parts_mixed() -> None:
    parts = user_chat_parts(["before", BinaryImage(data=PNG, media_type="image/png"), TextContent(content="after")])
    texts = [p for p in parts if isinstance(p, str)]
    images = [p for p in parts if not isinstance(p, str)]
    assert texts == ["before", "after"]
    assert len(images) == 1
    assert images[0].data == PNG


def test_tool_chat_parts_mixed() -> None:
    parts = tool_chat_parts(["found ", BinaryImage(data=PNG, media_type="image/png"), "!"])
    assert parts[0] == "found "
    assert parts[2] == "!"
    image = parts[1]
    assert not isinstance(image, str)
    assert image.data == PNG


def test_tool_chat_parts_plain_string_unchanged() -> None:
    assert tool_chat_parts("plain result") == ("plain result",)


def test_contains_image() -> None:
    assert contains_image(BinaryImage(data=PNG, media_type="image/png"))
    assert contains_image(ImageUrl(url=_png_url(PNG)))
    assert contains_image([BinaryContent(data=PNG, media_type="image/png")])
    assert not contains_image("text")
    assert not contains_image(BinaryContent(data=b"RIFF", media_type="audio/wav"))


class _FakeMediaStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    async def put(self, data: bytes, **_: Any) -> str:
        import hashlib

        uri = f"media+sha256://{hashlib.sha256(data).hexdigest()}"
        self.blobs[uri] = data
        return uri

    async def get(self, uri: str, **_: Any) -> bytes:
        return self.blobs[uri]

    def _sync_get(self, uri: str, *_: Any) -> bytes:
        return self.blobs[uri]

    async def exists(self, uri: str, **_: Any) -> bool:
        return uri in self.blobs

    async def public_url(self, uri: str, **_: Any) -> str | None:
        return None

    async def get_metadata(self, uri: str, **_: Any) -> dict[str, str]:
        return {}


def test_resolve_media_backed_urls() -> None:
    import asyncio

    async def scenario() -> None:
        store = _FakeMediaStore()
        uri = await store.put(PNG)
        message = ModelRequest(
            [
                UserPromptPart(
                    [
                        "describe",
                        ImageUrl(url=uri, media_type="image/png"),
                    ]
                ),
                ToolReturnPart("tool", [ImageUrl(url=uri, media_type="image/png")], tool_call_id="x"),
            ]
        )
        messages: list[ModelMessage] = [message]
        await resolve_media_backed_urls(messages, store)
        message = messages[0]
        user = message.parts[0]
        assert isinstance(user, UserPromptPart) and not isinstance(user.content, str)
        assert isinstance(user.content[1], BinaryImage) and user.content[1].data == PNG
        tool = message.parts[1]
        assert isinstance(tool, ToolReturnPart)
        tool_content = tool.content
        assert isinstance(tool_content, list)
        assert isinstance(tool_content[0], BinaryImage)

    asyncio.run(scenario())


def test_view_image_rejects_non_image_path() -> None:
    from ds4py.media import media_type_for_path

    with pytest.raises(VisionUnsupported, match="PNG or JPEG"):
        media_type_for_path("image.gif")


def test_view_image_tool_reads_workspace_file() -> None:
    import asyncio

    from pydantic_ai.toolsets import FunctionToolset

    from ds4py.capabilities.vision import ViewImage

    class _Workspace:
        read_only = False

        async def read_bytes(self, path: str) -> bytes:
            assert path == "image.png"
            return PNG

    capability = ViewImage()

    async def scenario() -> None:
        from _helpers import run_context

        ctx = run_context(workspace=_Workspace())
        toolset = capability.get_toolset()
        assert isinstance(toolset, FunctionToolset)
        image = await capability._view_image(ctx, "image.png")
        assert isinstance(image, BinaryImage)
        assert image.data == PNG
        assert image.media_type == "image/png"

    asyncio.run(scenario())


def test_view_image_rejects_read_outside_png_jpeg() -> None:
    from ds4py.media import media_type_for_path

    with pytest.raises(VisionUnsupported, match="PNG or JPEG"):
        media_type_for_path("notes.txt")


def test_view_image_tool_is_registered_with_name_and_description() -> None:
    import asyncio

    from _helpers import run_context
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage

    from ds4py.capabilities.vision import ViewImage

    capability = ViewImage()

    async def scenario() -> None:
        ctx = run_context(model=TestModel(), usage=RunUsage())
        toolset = capability.get_toolset()
        tools = await toolset.get_tools(ctx)
        assert set(tools) == {"view_image"}
        tool = tools["view_image"]
        definition = tool.tool_def
        assert definition.name == "view_image"
        assert definition.description is not None and "PNG or JPEG" in definition.description
        assert definition.parameters_json_schema["properties"]["path"]["type"] == "string"

    asyncio.run(scenario())


def test_mapping_wrapped_image_tool_result_rejects_with_vision_error() -> None:
    wrapped = {"attachment": [BinaryImage(data=PNG, media_type="image/png")]}
    with pytest.raises(VisionUnsupported, match="mapping-wrapped image"):
        tool_chat_parts(wrapped)


def test_single_image_tool_result_decodes_directly() -> None:
    parts = tool_chat_parts(BinaryImage(data=PNG, media_type="image/png"))
    assert len(parts) == 1
    image = parts[0]
    assert not isinstance(image, str)
    assert image.data == PNG


def test_recovery_image_result_resolves_media_backed_url_marker() -> None:
    import asyncio

    from ds4py.media import recovery_image_result

    store = _FakeMediaStore()

    async def scenario() -> None:
        uri = await store.put(PNG)
        image = recovery_image_result({"type": "image", "url": uri, "mimeType": "image/png"}, media_store=store)
        assert image.data == PNG
        assert image.media_type == "image/png"

    asyncio.run(scenario())


def test_recovery_image_result_rejects_embedded_data_url_marker() -> None:
    from ds4py.media import recovery_image_result

    with pytest.raises(VisionUnsupported, match="inline data URL"):
        recovery_image_result({"type": "image", "mimeType": "image/png", "embedded": True})


def test_recovery_image_result_rejects_malformed_url_digest(tmp_path: Path) -> None:
    from pydantic_ai_harness.media import FileMediaStore

    from ds4py.media import recovery_image_result

    store = FileMediaStore(tmp_path / "media")
    for bad_url in ("media+sha256://nothex", "https://example.com/x.png"):
        with pytest.raises(VisionUnsupported, match="cannot be recovered"):
            recovery_image_result({"type": "image", "url": bad_url, "mimeType": "image/png"}, media_store=store)
