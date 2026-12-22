"""Model-boundary image decoding shared by rendering, provenance, and ``view_image``.

The engine owns vision encoding and the native image-span pool; this module owns
the harness side of the boundary. Supported ``BinaryImage``/``BinaryContent``,
``data:`` URLs, and media-backed ``ImageUrl`` (resolved through the harness
media-store path) become ordered :class:`~ds4py.engine.vision.VisionImage`
parts. Anything else -- an HTTP(S) URL, a non-image media type, an oversized or
empty payload -- is rejected without an implicit network fetch.
"""

from __future__ import annotations

import base64
import mimetypes
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, TypeIs

from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    ImageUrl,
    StructuredContent,
    TextContent,
)

from ds4py.engine.vision import ChatPart, VisionImage
from ds4py.errors import VisionUnsupported

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage
    from pydantic_ai_harness.media import MediaStore

#: Largest accepted PNG/JPEG payload; images are not offloaded to a second store.
MAX_IMAGE_BYTES = 20 * 1024 * 1024
#: Media types the native Mistral 5 vision encoder accepts.
SUPPORTED_IMAGE_MEDIA_TYPES = ("image/png", "image/jpeg")
_MEDIA_URI_SCHEME = "media+sha256://"


def validate_image_bytes(data: bytes, media_type: str) -> None:
    if not data:
        raise VisionUnsupported("image data must not be empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise VisionUnsupported(f"image data exceeds the {MAX_IMAGE_BYTES}-byte limit")
    if media_type not in SUPPORTED_IMAGE_MEDIA_TYPES:
        raise VisionUnsupported(f"unsupported image media type {media_type!r}")


def _data_url_image(url: str) -> VisionImage:
    """Decode an inline ``data:`` URL without any network access."""
    body = url[len("data:") :]
    if ";base64," not in body:
        raise VisionUnsupported("image data URLs must be base64-encoded")
    media_type, encoded = body.split(";base64,", 1)
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError as error:
        raise VisionUnsupported("image data URL is not valid base64") from error
    validate_image_bytes(data, media_type)
    return VisionImage(data, media_type)


def decode_image(value: BinaryContent | BinaryImage | ImageUrl) -> VisionImage:
    """Decode one harness image part into an engine ``VisionImage``.

    ``BinaryContent``/``BinaryImage`` and ``data:`` ``ImageUrl`` payloads are
    decoded inline. Media-backed and HTTP(S) URLs are rejected here: media
    references must be resolved through the harness media store by
    :func:`resolve_media_backed_urls` before rendering, and HTTP(S) URLs are
    never fetched.
    """
    if isinstance(value, (BinaryContent, BinaryImage)):
        validate_image_bytes(value.data, value.media_type)
        return VisionImage(value.data, value.media_type)
    if not isinstance(value, ImageUrl):
        raise TypeError(f"image content must be BinaryImage, BinaryContent, or ImageUrl, not {type(value).__name__}")
    url = value.url
    if url.startswith("data:"):
        return _data_url_image(url)
    if url.startswith(_MEDIA_URI_SCHEME):
        raise VisionUnsupported(f"media-backed image URL {url!r} was not resolved before rendering")
    raise VisionUnsupported(f"image URLs must be data: or media-backed; refusing to fetch {url!r}")


async def resolve_media_backed_urls(
    messages: Sequence[ModelMessage],
    media_store: MediaStore,
) -> list[ModelMessage]:
    """Resolve media-backed ``ImageUrl`` parts to inline ``BinaryImage``.

    Walks user prompts and tool results (including nested mappings and
    sequences), resolving every ``media+sha256://`` URL through the harness
    media store. ``data:`` URLs and inline ``BinaryContent`` are left for the
    synchronous decoder. Message and part objects that carry no media-backed URL
    keep their identity; only parts that actually resolve are replaced with
    copies, so canonical snapshots retain compact media URLs. Missing or
    malformed blobs raise :class:`~ds4py.errors.VisionUnsupported`.
    """
    from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart  # noqa: PLC0415 - Lazy harness import.

    resolved: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            resolved.append(message)
            continue
        new_parts: list[object] = []
        changed = False
        for part in message.parts:
            if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                new_content = [await _resolve_user_item(item, media_store) for item in part.content]
                if new_content != list(part.content):
                    new_parts.append(replace(part, content=new_content))
                    changed = True
                    continue
            elif isinstance(part, ToolReturnPart):
                new_content = await _resolve_tool_content(part.content, media_store)
                if new_content is not part.content:
                    new_parts.append(replace(part, content=new_content))
                    changed = True
                    continue
            new_parts.append(part)
        resolved.append(replace(message, parts=new_parts) if changed else message)
    return resolved


async def _fetch_media(url: str, media_store: MediaStore) -> bytes:
    try:
        data = await media_store.get(url)
    except FileNotFoundError as error:
        raise VisionUnsupported(f"media-backed image {url!r} is not in the media store") from error
    except (OSError, ValueError) as error:
        raise VisionUnsupported(f"media-backed image {url!r} is malformed: {error}") from error
    if not isinstance(data, bytes) or not data:
        raise VisionUnsupported(f"media-backed image {url!r} resolved to empty data")
    return data


def _resolved_media_type(item: ImageUrl, data: bytes) -> str:
    try:
        explicit = item.media_type
    except ValueError:
        explicit = None
    if explicit in SUPPORTED_IMAGE_MEDIA_TYPES:
        return explicit
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    raise VisionUnsupported("the resolved media blob is not a PNG or JPEG image")


async def _resolve_user_item(item: object, media_store: MediaStore) -> object:
    if isinstance(item, ImageUrl) and item.url.startswith(_MEDIA_URI_SCHEME):
        data = await _fetch_media(item.url, media_store)
        return BinaryImage(data=data, media_type=_resolved_media_type(item, data))
    return item


async def _resolve_tool_content(content: object, media_store: MediaStore) -> object:
    if isinstance(content, ImageUrl) and content.url.startswith(_MEDIA_URI_SCHEME):
        data = await _fetch_media(content.url, media_store)
        return BinaryImage(data=data, media_type=_resolved_media_type(content, data))
    if isinstance(content, Mapping):
        resolved = {key: await _resolve_tool_content(value, media_store) for key, value in content.items()}
        return resolved if resolved != content else content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        resolved = [await _resolve_tool_content(item, media_store) for item in content]
        return resolved if resolved != list(content) else content
    return content


def _text_content(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, (TextContent, StructuredContent)):
        return value.content
    return None


def _is_user_media(value: object) -> TypeIs[BinaryContent | BinaryImage | ImageUrl]:
    return isinstance(value, (BinaryContent, BinaryImage, ImageUrl))


def user_chat_parts(content: str | Sequence[object]) -> tuple[ChatPart, ...]:
    """Decode one ``UserPromptPart.content`` into ordered text/image chat parts."""
    if isinstance(content, str):
        return (content,)
    if isinstance(content, bytes) or not isinstance(content, Sequence):
        raise TypeError(
            f"user prompt content must be a string or a sequence of content parts, not {type(content).__name__}"
        )
    parts: list[ChatPart] = []
    for item in content:
        text = _text_content(item)
        if text is not None:
            parts.append(text)
            continue
        if _is_user_media(item):
            parts.append(decode_image(item))
            continue
        raise VisionUnsupported(f"unsupported user content part {type(item).__name__}")
    return tuple(parts)


def tool_chat_parts(content: object) -> tuple[ChatPart, ...]:
    """Decode one image-containing tool result into ordered text/image chat parts.

    A plain string stays one text part (the existing tool-result fast path is
    unchanged). A single image or a sequence of text/image items becomes mixed
    parts for the native multimodal tool-message API.
    """
    if isinstance(content, str):
        return (content,)
    if isinstance(content, (bytes, bytearray)):
        raise TypeError(f"tool result content must be a string or image parts, not {type(content).__name__}")
    if _is_user_media(content):
        return (decode_image(content),)
    if isinstance(content, Mapping):
        raise VisionUnsupported(
            "mapping-wrapped image tool results are not supported; return image parts directly or as a sequence"
        )
    if not isinstance(content, Sequence):
        raise TypeError(
            f"tool result content must be a string or a sequence of text/image parts, not {type(content).__name__}"
        )
    parts: list[ChatPart] = []
    for item in content:
        text = _text_content(item)
        if text is not None:
            parts.append(text)
            continue
        if _is_user_media(item):
            parts.append(decode_image(item))
            continue
        raise VisionUnsupported(f"unsupported tool result content part {type(item).__name__}")
    return tuple(parts)


def media_type_for_path(path: str) -> str:
    """Infer the PNG/JPEG media type from a workspace path, or reject it."""
    guess, _ = mimetypes.guess_type(path)
    if guess in SUPPORTED_IMAGE_MEDIA_TYPES:
        return guess
    raise VisionUnsupported("view_image only reads PNG or JPEG files")


def contains_image(value: object) -> bool:
    """True when ``value`` carries a decodable image part anywhere in a nested shape.

    HTTP(S) ``ImageUrl`` values are not decodable and are left to the ordinary
    text path; only inline bytes, ``data:`` URLs, and media-backed URLs enter the
    multimodal path.
    """
    if isinstance(value, ImageUrl):
        return value.url.startswith("data:") or value.url.startswith(_MEDIA_URI_SCHEME)
    if isinstance(value, BinaryContent):
        return value.media_type.startswith("image/")
    if isinstance(value, Mapping):
        return any(contains_image(child) for child in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(contains_image(child) for child in value)
    return False


def recovery_image_result(image: Mapping[str, object], *, media_store: MediaStore | None = None) -> BinaryImage:
    """Build a real ``BinaryImage`` from a public-history image part.

    Public history stores image bytes as base64 under ``data`` for inline
    ``BinaryImage``/``BinaryContent`` results, and as a media-backed ``url`` for
    ``ImageUrl`` results externalized to the harness media store. A data-URL
    marker (``embedded: True``) carries no inline bytes or media URI, so it is
    rejected with a clear error rather than silently dropped.
    """
    mime = image.get("mimeType")
    if not isinstance(mime, str):
        raise VisionUnsupported("the recovered image has no media type")
    data = image.get("data")
    if isinstance(data, str):
        try:
            raw = base64.b64decode(data, validate=True)
        except ValueError as error:
            raise VisionUnsupported("the recovered image data is not valid base64") from error
        validate_image_bytes(raw, mime)
        return BinaryImage(data=raw, media_type=mime)
    url = image.get("url")
    if isinstance(url, str):
        if media_store is None:
            raise VisionUnsupported(f"media-backed image {url!r} requires a media store to recover")
        try:
            raw = _sync_media_get(media_store, url)
        except (OSError, ValueError) as error:
            raise VisionUnsupported(f"media-backed image {url!r} cannot be recovered: {error}") from error
        validate_image_bytes(raw, mime)
        return BinaryImage(data=raw, media_type=mime)
    if image.get("embedded") is True:
        raise VisionUnsupported("the recovered image's inline data URL is not stored in public history")
    raise VisionUnsupported("the recovered image carries no inline bytes to return")


def _sync_media_get(media_store: MediaStore, url: str) -> bytes:
    get = getattr(media_store, "_sync_get", None)
    if not callable(get):
        raise VisionUnsupported("the media store does not expose a synchronous read")
    from pydantic_ai_harness.media import MediaContext  # noqa: PLC0415 - Lazy harness import.

    raw = get(url, MediaContext())
    if not isinstance(raw, bytes):
        raise VisionUnsupported("the media store returned non-bytes data")
    return raw


def has_native_vision(engine: object) -> bool:
    """True when the live engine reports a complete native vision encoder."""
    probe = getattr(engine, "has_vision_encoder", None)
    if callable(probe):
        return bool(probe())
    info = getattr(engine, "info", None)
    return bool(getattr(info, "has_vision", False)) if info is not None else False


__all__ = [
    "MAX_IMAGE_BYTES",
    "SUPPORTED_IMAGE_MEDIA_TYPES",
    "contains_image",
    "decode_image",
    "has_native_vision",
    "media_type_for_path",
    "recovery_image_result",
    "resolve_media_backed_urls",
    "tool_chat_parts",
    "user_chat_parts",
    "validate_image_bytes",
]
