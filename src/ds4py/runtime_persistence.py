"""Pure construction of save snapshots and records from explicit values."""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime
from typing import TYPE_CHECKING, cast, override

import anyio
from pydantic_ai.messages import (
    BinaryContent,
    BinaryImage,
    ImageUrl,
    ModelMessagesTypeAdapter,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness.media import FileMediaStore, MediaContext, restore_media
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, FileStepStore, SnapshotState
from pydantic_ai_harness.step_persistence._messages import restore_instructions

from ds4py._pydantic_ai_compat import preserve_legacy_retry_metadata
from ds4py.errors import VisionUnsupported
from ds4py.store import SAVE_FORMAT_VERSION, SAVE_FORMAT_VERSION_V3, SaveRecord, token_digest

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from pydantic_ai.messages import ModelMessage
    from pydantic_ai_harness.media import MediaStore

    from ds4py.store import SegmentProvenance


_LOGGER = logging.getLogger(__name__)
_EMPTY_CONTEXT = MediaContext()


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) else None


class _FallbackMediaStore(FileMediaStore):
    """Read a session's own media directory when the configured store lacks a blob.

    Sessions saved before the shared media store kept large text under
    ``steps/media``. New blobs go only to the configured store.
    """

    def __init__(self, primary: MediaStore, directory: Path) -> None:
        super().__init__(directory)
        self._primary = primary

    @override
    async def get(self, uri: str, *, context: MediaContext = _EMPTY_CONTEXT) -> bytes:
        try:
            return await self._primary.get(uri, context=context)
        except FileNotFoundError:
            return await super().get(uri, context=context)


class DS4FileStepStore(FileStepStore):
    """Preserve serialized retry identity across the Pydantic AI 2.82 migration.

    These overrides mirror Harness 0.82 ``FileStepStore.list_snapshots`` and
    ``FileStepStore.latest_snapshot`` so each snapshot keeps its raw retry metadata.
    Recheck the mirrored methods and private media helpers on every Harness upgrade
    until Harness exposes a snapshot decode hook.
    """

    async def _decode_snapshot(
        self,
        run_id: str,
        data: Mapping[str, object],
        messages_json: object,
    ) -> ContinuableSnapshot:
        raw_messages = data["messages"]
        if self._media_store is not None:
            media_store = _FallbackMediaStore(self._media_store, self._root / "media")
            messages_json = await restore_media(messages_json, media_store=media_store)
        messages: list[ModelMessage] = ModelMessagesTypeAdapter.validate_python(messages_json)
        preserve_legacy_retry_metadata(messages, raw_messages)
        timestamp = data.get("timestamp")
        step = data.get("step_index")
        state = data.get("state")
        if not isinstance(timestamp, str) or type(step) is not int or state not in ("complete", "interrupted"):
            raise ValueError("snapshot has wrong types")
        return ContinuableSnapshot(
            run_id=run_id,
            step_index=step,
            messages=messages,
            conversation_id=_optional_string(data.get("conversation_id")),
            parent_run_id=_optional_string(data.get("parent_run_id")),
            agent_name=_optional_string(data.get("agent_name")),
            timestamp=datetime.fromisoformat(timestamp),
            state=cast("SnapshotState", state),
            idempotency_key=_optional_string(data.get("idempotency_key")),
        )

    @override
    async def list_snapshots(self, *, run_id: str, include_interrupted: bool = False) -> list[ContinuableSnapshot]:
        parsed, stored_instructions = await anyio.to_thread.run_sync(self._sync_read_snapshot_texts, run_id)
        snapshots: list[ContinuableSnapshot] = []
        for data in parsed:
            try:
                if data.get("state") == "interrupted" and not include_interrupted:
                    continue
                messages_json = restore_instructions(data.get("messages"), stored_instructions)
                snapshots.append(await self._decode_snapshot(run_id, data, messages_json))
            except Exception:
                _LOGGER.warning("Skipping unparsable snapshot for run %s", run_id, exc_info=True)
        return snapshots

    @override
    async def latest_snapshot(self, *, run_id: str, include_interrupted: bool = False) -> ContinuableSnapshot | None:
        loaded = await anyio.to_thread.run_sync(self._sync_load_latest_snapshot, run_id, include_interrupted)
        if loaded is None:
            return None
        data, messages_json = loaded
        return await self._decode_snapshot(run_id, data, messages_json)


def _contains_image(content: object) -> bool:
    if isinstance(content, (BinaryContent, BinaryImage)):
        return content.media_type.startswith("image/")
    if isinstance(content, ImageUrl):
        return True
    if isinstance(content, dict):
        return any(_contains_image(value) for value in content.values())
    if isinstance(content, (list, tuple)):
        return any(_contains_image(value) for value in content)
    return False


def validate_save_messages(
    *message_groups: Sequence[ModelMessage],
    has_vision: bool = False,
) -> None:
    """Reject image content only when the live engine has no native vision.

    A vision-capable engine saves image messages through the payload-less media
    path; a non-vision engine keeps the pre-M5 refusal so an image session is
    never saved without a way to replay it.
    """
    if has_vision:
        return
    for messages in message_groups:
        for message in messages:
            for part in message.parts:
                if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                    raise VisionUnsupported("image input requires M5 vision support")
                if isinstance(part, ToolReturnPart) and _contains_image(part.content):
                    raise VisionUnsupported("image input requires M5 vision support")


def build_save_snapshot(
    *,
    run_id: str,
    session_id: str,
    messages: Sequence[ModelMessage],
) -> ContinuableSnapshot:
    """Build the canonical harness snapshot without retaining caller message objects."""
    return ContinuableSnapshot(
        run_id=run_id,
        step_index=0,
        messages=deepcopy(list(messages)),
        conversation_id=session_id,
        agent_name="ds4py",
    )


def build_save_record(  # noqa: PLR0913 - The pure builder mirrors the save record's explicit fields.
    *,
    snapshot: ContinuableSnapshot,
    session_id: str,
    model_id: int,
    quant_bits: int,
    ctx: int,
    title: str,
    created_at: str,
    last_used: str,
    payload_bytes: int,
    tokens: Sequence[int],
    segments: Sequence[SegmentProvenance],
    request_view: Sequence[ModelMessage] | None = None,
    family: str | None = None,
) -> SaveRecord:
    """Build one save record, computing only token count and digest.

    A non-``None`` ``family`` selects v3 with an explicit model-family string;
    family-less writers stay v2 so old readers keep consuming them.
    """
    return SaveRecord(
        session_id=session_id,
        conversation_id=session_id,
        run_id=snapshot.run_id,
        step_index=snapshot.step_index,
        model_id=model_id,
        quant_bits=quant_bits,
        ctx=ctx,
        title=title,
        created_at=created_at,
        last_used=last_used,
        payload_bytes=payload_bytes,
        tokens=len(tokens),
        tokens_sha256=token_digest(tokens),
        segments=tuple(segments),
        request_view=None if request_view is None else tuple(request_view),
        model_family=family,
        version=SAVE_FORMAT_VERSION_V3 if family is not None else SAVE_FORMAT_VERSION,
    )
