"""Pure construction of save snapshots and records from explicit values."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, override

import anyio
from pydantic_ai.messages import BinaryContent, BinaryImage, ImageUrl, ToolReturnPart, UserPromptPart
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, FileStepStore

from ds4py._pydantic_ai_compat import preserve_legacy_retry_metadata
from ds4py.errors import EngineError
from ds4py.store import SaveRecord, token_digest

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai.messages import ModelMessage

    from ds4py.store import SegmentProvenance


class DS4FileStepStore(FileStepStore):
    """Preserve serialized retry identity across the Harness 2.79 migration."""

    @override
    async def list_snapshots(self, *, run_id: str, include_interrupted: bool = False) -> list[ContinuableSnapshot]:
        snapshots = await super().list_snapshots(run_id=run_id, include_interrupted=include_interrupted)
        # Snapshot files are immutable per step. Re-read their raw JSON only to
        # recover retry fields that Pydantic AI drops during migration.
        texts = await anyio.to_thread.run_sync(self._sync_read_snapshot_texts, run_id)
        raw_by_step: dict[int, object] = {}
        for text in texts:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(data, Mapping) and type(data.get("step_index")) is int:
                raw_by_step[data["step_index"]] = data.get("messages")
        for snapshot in snapshots:
            preserve_legacy_retry_metadata(snapshot.messages, raw_by_step.get(snapshot.step_index))
        return snapshots

    @override
    async def latest_snapshot(self, *, run_id: str, include_interrupted: bool = False) -> ContinuableSnapshot | None:
        snapshot = await super().latest_snapshot(run_id=run_id, include_interrupted=include_interrupted)
        if snapshot is None:
            return None
        loaded = await anyio.to_thread.run_sync(self._sync_load_latest_snapshot, run_id, include_interrupted)
        if loaded is not None:
            preserve_legacy_retry_metadata(snapshot.messages, loaded[1])
        return snapshot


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


def validate_save_messages(*message_groups: Sequence[ModelMessage]) -> None:
    """Keep the existing M5 image-save refusal ahead of every save artifact."""
    for messages in message_groups:
        for message in messages:
            for part in message.parts:
                if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                    raise EngineError("image input requires M5 vision support")
                if isinstance(part, ToolReturnPart) and _contains_image(part.content):
                    raise EngineError("image input requires M5 vision support")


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
) -> SaveRecord:
    """Build one save record, computing only token count and digest."""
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
    )
