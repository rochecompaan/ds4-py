"""Choose a whole-message, whole-tool-exchange tail from bound token ranges."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic_ai.messages import ModelRequest, ToolCallPart, ToolReturnPart

from ds4py._pydantic_ai_compat import instruction_state_wire_messages, is_framework_feedback, is_legacy_retry_prompt
from ds4py.binding_provenance import _content_hash, _legacy_content_hash
from ds4py.engine.transcript import TranscriptReplacement
from ds4py.errors import EngineError
from ds4py.message_metadata import DS4_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pydantic_ai.messages import ModelMessage

    from ds4py.binding import MessageBinder
    from ds4py.binding_provenance import BoundMessage
    from ds4py.engine.transcript import Segment


@dataclass(frozen=True)
class CompactionTail:
    snapshot: tuple[ModelMessage, ...]
    cut_messages: int
    bottom_tokens: int
    system_end_tokens: int
    retained: TranscriptReplacement
    binder_messages: tuple[ModelMessage, ...]
    """Wire forms aligned with messages; their hashes match the retained native segments."""

    @property
    def messages(self) -> tuple[ModelMessage, ...]:
        """Canonical retained history published to the caller."""
        return self.snapshot[self.cut_messages :]


def tail_boundary(bottom: int, system: int, budget: int, users: Sequence[int]) -> int:
    """C's nearest user boundary within the inclusive 2x scan, else target."""
    earliest = max(system, bottom - 2 * budget)
    return max((start for start in users if earliest <= start < bottom), default=max(system, bottom - budget))


def _system_end(segments: Sequence[Segment]) -> int:
    """Tokens of the leading keyless system segments that stay with the summary."""
    system_end = 0
    for segment in segments:
        if segment.kind != "system" or segment.meta.get("key"):
            break
        system_end = segment.end
    return system_end


def _cut_index(
    records: Sequence[BoundMessage], positions: Mapping[str, int], target_tokens: int, message_count: int
) -> int:
    """First message whose bound range reaches past the target."""
    cut = message_count
    for record in records:
        if record.end > target_tokens:
            cut = positions[record.key]
            break
    # Unrendered pending requests are always retained.
    return min(cut, positions[records[-1].key] + 1) if records else 0


def _bottom_tokens(
    messages: Sequence[ModelMessage],
    cut_messages: int,
    starts: Mapping[str, int],
    open_start_tokens: int | None,
    total_tokens: int,
) -> int:
    """Token start of the earliest retained bound message, else the open assistant."""
    return next(
        (
            starts[key]
            for message in messages[cut_messages:]
            if isinstance(key := (message.metadata or {}).get(DS4_KEY), str) and key in starts
        ),
        open_start_tokens if open_start_tokens is not None else total_tokens,
    )


def _note_start(bottom_tokens: int, segments: Sequence[Segment]) -> int:
    """Include notes immediately preceding the retained message, not a fragment."""
    for segment in reversed(segments):
        if segment.end == bottom_tokens and segment.kind == "note":
            bottom_tokens = segment.start
    return bottom_tokens


def _exchange_start(messages: Sequence[ModelMessage], cut: int) -> int:
    calls: dict[str, int] = {
        part.tool_call_id: index
        for index, message in enumerate(messages)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }
    while True:
        dependencies: list[int] = [cut]
        for index, message in enumerate(messages[cut:], start=cut):
            for part in message.parts:
                if not is_framework_feedback(part):
                    continue
                if isinstance(part, ToolReturnPart) or is_legacy_retry_prompt(part):
                    if part.tool_call_id:
                        dependencies.append(calls.get(part.tool_call_id, cut))
                else:
                    dependencies.append(max(0, index - 1))
        start = min(dependencies)
        if start >= cut:
            return cut
        cut = start


def _materialize_retained_instructions(
    binder: MessageBinder,
    messages: Sequence[ModelMessage],
    records: Sequence[BoundMessage],
    replacement: TranscriptReplacement,
    cut_messages: int,
) -> tuple[list[ModelMessage], TranscriptReplacement]:
    """Render retained requests whose wire projection changes when the prefix is cut."""
    if cut_messages == 0:
        return list(messages), replacement
    before = instruction_state_wire_messages(messages)
    after = instruction_state_wire_messages(messages[cut_messages:])
    binder_messages = list(after)
    records_by_key = {record.key: record for record in records}
    changed: list[tuple[BoundMessage, ModelRequest]] = []
    for index, (message, full_wire, tail_wire) in enumerate(
        zip(messages[cut_messages:], before[cut_messages:], after, strict=True)
    ):
        key = (message.metadata or {}).get(DS4_KEY)
        record = records_by_key.get(key) if isinstance(key, str) else None
        if (
            not (
                isinstance(message, ModelRequest)
                and isinstance(full_wire, ModelRequest)
                and isinstance(tail_wire, ModelRequest)
            )
            or record is None
        ):
            binder_messages[index] = message
            continue
        full_hash = _content_hash(full_wire)
        tail_hash = _content_hash(tail_wire)
        legacy_hash = _legacy_content_hash(message)
        legacy_valid = record.content_hash == legacy_hash
        projection_changed = full_hash != tail_hash
        # The bound hash must describe the tokens that remain after the cut.
        metadata_changed = record.content_hash not in (full_hash, _legacy_content_hash(full_wire)) and not legacy_valid
        if projection_changed or metadata_changed:
            binder_messages[index] = tail_wire
            changed.append((record, tail_wire))
        elif legacy_valid:
            binder_messages[index] = message
        else:
            binder_messages[index] = full_wire

    # Later ranges keep their original coordinates while earlier ranges are replaced.
    for record, wire in sorted(changed, key=lambda item: item[0].start, reverse=True):
        prefix = replacement.slice(0, record.start)
        rendered = binder.render_request(wire, prefix=prefix).slice(record.start)
        replacement = TranscriptReplacement.concat(
            replacement.slice(0, record.start), rendered, replacement.slice(record.end)
        )
    return binder_messages, replacement


def plan_tail(binder: MessageBinder, messages: Sequence[ModelMessage]) -> CompactionTail:
    """Plan without changing messages, provenance, or native state.

    Adoption on copies recovers keys lost by processed harness requests. Unchanged
    tokens come from the real transcript; retained instruction changes are rendered
    again when their earlier context is compacted away.
    """
    snapshot = binder.adopt(deepcopy(messages), publish=False)
    records = binder.records()
    transcript = binder.session.transcript
    tokens, segments = transcript.tokens, transcript.segments
    positions = {
        key: index
        for index, message in enumerate(snapshot)
        if isinstance(key := (message.metadata or {}).get(DS4_KEY), str)
    }
    missing = [record.key for record in records if record.key not in positions]
    if missing:
        raise EngineError(
            f"compaction history does not cover the bound transcript: missing {missing!r} from {sorted(positions)!r}"
        )
    system_end = _system_end(segments)
    budget = max(1, min(binder.session.engine.config.ctx // 10, 50_000))
    users = [segment.start for segment in segments if segment.kind == "user"]
    target = tail_boundary(len(tokens), system_end, budget, users)
    cut = _exchange_start(snapshot, _cut_index(records, positions, target, len(snapshot)))
    end = records[-1].end if records else system_end
    open_start = next(
        (
            segment.start
            for segment in segments
            if segment.start >= end and segment.kind == "assistant_prefix" and not segment.meta.get("key")
        ),
        None,
    )
    starts = {record.key: record.start for record in records}
    bottom = _note_start(_bottom_tokens(snapshot, cut, starts, open_start, len(tokens)), segments)
    replacement = TranscriptReplacement(tokens, segments)
    if bottom <= system_end:
        return CompactionTail(
            tuple(snapshot), cut, bottom, system_end, replacement.slice(bottom), tuple(snapshot[cut:])
        )
    binder_messages, replacement = _materialize_retained_instructions(binder, snapshot, records, replacement, cut)
    retained = replacement.slice(bottom)
    return CompactionTail(
        tuple(snapshot),
        cut,
        bottom,
        system_end,
        retained,
        tuple(binder_messages),
    )
