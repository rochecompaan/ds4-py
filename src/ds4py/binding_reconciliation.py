"""Reconcile canonical and prepared messages against bound transcript identities."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelRequestPart

from ds4py.binding_provenance import (
    BoundMessage,
    _digest,
    _key_recovery_hashes,
    _MessageProjection,
    _ProjectionPart,
    _recovery_projections,
)
from ds4py.message_metadata import DS4_KEY

if TYPE_CHECKING:
    from collections.abc import Sequence


def _split_exact_merges(
    bound_messages: Sequence[ModelMessage],
    candidates: list[ModelMessage],
) -> list[ModelMessage]:
    """Split only a unique exact merge of consecutive bound requests."""
    canonical: list[ModelMessage] = []
    changed = False
    for message in candidates:
        matches: list[list[ModelMessage]] = []
        if isinstance(message, ModelRequest) and not (message.metadata or {}).get(DS4_KEY):
            for start, first in enumerate(bound_messages):
                if not isinstance(first, ModelRequest):
                    continue
                parts = list(first.parts)
                instructions = first.instructions
                for end in range(start + 1, len(bound_messages)):
                    following = bound_messages[end]
                    if not isinstance(following, ModelRequest):
                        break
                    if bool(instructions) and bool(following.instructions) and instructions != following.instructions:
                        break
                    instructions = instructions or following.instructions
                    parts.extend(following.parts)
                    if parts == message.parts and instructions == message.instructions:
                        matches.append(list(bound_messages[start : end + 1]))
        if len(matches) == 1:
            canonical.extend(deepcopy(matches[0]))
            changed = True
        else:
            canonical.append(message)
    return canonical if changed else candidates


def _projection_hashes(projections: Sequence[_MessageProjection]) -> list[str]:
    """Hash already computed recovery projections without projecting them again."""
    return [_digest(projection) for projection in projections]


def _merge_bound_runs(
    bound_messages: Sequence[ModelMessage],
    records: Sequence[BoundMessage],
    candidates: list[ModelMessage],
    bound_projections: Sequence[_MessageProjection],
    candidate_projections: Sequence[_MessageProjection],
) -> list[ModelMessage]:
    """Recover a prepared merged request from its separate canonical requests.

    Match only a run of unkeyed requests, or requests whose keys are not bound,
    whose projected parts equal a missing bound request. A single unkeyed
    request is left to one-to-one recovery. A keyed match takes the bound
    record's key, so a stale candidate key is dropped, while canonical parts
    remain on the recovered request.
    """
    bound_keys = {record.key for record in records}
    candidate_keys = {key for message in candidates if (key := (message.metadata or {}).get(DS4_KEY))}
    missing = {
        record.key: (bound, bound_projections[index]["parts"])
        for index, (record, bound) in enumerate(zip(records, bound_messages, strict=True))
        if record.key not in candidate_keys and isinstance(bound, ModelRequest)
    }
    if not missing:
        return candidates
    result: list[ModelMessage] = []
    changed = False
    index = 0
    while index < len(candidates):
        if not missing:
            result.extend(candidates[index:])
            break
        candidate = candidates[index]
        matched = False
        candidate_key = (candidate.metadata or {}).get(DS4_KEY)
        if isinstance(candidate, ModelRequest) and (not candidate_key or candidate_key not in bound_keys):
            flattened: list[ModelRequestPart] = []
            flattened_projection: list[_ProjectionPart] = []
            max_parts = max(len(parts) for _, parts in missing.values())
            for end in range(index, len(candidates)):
                next_candidate = candidates[end]
                if not isinstance(next_candidate, ModelRequest):
                    break
                next_key = (next_candidate.metadata or {}).get(DS4_KEY)
                if next_key and next_key in bound_keys:
                    break
                flattened.extend(next_candidate.parts)
                flattened_projection.extend(candidate_projections[end]["parts"])
                for key, (bound, bound_projection) in missing.items():
                    if (
                        (end != index or candidate_key is not None)
                        and len(flattened_projection) == len(bound_projection)
                        and flattened_projection == bound_projection
                    ):
                        replacement = deepcopy(bound)
                        replacement.parts = deepcopy(flattened)
                        metadata = dict(replacement.metadata or {})
                        metadata[DS4_KEY] = key
                        replacement.metadata = metadata
                        result.append(replacement)
                        missing.pop(key)
                        index = end + 1
                        matched = True
                        changed = True
                        break
                if matched:
                    break
                if len(flattened_projection) >= max_parts:
                    break
        if not matched:
            result.append(candidate)
            index += 1
    return result if changed else candidates


def _recover_unkeyed(
    records: Sequence[BoundMessage],
    candidates: list[ModelMessage],
    bound_hashes: Sequence[str],
    candidate_hashes: Sequence[str],
) -> list[ModelMessage]:
    """Recover one-to-one unkeyed copies in order, leaving ambiguous counts alone."""
    claimed = {key for candidate in candidates if (key := (candidate.metadata or {}).get(DS4_KEY))}
    unclaimed: dict[str, list[tuple[int, str]]] = {}
    for index, (record, content) in enumerate(zip(records, bound_hashes, strict=True)):
        if record.key not in claimed:
            unclaimed.setdefault(content, []).append((index, record.key))
    unkeyed: dict[str, list[int]] = {}
    for position, (candidate, content) in enumerate(zip(candidates, candidate_hashes, strict=True)):
        if not (candidate.metadata or {}).get(DS4_KEY):
            unkeyed.setdefault(content, []).append(position)

    recovered = list(candidates)
    for content, positions in unkeyed.items():
        matches = unclaimed.get(content, ())
        if len(positions) != len(matches):
            continue
        for position, (_, key) in zip(positions, matches, strict=True):
            candidate = deepcopy(recovered[position])
            metadata = dict(candidate.metadata or {})
            metadata[DS4_KEY] = key
            candidate.metadata = metadata
            recovered[position] = candidate
    return recovered


def reconcile_requests(
    bound_messages: Sequence[ModelMessage],
    records: Sequence[BoundMessage],
    candidates: list[ModelMessage],
    *,
    assign_keys: bool = True,
) -> list[ModelMessage]:
    """Align split, merged, and one-to-one message forms with bound identities.

    Exact unique merges split into their bound requests. Separate canonical
    requests whose projected parts equal a missing bound request coalesce into
    that request while keeping canonical parts. Remaining unkeyed copies recover
    keys only when their recovery-hash counts agree with unclaimed bound copies.

    ``assign_keys=False`` performs only structural reconciliation. Projection
    uses this mode so recovered keys are published later rather than written to
    source messages before a plan is accepted.
    """
    reconciled = _split_exact_merges(bound_messages, candidates)
    candidate_keys = {key for message in reconciled if (key := (message.metadata or {}).get(DS4_KEY))}
    needs_merge = any(
        record.key not in candidate_keys and isinstance(bound, ModelRequest)
        for record, bound in zip(records, bound_messages, strict=True)
    )
    needs_unkeyed = assign_keys and any(not (message.metadata or {}).get(DS4_KEY) for message in reconciled)
    bound_projections = _recovery_projections(bound_messages) if needs_merge or needs_unkeyed else []
    candidate_projections = _recovery_projections(reconciled) if needs_merge or needs_unkeyed else []
    bound_hashes = _projection_hashes(bound_projections) if needs_unkeyed else []
    candidate_hashes = _projection_hashes(candidate_projections) if needs_unkeyed else []
    merged = (
        _merge_bound_runs(bound_messages, records, reconciled, bound_projections, candidate_projections)
        if needs_merge
        else reconciled
    )
    if needs_unkeyed:
        if merged is not reconciled:
            candidate_hashes = _key_recovery_hashes(merged)
        merged = _recover_unkeyed(records, merged, bound_hashes, candidate_hashes)
    return merged
