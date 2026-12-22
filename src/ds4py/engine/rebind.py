"""Validate a transcript replacement and rebind it through the engine worker.

Replacement never writes history: `SessionHistory` commits the validated tokens
and segments only after the worker has restored a checkpoint or rebuilt from
zero.
"""

from typing import TYPE_CHECKING

from ds4py.errors import EngineError

from .events import Synced
from .native_restore import restore_native_tokens
from .plan import Plan
from .transcript import validate_segment_coverage
from .vision import covered_spans, validate_vision_spans
from .worker import ResetJob, SyncJob

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .history import SessionHistory
    from .session import Session
    from .transcript import TranscriptReplacement
    from .vision import VisionSpan


def replace_transcript(
    session: Session,
    history: SessionHistory,
    replacement: TranscriptReplacement,
    *,
    reason: str,
) -> Plan:
    """Validate, then sync the replacement tokens; return the worker's plan."""
    validate_segment_coverage(replacement.segments, len(replacement.tokens))
    validate_vision_spans(replacement.vision_spans, len(replacement.tokens))
    original, valid = session._worker.call(
        lambda e, native: (tuple(native.tokens()), native.checkpoint_valid())
    ).result()
    # The native prefix may lag the Python transcript (a pending EOS), so only
    # spans fully inside the prefix are restored on rollback.
    original_spans = covered_spans(history.vision_spans, len(original))
    if not replacement.tokens:
        # Native sync rejects empty prompts; reset also disposes checkpoints.
        try:
            list(session._job_events(ResetJob()))
        except BaseException as error:
            _restore_after_cleanup_failure(session, original, valid=valid, error=error, vision_spans=original_spans)
            raise
        history.clear_checkpoints()
        return Plan("rebuild", 0, 0, fits=True, checkpoint=None)
    images = replacement.register_images()
    if images:
        # A reserve-recovery/compaction replacement can introduce newly rendered
        # images; register them so the sync's set_vision_spans can rebuild by
        # fingerprint. Stale pool entries are pruned on the next successful sync.
        session._register_vision_images(images)
    try:
        plan = _sync_replacement(session, replacement, reason=reason)
    except BaseException:
        _restore_native(session, original, valid=valid, vision_spans=original_spans)
        raise
    try:
        for key, length in history.checkpoint_tokens.items():
            if length > len(replacement.tokens):
                history.dispose_checkpoint(key)
                history.forget_checkpoint(key)
    except BaseException as error:
        _restore_after_cleanup_failure(session, original, valid=valid, error=error, vision_spans=original_spans)
        raise
    return plan


def _restore_after_cleanup_failure(
    session: Session,
    original: tuple[int, ...],
    *,
    valid: bool,
    error: BaseException,
    vision_spans: Sequence[VisionSpan],
) -> None:
    _restore_native(session, original, valid=valid, vision_spans=vision_spans)
    # Disposal may already have removed checkpoints or failed to release a
    # native resource. Restored tokens alone do not make that worker reusable.
    session.poison(error)


def _sync_replacement(session: Session, replacement: TranscriptReplacement, *, reason: str) -> Plan:
    plan: Plan | None = None
    for event in session._job_events(SyncJob(replacement.tokens, replacement.vision_spans)):
        if isinstance(event, Synced):
            plan = event.plan
    if plan is None:
        raise EngineError(f"transcript replacement ({reason}) did not complete")
    return plan


def _restore_native(
    session: Session,
    original: tuple[int, ...],
    *,
    valid: bool,
    vision_spans: Sequence[VisionSpan],
) -> None:
    # A failed sync may already have invalidated/rebuilt part of KV. Restore the
    # prior native prefix, not necessarily all Python tokens: a pending EOS may
    # not have been evaluated yet. Ignore cancellation and emit no usage sync.
    session._worker.call(
        lambda e, native: restore_native_tokens(
            native,
            original,
            valid=valid,
            poison=session._poison_worker,
            vision_spans=vision_spans,
        )
    ).result()
