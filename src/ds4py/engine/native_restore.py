"""Worker-confined, fail-closed restoration of the actual native token prefix."""

from typing import TYPE_CHECKING

from ds4py._native.protocol import SessionHandle, SyncStatus
from ds4py.errors import EngineError

from .vision import validate_vision_spans

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .vision import VisionSpan


def restore_native_tokens(
    native: SessionHandle,
    tokens: Sequence[int],
    *,
    valid: bool,
    poison: Callable[[BaseException], None],
    vision_spans: Sequence[VisionSpan] = (),
) -> None:
    """Rebuild without cancellation or events; poison if restoration is uncertain."""
    try:
        if not valid:
            native.invalidate()
        if not tokens:
            native.rewind(0)
            # An empty prefix has no image state; drop any retained spans.
            native.clear_vision_spans()
        else:
            _sync_tokens(native, tokens, vision_spans)
        if not valid:
            native.invalidate()
    except BaseException as error:
        poison(error)
        raise


def _sync_tokens(
    native: SessionHandle,
    tokens: Sequence[int],
    vision_spans: Sequence[VisionSpan],
) -> None:
    full = len(tokens) == native.ctx()
    target = tokens[:-1] if full else tokens
    if vision_spans:
        # Validate against the exact target (including the full-context suffix
        # eval) before any native call so a bounds-checking library cannot be
        # handed an out-of-range or overlapping span.
        try:
            validate_vision_spans(vision_spans, len(target))
        except ValueError as error:
            raise EngineError(f"vision spans do not fit the restored native prefix: {error}") from error
        native.set_vision_spans(vision_spans)
        status = native.sync_multimodal(target)
    else:
        status = native.sync(target)
    if status is not SyncStatus.DONE:
        raise EngineError("native token restoration did not complete")
    if full:
        native.eval(tokens[-1])
