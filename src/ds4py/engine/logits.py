"""Lazy logits access and canonical-plus-staged pre-sample decode metadata."""

from array import array
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ds4py._native.protocol import SessionHandle


class LogitsView:
    """A worker-thread view passed to each registered pre-sample hook.

    The float buffer is allocated once per generation invocation. Native logits
    are copied only when logits() is called; the returned memory view remains
    backed by that same buffer on later calls.

    During multi-token staging, metadata includes the accepted tentative prefix;
    transcript and public events still change only after native commit. Hooks
    must not call engine, session, harness, cancellation, or blocking-I/O APIs.
    They run synchronously on the native worker thread, so those calls can
    deadlock the worker. Use only this view and hook-owned state. Cooperative
    speculative hooks are not invoked for each token inside a native block;
    their region predicate decides where ordinary one-token invocation resumes.
    """

    def __init__(self, session: SessionHandle, vocab_size: int) -> None:
        self._session = session
        self._vocab_size = vocab_size
        self._buffer = array("f", [0.0]) * vocab_size
        self._position = 0
        self._in_think = False
        self._think_tokens = 0
        self._parser_state: str | None = None
        self._sampled_tokens: Sequence[int] = ()
        self._sampled_snapshot: tuple[int, ...] | None = None

    @property
    def position(self) -> int:
        """Logical canonical-plus-staged position before this sample."""
        return self._position

    @property
    def in_think(self) -> bool:
        """Parser/control thinking state, not the display decoder state."""
        return self._in_think

    @property
    def think_tokens(self) -> int:
        """Canonical plus staged tokens counted in the current think block."""
        return self._think_tokens

    @property
    def parser_state(self) -> str | None:
        """Current parser phase, or None for raw rounds."""
        return self._parser_state

    @property
    def sampled_tokens(self) -> tuple[int, ...]:
        """Immutable canonical-plus-staged sampled IDs for this assistant round."""
        if self._sampled_snapshot is None:
            self._sampled_snapshot = tuple(self._sampled_tokens)
        return self._sampled_snapshot

    def _update(
        self,
        *,
        position: int,
        in_think: bool,
        think_tokens: int,
        parser_state: str | None,
        sampled_tokens: Sequence[int],
    ) -> None:
        self._position = position
        self._in_think = in_think
        self._think_tokens = think_tokens
        self._parser_state = parser_state
        self._sampled_tokens = sampled_tokens
        self._sampled_snapshot = None

    def logits(self) -> memoryview:
        """Copy and return a view of this invocation's reusable float buffer."""
        self._session.copy_logits(self._buffer)
        return memoryview(self._buffer)

    def set_logits(self, values: Sequence[float]) -> None:
        """Replace native logits after checking the exact vocabulary length."""
        if len(values) != self._vocab_size:
            raise ValueError(f"logits buffer must equal the vocabulary size ({self._vocab_size})")
        self._session.set_logits(values)

    def bias(self, token_id: int, delta: float) -> None:
        """Add delta to one token's logit through the copy/set facade methods."""
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("token ID must be an integer")
        if not 0 <= token_id < self._vocab_size:
            raise ValueError(f"token ID must be in [0, {self._vocab_size})")
        self.logits()
        self._buffer[token_id] += delta
        self.set_logits(self._buffer)


class CooperativeLogitsHook(Protocol):
    """Opt-in hook that permits native speculation outside selected regions.

    ``requires_plain_decode`` runs synchronously on the worker thread before
    each native block and after each staged token that is not the final token
    of its block. Only a return value of ``False`` permits native blocks; any
    other value, including ``None``, keeps the ordinary one-token path, where
    ``__call__`` runs before each block-leading sample. If a native block
    changes the requested region, the step rewinds before the boundary token
    and replays it so plain decoding resumes with fresh logits. The predicate
    must not call engine, session, cancellation, or blocking-I/O APIs. A
    predicate exception rewinds the committed block, re-raises the original
    error, and poisons the worker only when that cleanup fails.
    """

    def __call__(self, view: LogitsView) -> None:
        """Inspect or modify logits on the ordinary one-token decode path."""
        ...

    def requires_plain_decode(self, *, in_think: bool) -> bool:
        """Return False to allow native blocks, or any other value to stay plain."""
        ...


type LogitsHook = Callable[[LogitsView], None] | CooperativeLogitsHook
