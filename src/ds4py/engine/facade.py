"""The engine facade: one worker owning all native handles.

``Engine`` is the read-only owner of the native engine, its sampling policy, and
the low-level token/render dispatch the session and binder reuse. It lives in its
own module so ``session.py`` stays focused on the exclusively owned ``Session``
round lifecycle; the two remain mutually reachable through a lazy import at the
``session()`` construction seam.
"""

import threading
from typing import TYPE_CHECKING

from ds4py._native.protocol import EngineConfig, Native, SamplingOptionsInput
from ds4py.errors import EngineError

from .sampling import SamplingOverrides, SamplingPolicy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .session import Session
    from .worker import EngineWorker


class Engine:
    def __init__(
        self,
        native: Native,
        worker: EngineWorker,
        config: EngineConfig,
        think: int,
        sampling_overrides: SamplingOverrides,
    ) -> None:
        self.native, self._worker = native, worker
        self.info, self.config, self.think = worker.info, config, think
        self.sampling_defaults = SamplingPolicy(seed=sampling_overrides.seed)
        self._sampling_overrides = sampling_overrides
        self._session: Session | None = None
        self._session_lock = threading.Lock()
        self._refresh_sampling()

    def _resolve_sampling(self, *, think: int | None = None) -> SamplingPolicy:
        overrides = self._sampling_overrides
        uses_native_defaults = self.info.is_qwen4_35b or self.info.is_mistral5
        if not uses_native_defaults or not self.info.has_native_sampling_defaults:
            return SamplingPolicy.for_engine(
                self.info,
                temperature=overrides.temperature,
                top_p=overrides.top_p,
                min_p=overrides.min_p,
                top_k=overrides.top_k,
                seed=overrides.seed,
                presence_penalty=overrides.presence_penalty,
            )
        base = SamplingPolicy.for_engine(self.info)
        options = SamplingOptionsInput(
            temperature=overrides.temperature if overrides.temperature is not None else base.temperature,
            top_p=overrides.top_p if overrides.top_p is not None else base.top_p,
            min_p=overrides.min_p if overrides.min_p is not None else base.min_p,
            top_k=overrides.top_k if overrides.top_k is not None else base.top_k,
            presence_penalty=(
                overrides.presence_penalty if overrides.presence_penalty is not None else base.presence_penalty
            ),
            temperature_set=overrides.temperature is not None,
            top_p_set=overrides.top_p is not None,
            min_p_set=overrides.min_p is not None,
            top_k_set=overrides.top_k is not None,
            presence_penalty_set=overrides.presence_penalty is not None,
        )
        options = self._worker.call(
            lambda e, s: e.apply_native_sampling_defaults(self.think if think is None else think, options)
        ).result()
        return SamplingPolicy(
            temperature=options.temperature,
            top_p=options.top_p,
            min_p=options.min_p,
            top_k=options.top_k,
            seed=overrides.seed,
            presence_penalty=options.presence_penalty,
        )

    def _refresh_sampling(self) -> SamplingPolicy:
        self.sampling_defaults = self._resolve_sampling()
        return self.sampling_defaults

    def configure_sampling(  # noqa: PLR0913 - Configuration mirrors the CLI's explicit sampling options.
        self,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
    ) -> SamplingPolicy:
        """Replace sampling overrides; a seed change requires an unopened session."""
        if seed is not None and seed != self._sampling_overrides.seed and self._session is not None:
            raise EngineError("seed must be configured before creating the session")
        self._sampling_overrides = SamplingOverrides(
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=self._sampling_overrides.seed if seed is None else seed,
        )
        return self._refresh_sampling()

    def tokenize(self, text: str, *, rendered: bool = False) -> list[int]:
        return self._worker.call(lambda e, s: e.tokenize(text, rendered=rendered)).result()

    def has_vision_encoder(self) -> bool:
        """True only when every symbol a vision session needs is present."""
        return self._worker.call(lambda e, s: e.has_vision_encoder()).result()

    def native_snapshot_supported(self) -> bool:
        """True when the in-memory session snapshot checkpoint works.

        Upstream dd23541 provides ``mistral5_session_save_payload`` for the disk
        staged payload, but ``ds4_session_payload_bytes`` has no Mistral branch,
        so ``ds4_session_save_snapshot`` fails for Mistral 5. The optional
        in-memory ``SYSTEM`` checkpoint is skipped for Mistral; the text disk
        cache and old families are unchanged.
        """
        return self._worker.native_snapshot_supported()

    def _chat_begin(self) -> list[int]:
        return self._worker.call(lambda e, s: e.chat_begin()).result()

    def _think_prefix(self, prefix: Sequence[int], mode: int) -> list[int]:
        return self._worker.call(lambda e, s: e.think_prefix(prefix, mode)).result()

    def _render_message(self, prefix: Sequence[int], role: str, content: str) -> list[int]:
        return self._worker.call(lambda e, s: e.render_message(prefix, role, content)).result()

    def _assistant_prefix(self, prefix: Sequence[int], mode: int) -> list[int]:
        return self._worker.call(lambda e, s: e.assistant_prefix(prefix, mode)).result()

    def _qwen_reasoning_effort(self, mode: int) -> str | None:
        return self._worker.call(lambda e, s: e.qwen_reasoning_effort(mode)).result()

    def token_text(self, token: int) -> bytes:
        return self._worker.call(lambda e, s: e.token_text(token)).result()

    def _eos(self) -> int:
        return self._worker.call(lambda e, s: e.eos()).result()

    def session(self) -> Session:
        from .session import Session  # noqa: PLC0415 - Break the facade/session import cycle at the construction seam.

        with self._session_lock:
            if self._session is not None:
                raise EngineError("one session per engine")
            self._session = Session(self)
            return self._session

    def close(self) -> None:
        with self._session_lock:
            session = self._session
        try:
            if session is not None:
                session.close()
        finally:
            self._worker.close()

    def __enter__(self) -> Engine:  # noqa: PYI034 - Self trips a ty circular-import bug across the facade/session split; Engine is the concrete receiver.
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
