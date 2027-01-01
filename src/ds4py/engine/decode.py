"""Token acceptance and commit policy separated from native decode steps."""

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import TYPE_CHECKING, Never, Protocol, cast

from ds4py._native.protocol import StopClass, SyncStatus
from ds4py.errors import EngineError

from .events import Event, Token
from .logits import LogitsHook, LogitsView
from .pause import ControlSpan

if TYPE_CHECKING:
    from collections.abc import Callable

    from ds4py._native.protocol import EngineHandle, SessionHandle

    from .sampling import Rng, SamplingPolicy
    from .stream import RoundStream
    from .transcript import Transcript


class Verdict(Enum):
    CONTINUE = auto()
    STOP_BEFORE = auto()
    STOP_AFTER = auto()


@dataclass(frozen=True)
class GenerateJob:
    sampling: SamplingPolicy
    rng: Rng
    max_tokens: int
    transcript: Transcript
    reserve: int = 1
    think_mode: int | None = None
    stream: RoundStream | None = None
    logits_hooks: tuple[LogitsHook, ...] = ()
    control: ControlSpan = field(default_factory=ControlSpan)
    resume: bool = False
    sampled_tokens: list[int] = field(default_factory=list)
    decode_step: DecodeStep | None = None

    def __post_init__(self) -> None:
        if self.stream is not None and self.stream.control is not self.control:
            raise ValueError("stream and job control must be identical")


@dataclass
class _DecodeOverlay:
    block_position: int
    stream: RoundStream | None
    control: ControlSpan
    sampled_tokens: list[int]
    accepted: int
    reason: str | None
    finalized: bool
    finish_parser: bool | None
    verdict: Verdict
    token_ids: list[int] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)


class DecodeContext:
    def __init__(  # noqa: PLR0913 - Decode context mirrors the native round dependencies.
        self,
        engine: EngineHandle,
        job: GenerateJob,
        *,
        limit: int,
        limit_reason: str,
        cancelled: Callable[[], bool],
        emit: Callable[[Event], None],
        session: SessionHandle | None = None,
        poison: Callable[[BaseException], None] | None = None,
    ) -> None:
        self.rng = job.rng.state
        self.reason: str | None = None
        self._engine, self._job = engine, job
        self._limit, self._limit_reason = limit, limit_reason
        self._cancelled, self._emit = cancelled, emit
        self._session = session
        self._poison = poison
        self._accepted = 0
        self._committed = False
        self._sampled_tokens = job.stream.sampled_tokens if job.stream is not None else job.sampled_tokens
        self._logits_view = (
            LogitsView(cast("SessionHandle", session), engine.info().vocab_size) if job.logits_hooks else None
        )
        self._verdict = Verdict.CONTINUE
        self._overlay: _DecodeOverlay | None = None
        self.finalized = False
        self._finish_parser: bool | None = None

    def poison(self, error: BaseException) -> Never:
        """Mark native state as uncertain and re-raise the exact fatal error."""
        if self._poison is not None:
            self._poison(error)
        raise error

    @property
    def staging(self) -> bool:
        return self._overlay is not None

    @property
    def remaining(self) -> int:
        """Tokens still available to this round, including the next first token."""
        return self._limit - self._accepted

    def _require_staging(self) -> _DecodeOverlay:
        if self._overlay is None:
            raise EngineError("decode staging block is not active")
        return self._overlay

    def _reject_staging(self) -> None:
        if self.staging:
            raise EngineError("direct decode operation is not allowed while staging")

    def begin_staging(self) -> None:
        if self.staging:
            raise EngineError("decode staging block is already active")
        if self._session is None:
            raise EngineError("decode staging requires a native session")
        stream = self._job.stream.fork() if self._job.stream is not None else None
        control = stream.control if stream is not None else self._job.control.fork()
        sampled_tokens = stream.sampled_tokens if stream is not None else list(self._sampled_tokens)
        self._overlay = _DecodeOverlay(
            block_position=self._session.pos(),
            stream=stream,
            control=control,
            sampled_tokens=sampled_tokens,
            accepted=self._accepted,
            reason=self.reason,
            finalized=self.finalized,
            finish_parser=self._finish_parser,
            verdict=self._verdict,
        )

    def discard(self) -> None:
        overlay = self._require_staging()
        self._accepted = overlay.accepted
        self.reason = overlay.reason
        self.finalized = overlay.finalized
        self._finish_parser = overlay.finish_parser
        self._verdict = overlay.verdict
        self._overlay = None

    def _publish(self, event: Event) -> None:
        if self._overlay is not None:
            self._overlay.events.append(event)
        else:
            self._emit(event)

    def before_sample(self) -> None:
        if self._logits_view is not None:
            if self._session is None:
                raise AssertionError("logits hooks require a native session")
            overlay = self._overlay
            stream = overlay.stream if overlay is not None else self._job.stream
            sampled_tokens = overlay.sampled_tokens if overlay is not None else self._sampled_tokens
            position = overlay.block_position + len(overlay.token_ids) if overlay is not None else self._session.pos()
            self._logits_view._update(
                position=position,
                in_think=bool(stream and stream.snapshot.in_think),
                think_tokens=stream.think_tokens if stream is not None else 0,
                parser_state=stream.snapshot.state if stream is not None else None,
                sampled_tokens=sampled_tokens,
            )
            for hook in self._job.logits_hooks:
                hook(self._logits_view)

    def requires_plain_decode(self) -> bool:
        """Return whether the current token must bypass native multi-token decode."""
        if not self._job.logits_hooks:
            return False
        overlay = self._overlay
        stream = overlay.stream if overlay is not None else self._job.stream
        if stream is None:
            return True
        in_think = stream.snapshot.in_think
        for hook in self._job.logits_hooks:
            predicate = getattr(hook, "requires_plain_decode", None)
            # Only a literal False permits native blocks; a predicate that
            # forgets to return (None) must not fail open.
            if not callable(predicate) or predicate(in_think=in_think) is not False:
                return True
        return False

    def is_stop(self, token: int) -> bool:
        if self._job.think_mode is None:
            return self._engine.is_stop(token)
        return self._engine.is_stop_for_think_mode(token, self._job.think_mode)

    def stop_reason(self, token: int) -> str:
        stop_class = self._engine.stop_class(token)
        if stop_class == StopClass.PROTOCOL:
            return "protocol_stop"
        if self._engine.is_thinking_control(token):
            return "think_control_stop"
        return "stop_token"

    def sample(self, session: SessionHandle) -> int:
        policy = self.sampling()
        return session.sample(policy.temperature, policy.top_k, policy.top_p, policy.min_p, self.rng)

    def sampling(self) -> SamplingPolicy:
        policy = self._job.sampling
        overlay = self._overlay
        stream = overlay.stream if overlay is not None else self._job.stream
        if stream is not None and stream.parser.wants_greedy_sampling():
            return replace(policy, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0)
        return policy

    def cancelled(self) -> bool:
        return self._cancelled()

    def eos(self) -> int:
        return self._engine.eos()

    def exact_sampling_restart_required(self, previous: SamplingPolicy) -> bool:
        """Whether an exact-sampling suffix used an obsolete parser policy."""
        return (
            self._engine.info().mtp_exact_sampling
            and self._job.sampling.temperature > 0
            and self.sampling() != previous
        )

    def accept(self, token: int) -> Verdict:
        if self.finalized:
            return Verdict.STOP_AFTER
        if self.is_stop(token):
            reason = self.stop_reason(token)
            self.finish(reason, finish_parser=reason == "stop_token")
            self._verdict = Verdict.STOP_BEFORE
            return self._verdict
        self._accepted += 1
        if self._accepted >= self._limit:
            self.reason = self._limit_reason
            self._verdict = Verdict.STOP_AFTER
        else:
            self._verdict = Verdict.CONTINUE
        return self._verdict

    def _observe_token(
        self,
        token: int,
        verdict: Verdict,
        *,
        stream: RoundStream | None,
        control: ControlSpan,
        sampled_tokens: list[int],
    ) -> Verdict:
        text = self._engine.token_text(token)
        self._publish(Token(token, text))
        if stream is not None:
            stream.observe(token, text, self._publish)
        elif control.sequences:
            control.feed(text)
        # Stop sequences can pause a raw round before any hook is registered.
        if stream is None and (self._logits_view is not None or control.sequences):
            sampled_tokens.append(token)
        if stream is not None and stream.malformed:
            self.finish("parser_error")
            verdict = Verdict.STOP_AFTER
        elif stream is not None and stream.complete:
            self.finish("tool_call_complete", finish_parser=False)
            verdict = Verdict.STOP_AFTER
        elif control.stop_sequence is not None:
            self.finish("stop_sequence")
            verdict = Verdict.STOP_AFTER
        self._verdict = verdict
        return verdict

    def _append_transcript(self, tokens: list[int]) -> None:
        if not tokens:
            return
        if self._committed:
            self._job.transcript.extend(tokens)
        else:
            segments = self._job.transcript.segments
            if self._job.resume and segments and segments[-1].kind == "assistant":
                self._job.transcript.extend(tokens)
            else:
                self._job.transcript.append(tokens, "assistant")
            self._committed = True

    def _note_retained(self, token: int) -> None:
        if self._session is not None:
            self._session.note_output(token)

    def commit(self, token: int, verdict: Verdict | None = None) -> Verdict:
        """Publish an evaluated token, then observe its streaming state."""
        self._reject_staging()
        if self.finalized:
            return Verdict.STOP_AFTER
        verdict = self._verdict if verdict is None else verdict
        self._append_transcript([token])
        self._note_retained(token)
        return self._observe_token(
            token,
            verdict,
            stream=self._job.stream,
            control=self._job.control,
            sampled_tokens=self._sampled_tokens,
        )

    def stage(self, token: int, verdict: Verdict | None = None) -> Verdict:
        overlay = self._require_staging()
        if self.finalized:
            return Verdict.STOP_AFTER
        verdict = self._verdict if verdict is None else verdict
        overlay.token_ids.append(token)
        return self._observe_token(
            token,
            verdict,
            stream=overlay.stream,
            control=overlay.control,
            sampled_tokens=overlay.sampled_tokens,
        )

    def publish(self) -> None:
        overlay = self._require_staging()
        self._append_transcript(overlay.token_ids)
        for token in overlay.token_ids:
            self._note_retained(token)
        if self._job.stream is not None:
            if overlay.stream is None:
                raise AssertionError("chat staging requires a stream overlay")
            self._job.stream.restore(overlay.stream.capture())
        else:
            self._job.control.restore(overlay.control.capture())
            self._sampled_tokens[:] = overlay.sampled_tokens
        events = overlay.events
        self._overlay = None
        for event in events:
            self._emit(event)

    def finish(self, reason: str, *, finish_parser: bool = True) -> None:
        """Set the terminal reason without changing accepted-token counters."""
        self.reason = reason
        self.finalized = True
        self._finish_parser = finish_parser
        self._verdict = Verdict.STOP_AFTER

    def resume(self) -> None:
        self._reject_staging()
        if self._job.stream is not None:
            self._job.stream.resume()
        else:
            self._job.control.resume()
        self.reason = None
        self.finalized = False
        self._finish_parser = None
        self._verdict = Verdict.CONTINUE

    def finalize(self) -> None:
        self._reject_staging()
        stream = self._job.stream
        if stream is None or self.reason in (
            "interrupted",
            "context_reserve",
            "stop_sequence",
        ):
            return
        finish_parser = self._finish_parser
        if finish_parser is None:
            finish_parser = self.reason in ("stop_token", "max_tokens")
        stream.finalize(parser=finish_parser, emit=self._publish)
        if stream.malformed:
            self.reason = "parser_error"
        elif stream.complete:
            self.reason = "tool_call_complete"
        elif stream.stop_sequence is not None:
            self.reason = "stop_sequence"
        stream.emit_calls(self._publish)


class DecodeStep(Protocol):
    hooks_every_sample: bool

    def run(self, session: SessionHandle, ctx: DecodeContext) -> None: ...


class PlainDecodeContext(Protocol):
    """Acceptance policy used by the shared single-token decode loop."""

    def cancelled(self) -> bool: ...
    def before_sample(self) -> None: ...
    def sample(self, session: SessionHandle) -> int: ...
    def accept(self, token: int) -> Verdict: ...
    def commit(self, token: int) -> Verdict: ...


def _run_plain_once(session: SessionHandle, ctx: PlainDecodeContext) -> bool:
    if ctx.cancelled():
        return False
    ctx.before_sample()
    token = ctx.sample(session)
    if token < 0:
        raise EngineError("cannot sample: the session state is not valid; sync first")
    verdict = ctx.accept(token)
    if verdict is Verdict.STOP_BEFORE:
        return False
    session.eval(token)
    return ctx.commit(token) is not Verdict.STOP_AFTER


class PlainStep:
    hooks_every_sample = True

    def run(self, session: SessionHandle, ctx: PlainDecodeContext) -> None:
        while _run_plain_once(session, ctx):
            pass


@dataclass(frozen=True)
class _SpeculativeBlock:
    session: SessionHandle
    verdict: Verdict
    start: int
    sampling: SamplingPolicy
    tokens: list[int]


class SpeculativeStep:
    """Native multi-token blocks with the shared tentative publication boundary."""

    hooks_every_sample = False

    def run(self, session: SessionHandle, ctx: DecodeContext) -> None:
        while not ctx.cancelled():
            if ctx.requires_plain_decode():
                if not _run_plain_once(session, ctx):
                    return
                continue
            ctx.before_sample()
            token = ctx.sample(session)
            if token < 0:
                raise EngineError("cannot sample: the session state is not valid; sync first")
            remaining = ctx.remaining
            ctx.begin_staging()
            verdict = ctx.accept(token)
            if verdict is Verdict.STOP_BEFORE:
                ctx.publish()
                return
            block_start = session.pos()
            sampling = ctx.sampling()
            try:
                tokens = session.eval_speculative(token, remaining, ctx.eos(), sampling, ctx.rng)
            except BaseException as error:  # noqa: BLE001 - Any native exit leaves the speculative block uncertain.
                ctx.poison(error)
            if not tokens:
                ctx.discard()
                if ctx.cancelled():
                    return
                raise EngineError("decode returned no tokens")
            block = _SpeculativeBlock(session, verdict, block_start, sampling, tokens)
            if self._run_block(ctx, block):
                return

    def _run_block(self, ctx: DecodeContext, block: _SpeculativeBlock) -> bool:
        terminal = False
        restart_token = None
        boundary_index = 0
        kept = 0
        try:
            for index, current in enumerate(block.tokens):
                current_verdict = block.verdict if index == 0 else ctx.accept(current)
                if current_verdict is Verdict.STOP_BEFORE:
                    terminal = True
                    kept = index
                    break
                # Native already evaluated and committed every returned token.
                current_verdict = ctx.stage(current, current_verdict)
                kept = index + 1
                if current_verdict is Verdict.STOP_AFTER:
                    terminal = True
                    break
                if index + 1 < len(block.tokens) and (
                    ctx.requires_plain_decode() or ctx.exact_sampling_restart_required(block.sampling)
                ):
                    # Rewind before this token and replay it so the next sample
                    # recomputes logits at the boundary position, then continue
                    # with one-token hook invocations or greedy sampling.
                    restart_token = current
                    boundary_index = index
                    break
        except BaseException as error:
            try:
                if block.session.pos() > block.start:
                    block.session.rewind(block.start)
                ctx.discard()
            except BaseException:  # noqa: BLE001 - Cleanup failure leaves the native block uncertain.
                ctx.poison(error)
            raise

        target = block.start + (boundary_index if restart_token is not None else kept)
        try:
            if block.session.pos() > target:
                block.session.rewind(target)
            restored = True
            if restart_token is not None:
                restored = self._replay_restart(block.session, restart_token, ctx.cancelled)
            if not restored:
                if block.session.pos() > block.start:
                    block.session.rewind(block.start)
                ctx.discard()
                return False
        except BaseException as error:  # noqa: BLE001 - Rewind/replay failures leave the native prefix uncertain.
            ctx.poison(error)
        ctx.publish()
        return terminal and restart_token is None

    @staticmethod
    def _replay_restart(session: SessionHandle, token: int, cancelled: Callable[[], bool]) -> bool:
        prefix = session.tokens()
        if session.common_prefix(prefix) != len(prefix):
            status = session.sync(prefix, cancel=cancelled)
            if status is not SyncStatus.DONE:
                if cancelled():
                    return False
                raise EngineError("speculative restart was interrupted during replay")
        session.eval(token)
        return True


def _default_decode_step(engine: EngineHandle, *, embedded_mtp: bool) -> DecodeStep:
    info = engine.info()
    if embedded_mtp and info.mtp_draft_tokens > 1 and info.has_speculative:
        return SpeculativeStep()
    return PlainStep()


def _begin_generation(session: SessionHandle, job: GenerateJob) -> None:
    if job.sampling.presence_penalty and not session.presence_penalty_supported():
        raise EngineError("presence penalty is not supported by this legacy libds4")
    if not job.resume:
        session.begin_sampling(job.sampling.presence_penalty)


def generate(  # noqa: PLR0913 - Generation accepts the complete native round context.
    engine: EngineHandle,
    session: SessionHandle,
    job: GenerateJob,
    *,
    cancelled: Callable[[], bool],
    emit: Callable[[Event], None],
    step: DecodeStep | None = None,
    poison: Callable[[BaseException], None] | None = None,
    embedded_mtp: bool = False,
) -> str:
    room = session.ctx() - session.pos()
    limit = min(job.max_tokens, max(room - job.reserve, 0))
    limit_reason = "max_tokens" if job.max_tokens <= room - job.reserve else "context_reserve"
    decode_step = _default_decode_step(engine, embedded_mtp=embedded_mtp) if step is None else step
    _begin_generation(session, job)
    if job.logits_hooks and not decode_step.hooks_every_sample and type(decode_step) is not SpeculativeStep:
        decode_step = PlainStep()
    ctx = DecodeContext(
        engine,
        job,
        limit=limit,
        limit_reason=limit_reason,
        cancelled=cancelled,
        emit=emit,
        session=session,
        poison=poison,
    )
    if job.resume:
        ctx.resume()
    if limit <= 0:
        ctx.reason = limit_reason
    elif not ctx.finalized:
        try:
            decode_step.run(session, ctx)
        except BaseException:
            if ctx.staging:
                ctx.discard()
            raise
        if ctx.staging:
            ctx.discard()
            raise EngineError("decode returned with an active staging block")
        if ctx.reason is None:
            if cancelled():
                ctx.reason = "interrupted"
            else:
                raise EngineError("decode returned no tokens")
    ctx.finalize()
    if ctx.reason is None:
        raise AssertionError("finalized decode requires a stop reason")
    return ctx.reason
