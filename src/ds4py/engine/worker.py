"""Serial job execution and native resource ownership on one daemon thread."""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, BinaryIO, cast, override

from typing_extensions import sentinel

from ds4py._native.protocol import (
    EngineConfig,
    EngineHandle,
    EngineInfo,
    Native,
    SessionHandle,
    Snapshot,
    SyncStatus,
)
from ds4py.errors import (
    CheckpointError,
    EmptyPromptError,
    EngineError,
    PayloadLoadError,
    PayloadMismatch,
    VisionUnsupported,
    WorkerPoisonedError,
)

from .compaction import SummaryJob, summarize
from .decode import GenerateJob, generate
from .events import (
    Checkpointed,
    Dropped,
    Event,
    Interrupted,
    Loaded,
    Prefill,
    Saved,
    Stopped,
    Synced,
)
from .plan import Plan, plan_sync

if TYPE_CHECKING:
    from types import FrameType

    from .transcript import Transcript
    from .vision import VisionSpan

    _InterruptHandler = Callable[[int, FrameType | None], object] | int | None

SYSTEM = "system"
_END = sentinel("_END")
_STOP = sentinel("_STOP")

# The tensor-parallel leader binds its transport with an upstream raw accept()
# that has no cancel API. A no-op handler for a dedicated signal gives that
# signal a disposition, so pthread_kill on the worker thread interrupts the
# blocking accept() with EINTR; ds4_tp_create then fails and the normal
# engine/lock cleanup runs instead of leaking. The handler is owned by a
# refcounted, lock-serialized install/restore so overlapping leader
# constructions cannot race each other into a SIG_DFL restore.
_TP_INTERRUPT_SIGNAL = signal.SIGUSR1
_TP_INTERRUPT_GRACE = 30.0  # Covers a slow inspection child before accept().

_interrupt_lock = threading.Lock()
_interrupt_count = 0
_interrupt_original: _InterruptHandler = None


def _ignore_signal(signum: int, frame: object) -> None:
    """No-op handler: gives _TP_INTERRUPT_SIGNAL a disposition, not an action."""


def _install_interrupt_handler() -> bool:
    """Install the no-op interrupt handler (refcounted); False when skipped.

    Installing a signal handler is main-thread-only. A background-thread open
    returns False immediately, before touching the refcount, so it never
    installs, increments, or later restores the handler. Only main-thread
    constructions increment the refcount; the first captures the original
    disposition and the last release restores it exactly once.
    """
    if threading.current_thread() is not threading.main_thread():
        return False
    global _interrupt_count, _interrupt_original  # noqa: PLW0603 - Module-level refcount ownership.
    with _interrupt_lock:
        if _interrupt_count == 0:
            _interrupt_original = signal.signal(_TP_INTERRUPT_SIGNAL, _ignore_signal)
        _interrupt_count += 1
        return True


def _restore_interrupt_handler() -> None:
    """Restore the original interrupt disposition when the last user releases it."""
    global _interrupt_count  # noqa: PLW0603 - Module-level refcount ownership.
    with _interrupt_lock:
        _interrupt_count -= 1
        if _interrupt_count == 0:
            signal.signal(_TP_INTERRUPT_SIGNAL, _interrupt_original)


def _interrupt_native_call(thread: threading.Thread, binding: threading.Event, ready: Future[EngineInfo]) -> None:
    """Interrupt a worker thread blocked in the TP bind window (native accept).

    The accept has no upstream cancel API, so the thread is interrupted with
    SIGUSR1 only while it is actually inside bind_tp_transport. The loop stops
    as soon as startup finishes or fails (``ready.done()``), so a successful
    startup racing the interrupt never spins out the full grace. A thread still
    in the inspection child is waited for briefly; a thread that already
    finished startup is never signalled.
    """
    deadline = time.monotonic() + _TP_INTERRUPT_GRACE
    while not ready.done() and thread.is_alive() and time.monotonic() < deadline:
        if binding.is_set():
            ident = thread.ident
            if ident is None:
                return
            try:
                signal.pthread_kill(ident, _TP_INTERRUPT_SIGNAL)
            except ValueError, OSError:
                return
            time.sleep(0.02)
        else:
            # Before the bind window (inspect) or already past it. The caller
            # only reaches here when startup is still pending, so a thread not
            # yet binding will enter the window shortly; wait for it.
            time.sleep(0.02)


@dataclass(frozen=True)
class SyncJob:
    tokens: tuple[int, ...]
    vision_spans: tuple[VisionSpan, ...] = ()


@dataclass(frozen=True)
class CheckpointJob:
    key: str
    drop: bool = False


@dataclass(frozen=True)
class ResetJob:
    """Return the native session to an empty, unsynchronized transcript."""


@dataclass(frozen=True)
class SavePayloadJob:
    """Sync unless already current, then write the caller header and native payload.

    ``already_synced=True`` requires an exact sync of ``tokens`` under the
    caller's still-held admission claim.
    """

    tokens: tuple[int, ...]
    header: bytes
    file: BinaryIO
    already_synced: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.header, bytes):
            raise ValueError("payload header must be bytes")  # noqa: TRY004 - Preserve the job validation contract.


@dataclass(frozen=True)
class LoadPayloadJob:
    """Read one payload after the caller's header, optionally checking its tokens."""

    file: BinaryIO
    payload_bytes: int
    transcript: Transcript | None
    expected_tokens: tuple[int, ...] | None = None


Job = SyncJob | CheckpointJob | ResetJob | GenerateJob | SummaryJob | SavePayloadJob | LoadPayloadJob


@dataclass(frozen=True)
class Handles:
    engine: int
    session: int


class _JobEvents(Iterator[Event]):
    """A resumable event channel with an independent native-completion barrier."""

    def __init__(self) -> None:
        self.queue: SimpleQueue[Event | BaseException | _END] = SimpleQueue()
        self.finished = threading.Event()
        self._exhausted = False

    @override
    def __next__(self) -> Event:
        if self._exhausted:
            raise StopIteration
        while True:
            try:
                event = self.queue.get(timeout=0.1)
                break
            except Empty:
                # A caller interrupt can consume _END before recording EOF.
                # Recheck durable completion after every bounded receive, not
                # just once before a wait that could outlive the lost marker.
                if self.finished.is_set():
                    # Completion may have raced the timeout. All publications
                    # now precede finished, so drain any newly queued events.
                    try:
                        event = self.queue.get_nowait()
                    except Empty:
                        self._exhausted = True
                        raise StopIteration
                    break
        if event is _END:
            self._exhausted = True
            raise StopIteration
        if isinstance(event, BaseException):
            raise event
        return event

    def wait(self) -> None:
        # Repeated Ctrl+C must not detach a round from still-running native work.
        interrupted: KeyboardInterrupt | None = None
        while not self.finished.is_set():
            try:
                self.finished.wait()
            except KeyboardInterrupt as error:
                interrupted = error
        if interrupted is not None:
            raise interrupted


@dataclass(frozen=True)
class _Submission:
    job: Job
    events: _JobEvents


@dataclass(frozen=True)
class _Call:
    fn: Callable[[EngineHandle, SessionHandle], object]
    future: Future[object]


class EngineWorker:
    def __init__(  # noqa: PLR0913 - Worker configuration mirrors native execution needs.
        self,
        native: Native,
        config: EngineConfig,
        *,
        cancel: threading.Event | None = None,
        clock: Callable[[], float] = time.monotonic,
        checkpoint_budget_bytes: int = 1 << 30,
        throttle: float = 0.1,
    ) -> None:
        message = "checkpoint_budget_bytes must be a non-negative integer"
        if isinstance(checkpoint_budget_bytes, bool) or not isinstance(checkpoint_budget_bytes, int):
            raise TypeError(message)
        if checkpoint_budget_bytes < 0:
            raise ValueError(message)
        self._native = native
        self._config = config
        self.cancel_event = cancel if cancel is not None else threading.Event()
        self._clock, self._throttle = clock, throttle
        self._checkpoint_budget_bytes = checkpoint_budget_bytes
        self._checkpoints: dict[str, tuple[tuple[int, ...], Snapshot]] = {}
        self._queue: SimpleQueue[_Submission | _Call | _STOP] = SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._poisoned_by: BaseException | None = None
        self._binding_tp = threading.Event()
        ready: Future[EngineInfo] = Future()
        self._thread = threading.Thread(target=self._run, args=(config, ready), daemon=True)
        tp_leader = config.tp is not None and config.tp.role == "leader"
        interrupt_installed = _install_interrupt_handler() if tp_leader else False
        started = False
        try:
            self._thread.start()
            started = True
            self.info: EngineInfo = ready.result()
        except BaseException:
            # A leader blocked in the native accept() must be interruptible so
            # its engine/transport/lock cleanup runs instead of leaking. Skip
            # the interrupt once startup already finished or errored (ready
            # done), and for a non-leader keep the original unbounded close.
            if started and tp_leader and interrupt_installed and not ready.done() and self._thread.is_alive():
                _interrupt_native_call(self._thread, self._binding_tp, ready)
            if started:
                self.close()
            raise
        finally:
            if interrupt_installed:
                _restore_interrupt_handler()

    def _enqueue(self, item: _Submission | _Call | _STOP) -> None:
        # Serialize admission with the stop marker, including concurrent close().
        with self._lock:
            if self._closed:
                raise EngineError("engine worker is closed")
            self._queue.put(item)

    def submit(self, job: Job) -> _JobEvents:
        events = _JobEvents()
        self._enqueue(_Submission(job, events))
        return events

    def call[T](self, fn: Callable[[EngineHandle, SessionHandle], T]) -> Future[T]:
        future: Future[T] = Future()
        self._enqueue(_Call(fn, cast("Future[object]", future)))
        return future

    def plan(self, tokens: Sequence[int], *, has_vision: bool = False) -> Plan:
        target = tuple(tokens)
        return self.call(lambda e, s: self._plan(s, target, has_vision=has_vision or s.has_vision_state())).result()

    def native_snapshot_supported(self) -> bool:
        """True when the worker can create an in-memory session snapshot."""
        return not self.info.is_mistral5

    def _poison(self, error: BaseException) -> None:
        self._poisoned_by = error

    def _reject_if_poisoned(self) -> None:
        if self._poisoned_by is not None:
            raise WorkerPoisonedError("engine worker is poisoned") from self._poisoned_by

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put(_STOP)
        self._thread.join()

    def _close_checkpoints(self) -> None:
        with ExitStack() as cleanup:
            for _, snapshot in self._checkpoints.values():
                cleanup.callback(snapshot.close)
            self._checkpoints.clear()

    def _run(self, config: EngineConfig, ready: Future[EngineInfo]) -> None:
        from ds4py._native.tp import reject_worker_role  # noqa: PLC0415 - TP rejection is startup-only.

        with ExitStack() as cleanup:
            try:
                reject_worker_role(config.tp)
                engine = self._native.open_engine(config)
                cleanup.callback(engine.close)
                if config.tp is not None and config.tp.role == "leader":
                    self._binding_tp.set()
                    try:
                        engine.bind_tp_transport()
                    finally:
                        self._binding_tp.clear()
                session = engine.create_session(config.ctx)
                cleanup.callback(session.close)
                cleanup.callback(self._close_checkpoints)
                ready.set_result(engine.info())
            except BaseException as error:  # noqa: BLE001 - Report every startup failure to the caller.
                ready.set_exception(error)
                return
            while True:
                item = self._queue.get()
                if item is _STOP:
                    return
                if isinstance(item, _Call):
                    if not item.future.set_running_or_notify_cancel():
                        continue
                    try:
                        self._reject_if_poisoned()
                        result = item.fn(engine, session)
                    except BaseException as error:  # noqa: BLE001 - Transfer every call failure to its Future.
                        item.future.set_exception(error)
                    else:
                        item.future.set_result(result)
                else:
                    try:
                        self._reject_if_poisoned()
                        self._execute(engine, session, item.job, item.events.queue.put)
                    except BaseException as error:  # noqa: BLE001 - Publish every job failure on its event channel.
                        item.events.queue.put(error)
                    finally:
                        item.events.queue.put(_END)
                        item.events.finished.set()
                del item

    def _plan(self, session: SessionHandle, tokens: Sequence[int], *, has_vision: bool = False) -> Plan:
        return plan_sync(
            tokens,
            live=session.tokens(),
            live_valid=session.checkpoint_valid(),
            checkpoints={key: tokens for key, (tokens, _) in self._checkpoints.items()},
            ctx=session.ctx(),
            restore_enabled=self._native.restore_enabled and not has_vision,
        )

    def _execute(
        self,
        engine: EngineHandle,
        session: SessionHandle,
        job: Job,
        emit: Callable[[Event], None],
    ) -> None:
        if isinstance(job, SyncJob):
            self._sync(session, job.tokens, emit, vision_spans=job.vision_spans)
        elif isinstance(job, CheckpointJob):
            self._checkpoint(session, job, emit)
        elif isinstance(job, ResetJob):
            self._reset(session)
        elif isinstance(job, GenerateJob):
            reason = generate(
                engine,
                session,
                job,
                cancelled=self.cancel_event.is_set,
                emit=emit,
                step=job.decode_step,
                embedded_mtp=self._config.mtp,
                poison=self._poison,
            )
            if reason == "interrupted":
                self.cancel_event.clear()
            emit(Stopped(reason))
        elif isinstance(job, SummaryJob):
            try:
                result = summarize(
                    engine,
                    session,
                    job,
                    cancelled=self.cancel_event.is_set,
                    emit=emit,
                    poison=self._poison,
                )
                job.result.set_result(result)
            finally:
                self.cancel_event.clear()
        elif isinstance(job, SavePayloadJob):
            self._save_payload(session, job, emit)
        elif isinstance(job, LoadPayloadJob):
            self._load_payload(session, job, emit)
        else:
            raise EngineError(f"unsupported engine job: {type(job).__name__}")

    def _sync(
        self,
        session: SessionHandle,
        tokens: Sequence[int],
        emit: Callable[[Event], None],
        *,
        vision_spans: Sequence[VisionSpan] = (),
    ) -> SyncStatus:
        has_vision = bool(vision_spans) or session.has_vision_state()
        plan = self._plan(session, tokens, has_vision=has_vision)
        if not plan.fits:
            raise EngineError(f"prompt of {len(tokens)} tokens does not fit a context of {session.ctx()}")
        if plan.kind == "restore":
            if plan.checkpoint is None:
                raise AssertionError("restore plan requires a checkpoint")
            session.load_snapshot(self._checkpoints[plan.checkpoint][1])
        common = session.common_prefix(tokens)
        cached = common if common == session.pos() else 0
        prefilled = len(tokens) - cached
        start = self._clock()
        last_emit: float | None = None

        def progress(event: str, current: int, total: int) -> None:
            nonlocal last_emit
            if event == "prefill_work":
                done = current
            elif event in ("prefill_chunk", "prefill_display"):
                done = current - cached
            else:
                return
            now = self._clock()
            if last_emit is not None and now - last_emit < self._throttle:
                return
            done = max(0, min(done, prefilled))
            elapsed = now - start
            emit(Prefill(done, prefilled, cached, done / elapsed if elapsed > 0 else 0.0))
            last_emit = now

        if has_vision:
            session.set_vision_spans(vision_spans)
            status = session.sync_multimodal(tokens, cancel=self.cancel_event.is_set, progress=progress)
            if status == SyncStatus.DONE:
                # Commit succeeded; dropped pool entries are no longer rollbackable.
                session.prune_vision_pool()
        else:
            status = session.sync(tokens, cancel=self.cancel_event.is_set, progress=progress)
        if status == SyncStatus.INTERRUPTED:
            self.cancel_event.clear()
            emit(Interrupted(session.pos()))
        else:
            emit(Synced(session.pos(), plan, prefilled))
        return status

    def _save_payload(
        self,
        session: SessionHandle,
        job: SavePayloadJob,
        emit: Callable[[Event], None],
    ) -> None:
        if session.has_vision_state():
            raise VisionUnsupported("image-conditioned transcripts cannot save payloads")
        if not job.already_synced:
            status = self._sync(session, job.tokens, emit)
            if status is not SyncStatus.DONE:
                raise EngineError("save was interrupted before staging the payload")
        staged = session.stage_payload()
        try:
            payload_bytes = staged.bytes
            start = job.file.tell()
            job.file.write(job.header)
            staged.write(job.file)
            written = job.file.tell() - start - len(job.header)
            if written != payload_bytes:
                raise EngineError(f"staged payload wrote {written} bytes, declared {payload_bytes}")
        finally:
            staged.close()
        emit(Saved(len(job.tokens), payload_bytes))

    def _load_payload(
        self,
        session: SessionHandle,
        job: LoadPayloadJob,
        emit: Callable[[Event], None],
    ) -> None:
        if session.has_vision_state():
            raise VisionUnsupported("image-conditioned transcripts cannot load payloads")
        try:
            session.load_payload(job.file, job.payload_bytes)
        except EngineError as error:
            if job.expected_tokens is None or isinstance(error, WorkerPoisonedError):
                raise
            self._reset(session)
            raise PayloadLoadError("native payload load failed for the expected prefix") from error
        tokens = session.tokens()
        if job.expected_tokens is not None and tuple(tokens) != job.expected_tokens:
            self._reset(session)
            raise PayloadMismatch("loaded payload tokens do not match the expected tokens")
        if job.transcript is not None:
            job.transcript.reset()
            if tokens:
                job.transcript.append(tokens, "system")
            job.transcript.set_chat()
        self._close_checkpoints()
        emit(Loaded(len(tokens), job.payload_bytes))

    def _reset(self, session: SessionHandle) -> None:
        try:
            status = session.sync(())
        except EmptyPromptError:
            # The native contract rejects an empty prompt. Rewind to the same
            # empty prefix; the next sync then rebuilds from position zero.
            session.invalidate()
            session.rewind(0)
        else:
            if status == SyncStatus.INTERRUPTED:
                self.cancel_event.clear()
                raise EngineError("session reset was interrupted")
        session.clear_vision_spans()
        self._close_checkpoints()

    def _checkpoint(
        self,
        session: SessionHandle,
        job: CheckpointJob,
        emit: Callable[[Event], None],
    ) -> None:
        if job.drop:
            if job.key not in self._checkpoints:
                raise CheckpointError(f"unknown checkpoint {job.key!r}")
            _, snapshot = self._checkpoints.pop(job.key)
            snapshot.close()
            emit(Dropped(job.key))
            return
        budget = self._checkpoint_budget_bytes
        if budget == 0:
            raise CheckpointError("checkpoint creation is disabled (checkpoint_budget_bytes=0)")
        if session.has_vision_state():
            raise CheckpointError("image-conditioned transcripts cannot be checkpointed")
        if self.info.is_mistral5:
            # Upstream ds4_session_payload_bytes has no Mistral branch, so
            # ds4_session_save_snapshot fails; the disk staged payload still works.
            raise CheckpointError("native snapshots are unsupported for Mistral 5")
        if not session.checkpoint_valid() or session.pos() <= 0:
            raise CheckpointError("no valid state to checkpoint")
        retained = sum(snapshot.nbytes for key, (_, snapshot) in self._checkpoints.items() if key != job.key)
        error = f"checkpoint_budget_bytes ({budget}) exceeded; drop a checkpoint first"
        if retained + session.payload_bytes() > budget:
            raise CheckpointError(error)
        tokens = tuple(session.tokens())
        snapshot = session.save_snapshot()
        if retained + snapshot.nbytes > budget:
            snapshot.close()
            raise CheckpointError(error)
        old = self._checkpoints.get(job.key)
        self._checkpoints[job.key] = (tokens, snapshot)
        if old is not None:
            old[1].close()
        emit(Checkpointed(job.key, len(tokens), snapshot.nbytes))
