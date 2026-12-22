"""Own one agent, its session lifecycle, saves, and telemetry.

The TUI talks to ``AgentRuntime`` and to session events, never to native
handles: one prompt is one harness run, saves and restores go through
``SessionStore`` and the harness step store, and every run leaves a record.
"""

from __future__ import annotations

import asyncio
import re
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, TypedDict, cast, override
from uuid import uuid4

import anyio
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    FileStepStore,
    StepEvent,
    StepPersistence,
    StepStore,
)
from pydantic_ai_harness.step_persistence import (
    RunRecord as StepRunRecord,
)

from ds4py.agent import QuestionAnswerer, build_agent_components
from ds4py.async_session import await_retained, drain_operation
from ds4py.binding_provenance import message_content_hash
from ds4py.capabilities.context import ContextComposition, ContextStrategy
from ds4py.capabilities.run_record import DS4RunRecord
from ds4py.capabilities.system_notes import DS4SystemNotes
from ds4py.errors import EngineError, StoreError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Sequence

    from pydantic_ai import AgentRunResult
    from pydantic_ai.capabilities.abstract import WrapRunHandler
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.tools import RunContext
    from pydantic_ai_harness.step_persistence import ToolEffectRecord

    from ds4py.agent_composition import ToolProfile
    from ds4py.capabilities.compaction import CompactionResult
    from ds4py.engine.lifecycle import Listener, SessionEvent
    from ds4py.engine.prefix import PrefixTurn
    from ds4py.engine.session import Session
    from ds4py.model import DS4Model
from ds4py._native.protocol import RENUMBERED_DOWNSTREAM_MODEL_IDS
from ds4py.runtime_persistence import DS4FileStepStore, build_save_record, build_save_snapshot, validate_save_messages
from ds4py.runtime_restore import RestoreResult, plan_restore, prepare_restore_case, restore_snapshot
from ds4py.store import (
    KV_HEADER,
    KV_MAGIC,
    KV_VERSION,
    SaveRecord,
    SessionStore,
)

_PLACEHOLDER_HEADER = KV_HEADER.pack(KV_MAGIC, KV_VERSION, 0)
_SAVE_PREFIX = ".save-"
_MAX_HOST_CONVERSATION_ID_LENGTH = 200 - len(_SAVE_PREFIX) - 20
_HOST_CONVERSATION_ID = re.compile(rf"^[A-Za-z0-9_.-]{{1,{_MAX_HOST_CONVERSATION_ID_LENGTH}}}$")


def _no_identity_hook() -> None:
    pass


class _PayloadWrite(TypedDict, total=False):
    tokens: int
    payload_bytes: int


type _ActivityKind = Literal["run", "compact", "adopt", "close"]
type HostConversationReason = Literal["title", "new", "resume", "fork"]
type HostForkKind = Literal["full", "truncated"]

_CLOSED_MESSAGE = "the runtime is closed"


class _ActivityRejection(TypedDict):
    run: str
    compact: str
    adopt: str
    close: str


_REJECTIONS: _ActivityRejection = {
    "run": "a run is already active",
    "compact": "a compaction is already active",
    "adopt": "a conversation adoption is already active",
    "close": "the runtime is closing",
}


@dataclass
class _Activity:
    task: asyncio.Task[object] | None
    done: asyncio.Future[None]
    kind: _ActivityKind
    cancel_requested: bool = False


@dataclass(frozen=True)
class _HostedTurn:
    caller: asyncio.Task[object] | None


@dataclass
class _HostedInvocation:
    run_id: str
    store: _HostedStepStore
    turn: _HostedTurn | None
    caller: asyncio.Task[object] | None = None
    activity: _Activity | None = None
    registered: bool = False
    finalization: asyncio.Task[None] | None = None


def _bindable(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Drop a trailing empty response an interrupted stream left behind."""
    while messages and not messages[-1].parts:
        messages.pop()
    return messages


class SessionStepStore:
    """Session-scoped locator for the step store of the live session.

    The harness sees one state object for the whole session, so a fork keeps
    this object (and its identity) while only the delegate moves to the new
    session directory.
    """

    def __init__(self, store: FileStepStore) -> None:
        self._store = store
        self._closed = False

    @property
    def current(self) -> FileStepStore:
        return self._store

    @property
    def closed(self) -> bool:
        return self._closed

    def relocate(self, store: FileStepStore) -> None:
        self._store = store

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._store, "close", None)
        if callable(close):
            close()


class _ModelStepTrace(AbstractCapability):
    """Expose the harness's actual model-step identity on the session bus."""

    def __init__(self, session: Session) -> None:
        self._session = session

    @override
    async def before_model_request(
        self,
        ctx: RunContext[object],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        self._session.emit(
            "model_step",
            run_id=ctx.run_id,
            step_index=ctx.run_step,
        )
        return request_context


class _HostedRun(AbstractCapability):
    """Run AgentRuntime bookkeeping around a host-owned agent invocation."""

    def __init__(self, runtime: AgentRuntime, store: _HostedStepStore) -> None:
        self._runtime = runtime
        self._store = store
        self._invocation: _HostedInvocation | None = None

    @override
    async def for_run(self, ctx: RunContext[object]) -> AbstractCapability[object]:
        """Create one host-finalized invocation on the agent's invoking task."""
        if isinstance(ctx.agent, _RuntimeAgent) and not self._runtime._agent_run.get():
            raise EngineError("hosted runs require Agent.run on the invoking task")
        agent_turn = self._runtime._agent_run.get()
        registered = self._runtime._host_caller.get()
        caller = registered if agent_turn is None else agent_turn.caller
        invocation = _HostedInvocation(
            ctx.run_id or uuid4().hex,
            self._store,
            agent_turn,
            registered if registered is caller else None,
        )
        prepared = _HostedRun(self._runtime, self._store)
        prepared._invocation = invocation
        return prepared

    @override
    async def wrap_run(
        self,
        ctx: RunContext[object],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[object]:
        if self._invocation is None:
            raise AssertionError("hosted capability was not prepared for its run")
        return await self._runtime._run_hosted(ctx, handler, self._invocation)


class _HostedStepStore:
    """Delegate one recorder's store while holding its terminal event for the host boundary."""

    def __init__(self, delegate: StepStore, runtime: AgentRuntime) -> None:
        self._delegate = delegate
        self._runtime = runtime
        self._invocations: dict[str, _HostedInvocation] = {}
        self._terminal: dict[str, StepEvent] = {}

    def bind(self, invocation: _HostedInvocation) -> None:
        self._invocations[invocation.run_id] = invocation

    async def register_run(self, record: StepRunRecord) -> None:
        await self._delegate.register_run(record)
        invocation = self._invocations.get(record.run_id)
        if invocation is not None and not invocation.registered:
            invocation.registered = True
            self._runtime._activate_hosted(invocation)

    async def get_run(self, *, run_id: str) -> StepRunRecord | None:
        return await self._delegate.get_run(run_id=run_id)

    async def list_runs(
        self,
        *,
        parent_run_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[StepRunRecord]:
        return await self._delegate.list_runs(parent_run_id=parent_run_id, conversation_id=conversation_id)

    async def append_event(self, event: StepEvent) -> None:
        if event.kind in ("run_completed", "run_failed") and event.run_id in self._invocations:
            self._terminal[event.run_id] = event
            return
        await self._delegate.append_event(event)

    async def list_events(self, *, run_id: str) -> list[StepEvent]:
        return await self._delegate.list_events(run_id=run_id)

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        await self._delegate.save_snapshot(snapshot)

    async def latest_snapshot(
        self,
        *,
        run_id: str,
        include_interrupted: bool = False,
    ) -> ContinuableSnapshot | None:
        return await self._delegate.latest_snapshot(run_id=run_id, include_interrupted=include_interrupted)

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        await self._delegate.record_tool_effect(record)

    async def get_tool_effect(self, *, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        return await self._delegate.get_tool_effect(run_id=run_id, tool_call_id=tool_call_id)

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]:
        return await self._delegate.list_unresolved_tool_effects(run_id=run_id)

    async def publish_terminal(self, run_id: str, error: BaseException | None) -> None:
        """Publish exactly one terminal event with the outer host turn's outcome."""
        pending = self._terminal.get(run_id)
        if pending is None:
            if error is None:  # pragma: no cover - a successful recorder always reaches its terminal hook
                raise AssertionError("hosted invocation has no deferred terminal event")
            registration = await self._delegate.get_run(run_id=run_id)
            if registration is None:  # pragma: no cover - admission activates only after host registration
                raise AssertionError("hosted invocation has no run registration")
            pending = StepEvent(
                run_id=run_id,
                kind="run_failed",
                step_index=0,
                conversation_id=registration.conversation_id,
                parent_run_id=registration.parent_run_id,
                agent_name=registration.agent_name,
                metadata=dict(registration.metadata),
            )
        kind = "run_failed" if error is not None else "run_completed"
        key = pending.idempotency_key
        if key is not None and pending.kind != kind:
            key = key.replace(pending.kind, kind)
        await self._delegate.append_event(
            replace(
                pending,
                kind=kind,
                error=None if error is None else repr(error),
                idempotency_key=key,
            )
        )
        self._terminal.pop(run_id, None)

    def discard_terminal(self, invocation: _HostedInvocation) -> None:
        if self._invocations.get(invocation.run_id) is not invocation:
            return
        self._terminal.pop(invocation.run_id, None)
        self._invocations.pop(invocation.run_id, None)


class _RuntimeAgent(Agent[object, str]):
    """Mark ds4's request-response entrypoint and finalize after its resources exit."""

    def __init__(self, agent: Agent[object, str], runtime: AgentRuntime) -> None:
        self.__dict__.update(agent.__dict__)
        self._runtime = runtime

    @override
    async def run(self, user_prompt: object = None, **kwargs: object) -> AgentRunResult[str]:
        caller = asyncio.current_task()
        if caller is None:  # pragma: no cover - Agent.run always executes in a task
            raise AssertionError("hosted runs require an asyncio task")
        turn = _HostedTurn(caller)
        token = self._runtime._agent_run.set(turn)
        runner = cast("Callable[..., Awaitable[AgentRunResult[str]]]", super().run)
        try:
            result = await runner(user_prompt, **kwargs)
            await self._runtime._finish_hosted(None, expected_turn=turn)
        except BaseException as error:
            await self._runtime._finish_hosted(error, expected_turn=turn)
            raise
        else:
            return result
        finally:
            self._runtime._agent_run.reset(token)


class AgentRuntime:
    """One project session driven by one installed engine.

    ``messages``, ``session_id``, ``title``, and ``status`` are read-only
    views. ``run`` executes one prompt, ``save`` / ``switch`` publish and adopt
    session directories, ``new`` / ``fork`` change identity, and ``close``
    stops the session and everything scoped to it.

    An instance is confined to the event-loop thread that creates it. ``run``
    rejects an overlapping prompt. ``save``, ``switch``, ``new``, ``fork``, and
    ``close`` cancel and await an active run before changing state. ``cancel``
    requests agent and native cancellation without waiting for the run to finish.
    Manual compaction is a separate operation: competing calls reject
    immediately, ``cancel`` signals it, and ``close`` awaits its drain before
    teardown.
    """

    def __init__(  # noqa: PLR0913 - Runtime composition mirrors the agent feature set.
        self,
        model: DS4Model,
        project_dir: str | Path,
        *,
        store: SessionStore | None = None,
        clock: Callable[[], datetime | str] | None = None,
        read_only: bool = False,
        system: str | None = None,
        interactive: bool = False,
        question_answerer: QuestionAnswerer | None = None,
        request_limit: int = 50,
        context: ContextComposition | None = None,
        tool_profile: ToolProfile = "auto",
        project_trusted: bool = False,
        before_identity_change: Callable[[], None] | None = None,
        after_identity_change: Callable[[], None] | None = None,
    ) -> None:
        self.model = model
        self.project_dir = Path(project_dir)
        self.store = store if store is not None else SessionStore()
        self._clock = clock if clock is not None else (lambda: datetime.now().astimezone())
        self._session = model.session
        self._session._set_system_prefix_store(self.store)
        from pydantic_ai_harness.media import FileMediaStore  # noqa: PLC0415 - Lazy harness import.

        # One shared, content-addressed media store backs both snapshot media
        # (FileStepStore) and media-backed ImageUrl resolution at the model
        # boundary, so a restored media URI resolves against the same blobs.
        self._media_store = FileMediaStore(self.store.root / "media")
        self._session._set_media_store(self._media_store)
        self._messages: list[ModelMessage] = []
        self._title = ""
        self._status = "idle"
        self._closed = False
        self._active: _Activity | None = None
        self._host_caller: ContextVar[asyncio.Task[object] | None] = ContextVar("ds4_host_caller", default=None)
        self._hosted_invocation: _HostedInvocation | None = None
        self._agent_run: ContextVar[_HostedTurn | None] = ContextVar("ds4_agent_run", default=None)
        self._interrupted = False
        self._trace_failure: OSError | None = None
        self._request_limit = request_limit
        self._identity_hooks_configured = before_identity_change is not None or after_identity_change is not None
        self._before_identity = before_identity_change if before_identity_change is not None else _no_identity_hook
        self._after_identity = after_identity_change if after_identity_change is not None else _no_identity_hook
        self._created_at = self._timestamp()
        self._session_dir = self.store.session_dir(self._session.id)
        self.components = build_agent_components(
            model,
            self.project_dir,
            read_only=read_only,
            system=system,
            interactive=interactive,
            question_answerer=question_answerer,
            session_dir=self._session_dir,
            context=context if context is not None else ContextComposition(),
            tool_profile=tool_profile,
        )
        self.components.agent = _RuntimeAgent(self.components.agent, self)
        self._agent = self.components.agent
        self._notes = next(
            (item for item in self.components.components if isinstance(item, DS4SystemNotes)),
            None,
        )
        self._record = next(
            (item for item in self.components.components if isinstance(item, DS4RunRecord)),
            None,
        )
        if self._record is not None:
            self._record.defer_identity()
        if self._notes is not None:
            # build_agent_components owns the wall clock; a runtime clock keeps a
            # fresh render byte-identical to the transcript it was saved from.
            self._notes.clock = self._clock
        self._session.on_event(
            self._on_engine_event,
            kinds={"Interrupted", "Stopped", "trace_error"},
        )
        self._context_owner.initialize(
            project_dir=self.project_dir,
            store_root=self.store.root,
            project_trusted=project_trusted,
        )

    @property
    def messages(self) -> list[ModelMessage]:
        return list(self._messages)

    @property
    def session_id(self) -> str:
        return self._session.id

    @property
    def title(self) -> str:
        return self._title

    @property
    def status(self) -> str:
        return self._status

    @property
    def created_at(self) -> str:
        return self._created_at

    @property
    def context_size(self) -> int:
        return self._session.engine.config.ctx

    @property
    def _context_owner(self) -> ContextStrategy:
        owner = self.model.context_owner
        if owner is None:
            raise AssertionError("agent composition did not install a context owner")
        return owner

    def on_event(
        self,
        listener: Listener,
        *,
        kinds: Iterable[str] | None = None,
    ) -> Callable[[], None]:
        """Subscribe to session events; returns the unsubscribe call."""
        return self._session.on_event(listener, kinds=kinds)

    def _timestamp(self) -> str:
        now = self._clock()
        return now.isoformat() if isinstance(now, datetime) else str(now)

    def _rejection(self, *, allow_run: bool = False) -> str | None:
        """Return the admission rejection for the current activity, or None.

        An idle opener may stop a run, so it rejects only a closing or
        compaction activity; claiming a new activity rejects any active one.
        """
        if self._closed:
            return _CLOSED_MESSAGE
        active = self._active
        if active is None or (allow_run and active.kind == "run"):
            return None
        return _REJECTIONS[active.kind]

    def _require_open(self) -> None:
        """Reject idle operations while closing or a compaction is active."""
        if (reason := self._rejection(allow_run=True)) is not None:
            raise EngineError(reason)

    def _claim_activity(
        self,
        kind: Literal["run", "compact", "adopt"],
        task: asyncio.Task[object] | None = None,
    ) -> _Activity:
        """Claim the one activity slot; any active activity rejects."""
        if (reason := self._rejection()) is not None:
            raise EngineError(reason)
        activity = _Activity(task, asyncio.get_running_loop().create_future(), kind)
        self._active = activity
        return activity

    def _release_activity(self, activity: _Activity) -> None:
        if self._active is activity:
            self._active = None
        self._session.clear_cancellation()
        activity.done.set_result(None)

    def _cancel_activity(self, activity: _Activity) -> None:
        activity.cancel_requested = True
        self._session.cancel()
        if activity.task is not None:
            activity.task.cancel()

    def _step_store(self, session_id: str) -> FileStepStore:
        return DS4FileStepStore(self.store.session_dir(session_id) / "steps", media_store=self._media_store)

    def _holder(self) -> SessionStepStore:
        session_id = self._session.id
        return self._session.state(
            "step_store",
            lambda: SessionStepStore(self._step_store(session_id)),
        )

    def _on_engine_event(self, event: SessionEvent) -> None:
        if event.kind == "trace_error":
            error = event.payload["error"]
            if isinstance(error, OSError) and self._trace_failure is None:
                self._trace_failure = error
            return
        if event.kind == "Interrupted":
            self._interrupted = True
            return
        inner = (event.payload or {}).get("event")
        if getattr(inner, "reason", None) == "interrupted":
            self._interrupted = True

    def _note_title(self) -> None:
        if self._title:
            return
        for message in self._messages:
            for part in message.parts:
                if not isinstance(part, UserPromptPart) or not isinstance(part.content, str):
                    continue
                text = " ".join(part.content.split())
                if text:
                    self._title = text[:80]
                    return

    async def _stop_active(self) -> None:
        activity = self._active
        if activity is None:
            return
        self.cancel()
        if activity.task is not asyncio.current_task():
            # Do not re-signal from a caller cancellation: that could re-arm the
            # worker event after reconcile_round() cleared it.
            await await_retained(activity.done)

    async def _latest(self, run_id: str, store: StepStore | None = None) -> ContinuableSnapshot | None:
        """Return the newest snapshot; propagate storage failures to the run."""
        selected = self._holder().current if store is None else store
        return await selected.latest_snapshot(
            run_id=run_id,
            include_interrupted=True,
        )

    async def _adopt_history(
        self,
        run_id: str,
        messages: Sequence[ModelMessage],
        snapshot: ContinuableSnapshot | None = None,
        *,
        failed: bool = False,
        store: StepStore | None = None,
    ) -> None:
        """Adopt canonical keys and keep the terminal harness snapshot exact."""
        if failed:
            self._messages = self.model.binder.adopt_failed(messages)
        else:
            self._messages = self.model.binder.adopt(messages)
        self._context_owner.adopt_history(self._messages)
        if snapshot is None:
            snapshot = await self._latest(run_id, store)
        if snapshot is not None:
            snapshot.messages = deepcopy(self._messages)
            snapshot.idempotency_key = None
            selected = self._holder().current if store is None else store
            await selected.save_snapshot(snapshot)

    async def _fail(
        self,
        run_id: str,
        status: str,
        error: BaseException | None,
        *,
        persist: bool = True,
        store: StepStore | None = None,
    ) -> None:
        self._status = status
        persistence_error = None
        if persist:
            try:
                snapshot = await self._latest(run_id, store)
                if snapshot is not None:
                    if status == "interrupted":
                        snapshot.state = "interrupted"
                    await self._adopt_history(
                        run_id,
                        _bindable(list(snapshot.messages)),
                        snapshot=snapshot,
                        failed=True,
                        store=store,
                    )
                    self._note_title()
            except Exception as caught:  # noqa: BLE001 - preserve and report both failures
                persistence_error = caught
                if error is None:
                    error = caught
        self._session.emit(
            "run_end",
            run_id=run_id,
            status=status,
            error=None if error is None else str(error),
            persistence_error=(None if persistence_error is None else str(persistence_error)),
        )

    def _history_for_harness(self) -> list[ModelMessage]:
        return self._context_owner.history_for_harness(self._messages)

    def begin_hosted_turn(self) -> None:
        """Register the outer host task that a plugin turn must cancel.

        Host adapters bracket every prompt with this method and ``end_hosted_turn``.
        Without registration, cancellation signals native work but cannot interrupt
        the outer ``Agent.run`` await.
        """
        caller = asyncio.current_task()
        if caller is None:
            raise AssertionError("hosted turns require an asyncio task")
        self._host_caller.set(caller)

    async def end_hosted_turn(
        self,
        *,
        outcome: Literal["completed", "failed", "cancelled"],
        error: BaseException | None = None,
    ) -> None:
        """Finalize an admitted run after the host's agent and toolsets have exited."""
        if outcome != "completed" and error is None:
            error = asyncio.CancelledError() if outcome == "cancelled" else EngineError("hosted turn failed")
        try:
            await self._finish_hosted(
                None if outcome == "completed" else error,
                expected_caller=self._host_caller.get(),
            )
        finally:
            self._host_caller.set(None)

    @staticmethod
    def _validate_host_conversation_id(conversation_id: str) -> None:
        if (
            _HOST_CONVERSATION_ID.fullmatch(conversation_id) is None
            or ".." in conversation_id
            or conversation_id.endswith(".")
        ):
            raise EngineError(
                "invalid hosted conversation ID: use 1-174 letters, digits, dots, underscores, or hyphens; "
                "dots cannot be consecutive or trailing"
            )

    def _require_host_conversation(self, conversation_id: str | None) -> None:
        if conversation_id is not None:
            self._validate_host_conversation_id(conversation_id)
        if conversation_id != self._session.id:
            raise EngineError(
                f"hosted conversation {conversation_id!r} does not match adopted session {self._session.id!r}"
            )

    def hosted_capabilities(self, store: StepStore) -> list[AbstractCapability]:
        """Wrap a host-driven agent run with the normal runtime lifecycle and one plain recorder."""
        deferred = _HostedStepStore(store, self)
        return [
            _HostedRun(self, deferred),
            # Stash the canonical list before the first request, including
            # reserve commits followed by errors. This plain capability merges
            # with Pax's recorder; the later deferred store wins their shared field.
            StepPersistence(store=deferred, capture_frontier=True),
            _ModelStepTrace(self._session),
        ]

    async def run(self, prompt: str) -> AgentRunResult[object]:
        """Run one prompt as one harness run and record its terminal status."""
        self.begin_hosted_turn()
        try:
            result = await self._agent.run(
                prompt,
                message_history=self._history_for_harness(),
                conversation_id=self._session.id,
                run_id=uuid4().hex,
                usage_limits=UsageLimits(request_limit=self._request_limit),
                capabilities=self.hosted_capabilities(self._holder().current),
            )
        except BaseException as error:
            await self.end_hosted_turn(
                outcome="cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
                error=error,
            )
            raise
        else:
            await self.end_hosted_turn(outcome="completed")
            return result

    def _activate_hosted(self, invocation: _HostedInvocation) -> None:
        """Start ds4 recording only after the host accepts this run registration."""
        self._interrupted = False
        self._status = "running"
        if self._record is not None:
            self._record.failure = None
            self._record.begin_run(invocation.run_id)
        self._trace_failure = None
        self._session.emit("run_start", run_id=invocation.run_id)

    def _admit_hosted(self, ctx: RunContext[object], invocation: _HostedInvocation) -> None:
        """Install one invocation only after its conversation and activity are admitted."""
        self._require_host_conversation(ctx.conversation_id)
        if self._hosted_invocation is not None:
            raise EngineError(_REJECTIONS["run"])
        invocation.activity = self._claim_activity("run", invocation.caller)
        invocation.store.bind(invocation)
        self._hosted_invocation = invocation

    async def _run_hosted(
        self,
        ctx: RunContext[object],
        handler: WrapRunHandler,
        invocation: _HostedInvocation,
    ) -> AgentRunResult[object]:
        """Apply runtime bookkeeping without replacing a host's agent-loop arguments."""
        self._admit_hosted(ctx, invocation)
        activity = invocation.activity
        if activity is None:
            raise AssertionError("hosted invocation was not admitted")
        result = cast("AgentRunResult[object]", await handler())
        if activity.cancel_requested and self._interrupted:
            # Native-only cancellation can return a partial harness result. The
            # outer finalizer still owns its interrupted terminal publication.
            raise asyncio.CancelledError
        await self._adopt_history(invocation.run_id, list(result.all_messages()), store=invocation.store)
        # No public API replaces host history; keep Pax serialization on the canonical native-binding view.
        result._state.message_history = deepcopy(self._messages)
        return result

    async def _publish_hosted_success(self, invocation: _HostedInvocation) -> None:
        if self._trace_failure is not None:
            failure = self._trace_failure
            raise EngineError(f"prefill trace failed: {failure}") from failure
        if self._record is not None and self._record.failure is not None:
            failure = self._record.failure
            raise EngineError(f"run record failed: {failure}") from failure
        if self._record is not None:
            try:
                self._record.write_run_end(run_id=invocation.run_id, status="success")
            except OSError as failure:
                raise EngineError(f"run record failed: {failure}") from failure
        self._note_title()
        try:
            await invocation.store.publish_terminal(invocation.run_id, None)
        except BaseException:
            if self._record is not None:
                self._record.rollback_run_end()
            raise
        self._status = "success"
        self._session.emit("run_end", run_id=invocation.run_id, status="success")

    async def _publish_hosted_failure(self, invocation: _HostedInvocation, error: BaseException) -> None:
        interrupted = isinstance(error, asyncio.CancelledError) or self._interrupted
        await self._fail(
            invocation.run_id,
            "interrupted" if interrupted else "error",
            None if isinstance(error, asyncio.CancelledError) else error,
            store=invocation.store,
        )
        try:
            await invocation.store.publish_terminal(invocation.run_id, error)
        except BaseException as publication_error:
            raise error from publication_error

    async def _finish_hosted(
        self,
        error: BaseException | None,
        *,
        expected_turn: _HostedTurn | None = None,
        expected_caller: asyncio.Task[object] | None = None,
    ) -> None:
        """Finalize an admitted run once, after every Agent-owned resource exits."""
        invocation = self._hosted_invocation
        if expected_turn is not None and (invocation is None or invocation.turn is not expected_turn):
            return
        if expected_caller is not None and (invocation is None or invocation.caller is not expected_caller):
            return
        activity = invocation.activity if invocation is not None else None
        if invocation is None:
            return
        if activity is None:
            invocation.store.discard_terminal(invocation)
            if self._hosted_invocation is invocation:
                self._hosted_invocation = None
            return
        if invocation.finalization is None:
            invocation.finalization = asyncio.create_task(self._reconcile_hosted(invocation, error))
        await await_retained(invocation.finalization)

    async def _reconcile_hosted(self, invocation: _HostedInvocation, error: BaseException | None) -> None:
        """Retain terminal publication independently of repeated caller cancellation."""
        activity = invocation.activity
        if activity is None:
            return
        with anyio.CancelScope(shield=True):
            try:
                if not invocation.registered:
                    return
                if error is None:
                    try:
                        await self._publish_hosted_success(invocation)
                    except BaseException as failure:
                        recorded = (
                            failure.__cause__ if isinstance(failure, EngineError) and failure.__cause__ else failure
                        )
                        await self._publish_hosted_failure(invocation, recorded)
                        raise
                else:
                    await self._publish_hosted_failure(invocation, error)
            finally:
                invocation.store.discard_terminal(invocation)
                invocation.activity = None
                self._release_activity(activity)
                if self._hosted_invocation is invocation:
                    self._hosted_invocation = None

    def _normalize_fork_messages(
        self, messages: list[ModelMessage], fork_kind: HostForkKind | None
    ) -> tuple[list[ModelMessage], HostForkKind | None]:
        host_messages = _bindable(list(messages))
        if host_messages == self._messages:
            return host_messages, fork_kind

        # Pax keeps its own message copies after adoption, so reconcile every
        # fork instead of inferring canonical identity from runtime status.
        candidates = self.model.binder.adopt(host_messages, publish=False)
        current = self._messages[: len(candidates)]
        if len(candidates) <= len(self._messages) and all(
            message_content_hash(candidate) == message_content_hash(accepted)
            for candidate, accepted in zip(candidates, current, strict=True)
        ):
            # Pax can add instruction bookkeeping after the interrupted
            # snapshot. Adopt the canonical native messages for this prefix.
            host_messages = list(current)
            if fork_kind == "truncated" and len(candidates) == len(self._messages):
                # The interrupted tail was the only discarded message, so
                # this fork point needs no native reset.
                fork_kind = "full"
        else:
            host_messages = candidates
        return host_messages, fork_kind

    async def adopt_host_conversation(
        self,
        conversation_id: str,
        messages: Sequence[ModelMessage],
        *,
        reason: HostConversationReason = "resume",
        fork_kind: HostForkKind | None = None,
    ) -> None:
        """Align native identity with a host operation without inferring it from the history."""
        self._validate_host_conversation_id(conversation_id)
        self._require_open()
        host_messages = list(messages)
        if reason == "fork":
            host_messages, fork_kind = self._normalize_fork_messages(host_messages, fork_kind)
        self._validate_host_operation(conversation_id, host_messages, reason=reason, fork_kind=fork_kind)
        if reason == "title":
            return
        await self._stop_active()
        activity = self._claim_activity("adopt", asyncio.current_task())
        try:
            await self._adopt_host_conversation(conversation_id, host_messages, reason=reason, fork_kind=fork_kind)
        finally:
            self._release_activity(activity)

    def _validate_host_operation(
        self,
        conversation_id: str,
        messages: Sequence[ModelMessage],
        *,
        reason: HostConversationReason,
        fork_kind: HostForkKind | None,
    ) -> None:
        if reason == "title":
            if fork_kind is not None or conversation_id != self._session.id:
                raise EngineError("a hosted title change requires the current conversation and no fork kind")
            return
        if reason in ("new", "resume"):
            if fork_kind is not None:
                raise EngineError(f"a hosted {reason} does not accept a fork kind")
            return
        if reason != "fork":
            raise EngineError(f"unsupported hosted conversation reason {reason!r}")
        if fork_kind == "full":
            if list(messages) != self._messages:
                raise EngineError("a full hosted fork requires exactly the current messages")
            return
        if fork_kind == "truncated":
            prefix = list(messages)
            if len(prefix) >= len(self._messages) or self._messages[: len(prefix)] != prefix:
                raise EngineError("a truncated hosted fork requires a proper prefix of the current messages")
            return
        raise EngineError("a hosted fork requires fork_kind='full' or 'truncated'")

    def _relocate_session_stores(self, session_id: str) -> None:
        self._created_at = self._timestamp()
        self._holder().relocate(self._step_store(session_id))
        if self._record is not None:
            self._record.relocate(self.store.session_dir(session_id) / "events.jsonl")

    def _reset_native_history(self, messages: list[ModelMessage], *, clear_title: bool) -> None:
        self._session._reset()
        self.model.binder.forget()
        self._messages = messages
        if clear_title:
            self._title = ""
            self._created_at = self._timestamp()
        self._context_owner.restore_state(messages)
        if self._notes is not None:
            self._notes.sync_from_segments(())

    def _fork_host_conversation(
        self,
        conversation_id: str,
        host_messages: list[ModelMessage],
        *,
        fork_kind: HostForkKind,
    ) -> None:
        """Adopt the host's fork ID while retaining session-scoped state."""

        def reset() -> dict[str, str]:
            self._reset_native_history(host_messages, clear_title=False)
            return {"restore_path": "fresh"}

        try:
            self._session.fork(conversation_id, restore=reset if fork_kind == "truncated" else None)
        finally:
            if self._session.id == conversation_id:
                # A restore failure still adopts the host's committed identity.
                # Keep native records and later steps under that same identity.
                self._messages = host_messages
                self._relocate_session_stores(conversation_id)
        self._status = "idle"

    async def _adopt_host_conversation(
        self,
        conversation_id: str,
        messages: Sequence[ModelMessage],
        *,
        reason: HostConversationReason,
        fork_kind: HostForkKind | None,
    ) -> None:
        """Select and commit a host head while adoption owns the lifecycle slot."""
        host_messages = list(messages)
        if reason == "fork":
            if fork_kind is None:
                raise AssertionError("validated hosted fork requires a kind")
            self._fork_host_conversation(conversation_id, host_messages, fork_kind=fork_kind)
            return
        if conversation_id == self._session.id and self._messages == host_messages:
            return
        if conversation_id != self._session.id and host_messages:
            try:
                record_path = self.store.session_dir(conversation_id) / "save.json"
                record = self.store.read_record(record_path)
                if record.session_id == conversation_id and record.conversation_id == conversation_id:
                    snapshot = await self._save_snapshot(record)
                    if list(snapshot.messages) == host_messages:
                        await self._restore_record(record, snapshot)
                        return
            except StoreError:
                pass

        session_dir = self.store.session_dir(conversation_id)
        if self._identity_hooks_configured:
            self._before_identity()
        elif self._record is not None:
            self._record.relocate(session_dir / "events.jsonl")

        def reset() -> None:
            if self._identity_hooks_configured and self._record is not None:
                self._record.relocate(session_dir / "events.jsonl")
            self._reset_native_history(host_messages, clear_title=True)

        self._session.switch(conversation_id, restore=reset)
        if self._identity_hooks_configured:
            try:
                self._after_identity()
            except BaseException:
                self._status = "error"
                raise
        self._status = "idle"
        self._note_title()

    async def compact(self) -> CompactionResult:
        """Compact the owned history in place while idle, using the concrete owner."""
        activity = self._claim_activity("compact", asyncio.current_task())
        try:
            return await self.components.compactor.compact_messages(self._messages, reason="manual")
        finally:
            self._release_activity(activity)

    def cancel(self) -> None:
        """Signal an active run or manual compaction; a no-op while idle."""
        activity = self._active
        if activity is not None and activity.kind != "close":
            self._cancel_activity(activity)

    def refresh_context_paging(self) -> None:
        """Replay current status and any undelivered initial warning to a newly subscribed frontend."""
        self._context_owner.refresh()

    def context_paging(self, action: str | None = None) -> str:
        """Inspect or change context-paging policy while the runtime is idle."""
        if (reason := self._rejection()) is not None:
            raise EngineError(reason)
        return self._context_owner.command(action)

    async def context_paging_stats(self) -> object:
        """Collect read-only statistics through the current session's public store API."""
        if (reason := self._rejection()) is not None:
            raise EngineError(reason)
        return await self._context_owner.statistics(
            store=self._holder().current,
            session_dir=self.store.session_dir(self.session_id),
        )

    def set_hints(self, enabled: bool) -> None:
        """Change the system-note setting used by the next request."""
        self._require_open()
        if self._notes is not None:
            self._notes.hints_enabled = bool(enabled)

    def load_prefix(self, turns: Iterable[PrefixTurn]) -> list[ModelMessage]:
        """Seed the history from prefix-file turns so the next run renders them.

        Call this method while idle, before the first run. A stripped restore
        keeps messages but no tokens; prefix turns are the
        same situation before the first run. Nothing renders here: the next
        ``prepare`` renders these messages through the binder like any history.
        """
        self._require_open()
        messages: list[ModelMessage] = []
        for turn in turns:
            if turn.role == "assistant":
                messages.append(ModelResponse([TextPart(turn.content)]))
            elif turn.role == "user":
                messages.append(ModelRequest([UserPromptPart(turn.content)]))
            else:
                raise EngineError(f"unsupported prefix turn role: {turn.role!r}")
        self._messages = messages
        self.model.binder.forget()
        self._title = ""
        self._note_title()
        return list(messages)

    async def save(self) -> SaveRecord:
        """Publish a complete snapshot and record, with KV or stripped payload bytes."""
        self._require_open()
        await self._stop_active()
        session_id = self._session.id
        session_dir = self.store.session_dir(session_id)
        request_view = self._context_owner.view_for_save()
        validate_save_messages(
            self._messages,
            () if request_view is None else request_view,
            has_vision=self._session.engine.has_vision_encoder(),
        )
        tokens = list(self._session.transcript.tokens)
        if not tokens:
            raise StoreError("cannot save a session with an empty transcript")
        holder = self._holder()
        run_id = await self._next_save_run_id(holder.current)

        payloads_supported = self._session.file_payloads_supported()
        payload_bytes = 0
        if payloads_supported:
            written: _PayloadWrite = {}

            def write_payload(file: BinaryIO) -> int:
                saved = self._session.save_payload(file, header=_PLACEHOLDER_HEADER)
                written["tokens"] = saved.tokens
                written["payload_bytes"] = saved.payload_bytes
                return saved.payload_bytes

            payload_bytes = self.store.write_kv_stream_atomic(
                session_dir / "session.kv",
                write_payload,
            )
            if written.get("tokens") != len(tokens) or written.get("payload_bytes") != payload_bytes:
                raise EngineError(
                    f"the native payload covers {written.get('tokens')} tokens, the transcript has {len(tokens)}"
                )

        snapshot = build_save_snapshot(run_id=run_id, session_id=session_id, messages=self._messages)
        await holder.current.register_run(
            StepRunRecord(
                run_id=run_id,
                conversation_id=session_id,
                agent_name="ds4py",
            )
        )
        await holder.current.save_snapshot(snapshot)

        info = self._session.engine.info
        record = build_save_record(
            snapshot=snapshot,
            session_id=session_id,
            model_id=info.model_id,
            quant_bits=info.routed_quant_bits,
            ctx=self._session.engine.config.ctx,
            title=self._title,
            created_at=self._created_at,
            last_used=self._timestamp(),
            payload_bytes=payload_bytes,
            tokens=tokens,
            segments=self.model.binder.export_segments(),
            request_view=request_view,
            family=info.family if (info.is_mistral5 or info.model_id in RENUMBERED_DOWNSTREAM_MODEL_IDS) else None,
        )
        self.store.write_record_atomic(session_dir / "save.json", record)
        if not payloads_supported:
            (session_dir / "session.kv").unlink(missing_ok=True)
        self._session.emit("saved", record=record.to_dict(), payload_bytes=payload_bytes)
        return record

    async def _next_save_run_id(self, store: FileStepStore) -> str:
        prefix = f"{self._session.id}{_SAVE_PREFIX}"
        runs = await store.list_runs(conversation_id=self._session.id)
        numbers = [
            int(run.run_id[len(prefix) :])
            for run in runs
            if run.run_id.startswith(prefix) and run.run_id[len(prefix) :].isdigit()
        ]
        return f"{prefix}{max(numbers, default=0) + 1}"

    def _abort_restore(
        self,
        snapshot: ContinuableSnapshot,
        record: SaveRecord,
    ) -> None:
        """Leave the committed target empty, never paired with old native state."""
        self._session.reconcile_round(0)
        self.model.binder.forget()
        self._context_owner.restore_state(snapshot.messages, restore_boundary="switched")
        if self._notes is not None:
            self._notes.sync_from_segments(())
        self._messages = list(snapshot.messages)
        self._title = record.title
        self._created_at = record.created_at
        self._status = "error"

    async def _save_snapshot(self, record: SaveRecord) -> ContinuableSnapshot:
        """Read the exact snapshot named by a save record."""
        snapshots = await self._step_store(record.session_id).list_snapshots(
            run_id=record.run_id,
            include_interrupted=True,
        )
        snapshot = next(
            (item for item in snapshots if item.step_index == record.step_index),
            None,
        )
        if snapshot is None:
            session_dir = self.store.session_dir(record.session_id)
            raise StoreError(
                f"{session_dir}: the save record names snapshot {record.run_id} "
                f"step {record.step_index}, which is missing"
            )
        return snapshot

    async def switch(self, session_prefix: str) -> SaveRecord:
        """Adopt a saved session: load its KV, or render its snapshot fresh."""
        self._require_open()
        await self._stop_active()
        record, _record_path = self.store.find(session_prefix)
        snapshot = await self._save_snapshot(record)
        await self._restore_record(record, snapshot)
        return record

    async def _restore_record(self, record: SaveRecord, snapshot: ContinuableSnapshot) -> None:
        """Restore the exact record and snapshot already selected by the caller."""
        self.store.validate_for_engine(record, self._session.engine.info)
        session_dir = self.store.session_dir(record.session_id)
        plan = plan_restore(record, session_dir, self.store)
        owner = self._context_owner
        case, frontier = prepare_restore_case(
            binder=self.model.binder,
            snapshot=snapshot,
            record=record,
            session_dir=session_dir,
            plan=plan,
            request_view_enabled=owner.enabled,
            payload_support=self._session.file_payloads_supported,
            restore_boundary="switched",
        )
        plan = case.plan
        if self._identity_hooks_configured:
            self._before_identity()
        elif self._record is not None:
            self._record.relocate(session_dir / "events.jsonl")
        outcome: dict[str, object] = {}

        def restore() -> RestoreResult:
            if self._identity_hooks_configured and self._record is not None:
                self._record.relocate(session_dir / "events.jsonl")
            try:
                result = restore_snapshot(
                    session=self._session,
                    binder=self.model.binder,
                    notes=self._notes,
                    record=record,
                    snapshot=snapshot,
                    plan=plan,
                    session_dir=session_dir,
                    use_request_view=case.use_request_view,
                    ignore_view_segments=case.ignore_view_segments,
                )
            except BaseException:
                self._abort_restore(snapshot, record)
                raise
            outcome.update(result)
            owner.restore_state(
                snapshot.messages,
                frontier if case.use_request_view and outcome.get("restore_path") == "kv" else None,
                restore_boundary="switched",
            )
            self._messages = list(snapshot.messages)
            self._title = record.title
            self._created_at = record.created_at
            return {
                "restore_path": result["restore_path"],
                "mismatch": result["mismatch"],
            }

        self._session.switch(
            record.session_id,
            restore=restore,
            record=record.to_dict(),
            restore_path=plan.path,
            mismatch=plan.mismatch,
        )
        if self._identity_hooks_configured:
            try:
                self._after_identity()
            except BaseException:
                self._status = "error"
                raise
        self._status = "idle"
        if "rejected" in outcome:
            self._session.emit(
                "restore_rejected",
                record=record.to_dict(),
                mismatch=outcome["rejected"],
            )

    async def new(self) -> str:
        """Start a clean session; the old directory and its files stay intact."""
        self._require_open()
        await self._stop_active()
        if self._identity_hooks_configured:
            self._before_identity()
        session_id = self._session.new()
        self._messages = []
        self._title = ""
        self._status = "idle"
        self._created_at = self._timestamp()
        self.model.binder.forget()
        self._context_owner.restore_state(())
        if self._record is not None:
            self._record.relocate(self.store.session_dir(session_id) / "events.jsonl")
        if self._notes is not None:
            self._notes.sync_from_segments(())
        if self._identity_hooks_configured:
            try:
                self._after_identity()
            except BaseException:
                self._status = "error"
                raise
        return session_id

    async def fork(self) -> str:
        """Copy identity for a new session directory; live state stays bound."""
        self._require_open()
        await self._stop_active()
        session_id = self._session.fork()
        self._relocate_session_stores(session_id)
        return session_id

    async def close(self) -> None:
        """Claim the activity slot, drain prior work, and tear down once."""
        if self._closed:
            return
        previous = self._active
        if previous is not None and previous.kind == "close":
            await drain_operation(previous.done)
            return
        task = asyncio.current_task()
        if task is None:
            raise AssertionError("runtime close requires an asyncio task")
        closing = _Activity(task, asyncio.get_running_loop().create_future(), "close")
        self._active = closing
        cancelled: asyncio.CancelledError | None = None
        try:
            if previous is not None:
                self._cancel_activity(previous)
                if previous.task is not task:
                    try:
                        await await_retained(previous.done)
                    except asyncio.CancelledError as error:
                        # The close caller keeps its cancellation surface after teardown.
                        cancelled = error
            self._closed = True
            self._status = "closed"
            try:
                self._session.close()
            except BaseException as error:
                if cancelled is not None:
                    raise cancelled from error
                raise
        finally:
            self._release_activity(closing)
        if cancelled is not None:
            raise cancelled
