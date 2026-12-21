"""Hosted agent runs keep AgentRuntime lifecycle with a host-owned step store."""

import asyncio
import contextlib
import threading
import time
from pathlib import Path
from typing import Any, override

import anyio
import anyio.lowlevel
import pytest
from pydantic_ai import Agent, AgentRunResult
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.step_persistence import FileStepStore, StepEvent, StepPersistence
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from test_runtime import (
    BlockingAfterStartModel,
    BlockingModel,
    dump,
    fake_engine,
    make_model,
    project_dir,
    read_events,
    scripted_rounds,
)

from ds4py._native.fake import FAKE_EOS
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.engine.events import Stopped
from ds4py.engine.sampling import SamplingPolicy
from ds4py.errors import EngineError
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore


def test_hosted_run_adopts_history_and_records_once(tmp_path: Path) -> None:
    """A host-driven agent loop must not bypass runtime state or add a second recorder."""
    with fake_engine(script=scripted_rounds("hosted answer")) as engine:
        runtime = AgentRuntime(make_model(engine), tmp_path)
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            result = await runtime.components.agent.run(
                "hello",
                message_history=runtime.messages,
                conversation_id=runtime.session_id,
                run_id="hosted-run",
                capabilities=runtime.hosted_capabilities(host_store),
            )

            snapshot = await host_store.latest_snapshot(run_id="hosted-run")
            local_snapshot = await runtime._holder().current.latest_snapshot(run_id="hosted-run")

            assert runtime.status == "success"
            assert dump(runtime.messages) == dump(result.all_messages())
            assert snapshot is not None
            assert snapshot.state == "complete"
            assert local_snapshot is None

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_mistral_hosted_agent_executes_tool_and_answers_second_round(tmp_path: Path) -> None:
    tool = '[TOOL_CALLS]add[ARGS]{"a":2,"b":3}'
    with fake_engine(family="mistral5", script=scripted_rounds(tool, "sum=5")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")
        calls: list[tuple[int, int]] = []
        toolset = FunctionToolset()

        @toolset.tool_plain
        def add(a: int, b: int) -> int:
            calls.append((a, b))
            return a + b

        async def scenario() -> None:
            result = await runtime.components.agent.run(
                "add two and three",
                conversation_id=runtime.session_id,
                run_id="mistral-tool",
                capabilities=runtime.hosted_capabilities(host_store),
                toolsets=[toolset],
            )
            assert result.output == "sum=5"
            assert calls == [(2, 3)]
            responses = [m for m in result.all_messages() if isinstance(m, ModelResponse)]
            assert len(responses) == 2

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_stock_pax_session_finalizes_hosted_turn_at_host_boundary(tmp_path: Path) -> None:
    """Pax's separate TurnStart/prompt and TurnEnd tasks must release the turn before the next prompt."""
    with fake_engine(script=scripted_rounds("stock answer", "second answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        session = Session(
            Agent(),
            deps=None,
            conversations=SqliteSessionStore(database=tmp_path / "sessions.db"),
            workspace=tmp_path,
        )
        session.model = "ds4:current"
        session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
        store = session.step_store
        assert store is not None
        session.plugins = tuple(runtime.hosted_capabilities(store))

        async def scenario() -> None:
            await runtime.adopt_host_conversation(session.conversation_id, session.messages)
            interrupts = Interrupts(signals=False)
            hook_tasks = []

            async def prompt(text: str) -> None:
                hook_tasks.append(asyncio.current_task())
                runtime.begin_hosted_turn()
                result = await session.prompt(text)
                assert result.output == text

            async def end() -> None:
                hook_tasks.append(asyncio.current_task())
                await runtime.end_hosted_turn(outcome="completed")

            assert await interrupts.run(prompt("stock answer"))
            assert await interrupts.run(end())
            assert runtime.status == "success"
            assert runtime._active is None

            assert await interrupts.run(prompt("second answer"))
            assert await interrupts.run(end())
            assert hook_tasks[0] is not hook_tasks[1]
            assert hook_tasks[2] is not hook_tasks[3]
            assert runtime.status == "success"
            assert runtime._active is None
            assert dump(runtime.messages) == dump(session.messages)
            runs = await store.list_runs()
            assert len(runs) == 2
            for run in runs:
                snapshot = await store.latest_snapshot(run_id=run.run_id)
                assert snapshot is not None
                assert snapshot.state == "complete"

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_stock_pax_cancellation_finalizes_on_separate_turn_end_task(tmp_path: Path) -> None:
    """A cancelled foreground prompt must still reconcile when Pax dispatches TurnEnd in a new task."""
    with fake_engine(script=scripted_rounds("unused")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path))
        session = Session(
            Agent(),
            deps=None,
            conversations=SqliteSessionStore(database=tmp_path / "sessions.db"),
            workspace=tmp_path,
        )
        session.model = "ds4:current"
        session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
        store = session.step_store
        assert store is not None
        session.plugins = tuple(runtime.hosted_capabilities(store))

        async def scenario() -> None:
            await runtime.adopt_host_conversation(session.conversation_id, session.messages)
            model.entered = asyncio.Event()
            model.release = asyncio.Event()
            interrupts = Interrupts(signals=False)

            async def prompt() -> None:
                runtime.begin_hosted_turn()
                await session.prompt("interrupt")

            operation = asyncio.create_task(interrupts.run(prompt()))
            await asyncio.wait_for(model.entered.wait(), timeout=10)
            assert interrupts.cancel()
            assert not await asyncio.wait_for(operation, timeout=5)
            assert await interrupts.run(runtime.end_hosted_turn(outcome="cancelled", error=asyncio.CancelledError()))

            assert runtime.status == "interrupted"
            assert runtime._active is None
            runs = await store.list_runs()
            assert len(runs) == 1
            events = await store.list_events(run_id=runs[0].run_id)
            assert [event.kind for event in events if event.kind in {"run_completed", "run_failed"}] == ["run_failed"]
            snapshot = await store.latest_snapshot(run_id=runs[0].run_id, include_interrupted=True)
            assert snapshot is not None
            assert snapshot.state == "interrupted"

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_stock_pax_session_merges_plain_step_persistence_into_one_terminal_record(tmp_path: Path) -> None:
    """Pax persistence and ds4's deferred store must retain one recorder and one coherent terminal write."""
    with fake_engine(script=scripted_rounds("merged answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        session = Session(
            Agent(),
            deps=None,
            conversations=SqliteSessionStore(database=tmp_path / "sessions.db"),
            workspace=tmp_path,
        )
        session.model = "ds4:current"
        session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
        store = session.step_store
        assert store is not None
        session.plugins = (
            StepPersistence(store=store, capture_frontier=True),
            *runtime.hosted_capabilities(store),
        )

        async def scenario() -> None:
            await runtime.adopt_host_conversation(session.conversation_id, session.messages)
            runtime.begin_hosted_turn()
            result = await session.prompt("hello")
            await runtime.end_hosted_turn(outcome="completed")

            events = await store.list_events(run_id=result.run_id)
            terminal = [event for event in events if event.kind in {"run_completed", "run_failed"}]
            snapshot = await store.latest_snapshot(run_id=result.run_id)
            assert [event.kind for event in terminal] == ["run_completed"]
            assert snapshot is not None
            assert snapshot.state == "complete"
            assert dump(snapshot.messages) == dump(session.messages)
            assert dump(runtime.messages) == dump(session.messages)
            assert runtime.status == "success"
            assert runtime._active is None

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_hosted_run_rejects_unadopted_conversation_before_native_write(tmp_path: Path) -> None:
    """An idle runtime must not let a background child write through its parent's native identity."""
    with fake_engine(script=scripted_rounds("must not run")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")
        events = []
        runtime.model.session.on_event(events.append)

        async def scenario() -> None:
            with pytest.raises(EngineError, match="does not match adopted session"):
                await runtime.components.agent.run(
                    "background work",
                    message_history=runtime.messages,
                    conversation_id="unadopted-child",
                    run_id="wrong-id-run",
                    capabilities=runtime.hosted_capabilities(host_store),
                )

            assert runtime.session_id != "unadopted-child"
            assert runtime.status == "idle"
            assert runtime.model.session.transcript.tokens == ()
            assert events == []
            assert await host_store.latest_snapshot(run_id="wrong-id-run") is None

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_hosted_image_input_preserves_ds4_vision_refusal(tmp_path: Path) -> None:
    """Pax can accept image input, but ds4 must keep its explicit pre-M5 refusal and avoid native writes."""
    with fake_engine(script=scripted_rounds("unused")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            image = BinaryContent(data=b"\x89PNG\r\n\x1a\n", media_type="image/png")
            with pytest.raises(EngineError, match="image input requires M5 vision support"):
                await runtime.components.agent.run(
                    ["describe this image", image],
                    conversation_id=runtime.session_id,
                    capabilities=runtime.hosted_capabilities(host_store),
                )
            assert runtime.status == "error"
            assert runtime.model.session.transcript.tokens == ()

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


@pytest.mark.parametrize("register_turn", [True, False], ids=["registered", "unregistered"])
def test_hosted_turn_cancel_targets_current_prompt_task(tmp_path: Path, register_turn: bool) -> None:
    """Registered turns cancel the outer prompt; native-only cancellation never targets plugin startup."""
    with fake_engine(script=scripted_rounds("unused")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            outer = asyncio.current_task()
            assert outer is not None
            capabilities = runtime.hosted_capabilities(host_store)
            model.entered = asyncio.Event()
            model.release = asyncio.Event()

            async def invoke() -> None:
                if register_turn:
                    runtime.begin_hosted_turn()
                try:
                    await runtime.components.agent.run(
                        "interrupt",
                        conversation_id=runtime.session_id,
                        capabilities=capabilities,
                    )
                finally:
                    if register_turn:
                        await runtime.end_hosted_turn(outcome="cancelled", error=asyncio.CancelledError())

            prompt = asyncio.create_task(invoke())
            await asyncio.wait_for(model.entered.wait(), timeout=10)
            runtime.cancel()
            if not register_turn:
                # Without a public entry-point registration only native cancellation is supported.
                assert outer.cancelling() == 0
                prompt.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(prompt, timeout=5)
            assert outer.cancelling() == 0

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


@pytest.mark.parametrize("entrypoint", ["hosted", "runtime"])
def test_hosted_outer_cancellation_interrupts_native_generation(tmp_path: Path, entrypoint: str) -> None:
    """Outer-task and public-runtime cancellation must drain native work without a stale cancel signal."""
    started = threading.Event()
    repeated = tokenize_rendered("a")[0]

    def script(_prompt: Any, generated: Any) -> int:
        started.set()
        time.sleep(0.005)
        return repeated if len(generated) < 100 else FAKE_EOS

    with fake_engine(script=script) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")
        events = []
        runtime.model.session.on_event(events.append)

        async def scenario() -> None:
            if entrypoint == "runtime":
                prompt = asyncio.create_task(runtime.run("interrupt"))
            else:
                prompt = asyncio.create_task(
                    runtime.components.agent.run(
                        "interrupt",
                        conversation_id=runtime.session_id,
                        capabilities=runtime.hosted_capabilities(host_store),
                    )
                )
            assert await asyncio.to_thread(started.wait, 10)
            if entrypoint == "runtime":
                runtime.cancel()
            else:
                prompt.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(prompt, timeout=5)

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())

    stopped = [event.payload["event"] for event in events if event.kind == "Stopped"]
    assert any(isinstance(event, Stopped) and event.reason == "interrupted" for event in stopped)
    assert not runtime.model.session._worker.cancel_event.is_set()


def test_hosted_registration_is_task_local_across_competing_callers(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("unused")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")
        registered = asyncio.Event()
        proceed = asyncio.Event()

        async def scenario() -> None:
            model.entered = asyncio.Event()
            model.release = asyncio.Event()

            async def invoke() -> None:
                runtime.begin_hosted_turn()
                registered.set()
                await proceed.wait()
                try:
                    await runtime.components.agent.run(
                        "interrupt",
                        conversation_id=runtime.session_id,
                        capabilities=runtime.hosted_capabilities(host_store),
                    )
                finally:
                    await runtime.end_hosted_turn(outcome="cancelled", error=asyncio.CancelledError())

            prompt = asyncio.create_task(invoke())
            await asyncio.wait_for(registered.wait(), timeout=5)

            async def competing_registration() -> None:
                runtime.begin_hosted_turn()
                await runtime.end_hosted_turn(outcome="completed")

            await asyncio.create_task(competing_registration())
            proceed.set()
            await asyncio.wait_for(model.entered.wait(), timeout=10)
            runtime.cancel()
            done, _pending = await asyncio.wait({prompt}, timeout=0.5)
            if prompt not in done:
                model.release.set()
                prompt.cancel()
            await asyncio.gather(prompt, return_exceptions=True)
            assert prompt in done, "another task replaced the admitted caller registration"
            assert prompt.cancelled()

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_overlapping_duplicate_run_does_not_replace_admitted_store_entry(tmp_path: Path) -> None:
    """A rejected call reusing capabilities must leave the admitted run's deferred terminal intact."""
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("answer")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path), store=store)
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            model.entered = asyncio.Event()
            model.release = asyncio.Event()
            capabilities = runtime.hosted_capabilities(host_store)
            prompt = asyncio.create_task(
                runtime.components.agent.run(
                    "first",
                    conversation_id=runtime.session_id,
                    run_id="shared-run",
                    capabilities=capabilities,
                )
            )
            await asyncio.wait_for(model.entered.wait(), timeout=10)
            with pytest.raises(EngineError, match="run is already active"):
                await runtime.components.agent.run(
                    "rejected",
                    conversation_id=runtime.session_id,
                    run_id="shared-run",
                    capabilities=capabilities,
                )
            model.release.set()
            result = await asyncio.wait_for(prompt, timeout=5)

            assert result.output == "answer"
            assert runtime.status == "success"
            assert runtime._active is None
            events = await host_store.list_events(run_id="shared-run")
            assert [event.kind for event in events if event.kind in {"run_completed", "run_failed"}] == [
                "run_completed"
            ]
            ds4_events = read_events(store.session_dir(runtime.session_id) / "events.jsonl")
            assert [line["payload"]["status"] for line in ds4_events if line["kind"] == "run_end"] == ["success"]

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_inherited_registration_cannot_displace_stock_parent_invocation(tmp_path: Path) -> None:
    """A stock-agent child must not inherit its parent's host registration or admitted recorder slot."""
    with fake_engine(script=scripted_rounds("parent answer")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path))
        session = Session(
            Agent(),
            deps=None,
            conversations=SqliteSessionStore(database=tmp_path / "sessions.db"),
            workspace=tmp_path,
        )
        session.model = "ds4:current"
        session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
        host_store = session.step_store
        assert host_store is not None
        capabilities = tuple(runtime.hosted_capabilities(host_store))
        session.plugins = capabilities

        async def scenario() -> None:
            await runtime.adopt_host_conversation(session.conversation_id, session.messages)
            model.entered = asyncio.Event()
            model.release = asyncio.Event()

            async def invoke() -> AgentRunResult[str]:
                runtime.begin_hosted_turn()
                parent = asyncio.create_task(session.prompt("parent"))
                await asyncio.wait_for(model.entered.wait(), timeout=10)
                with pytest.raises(EngineError, match="does not match adopted session"):
                    await session.agent.run(
                        "child",
                        model=runtime.model,
                        conversation_id="unadopted-child",
                        run_id="child-run",
                        capabilities=capabilities,
                    )
                model.release.set()
                result = await asyncio.wait_for(parent, timeout=5)
                assert result.output == "parent answer"
                await runtime.end_hosted_turn(outcome="completed")
                return result

            result = await invoke()
            assert runtime.status == "success"
            assert runtime._active is None
            assert await host_store.get_run(run_id="child-run") is None
            events = await host_store.list_events(run_id=result.run_id)
            assert [event.kind for event in events if event.kind in {"run_completed", "run_failed"}] == [
                "run_completed"
            ]

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_rejected_host_run_does_not_steal_admitted_record_identity(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("answer")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path), store=store)
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            model.entered = asyncio.Event()
            model.release = asyncio.Event()

            async def invoke() -> None:
                runtime.begin_hosted_turn()
                try:
                    await runtime.components.agent.run(
                        "first",
                        conversation_id=runtime.session_id,
                        run_id="admitted",
                        capabilities=runtime.hosted_capabilities(host_store),
                    )
                finally:
                    await runtime.end_hosted_turn(outcome="completed")

            prompt = asyncio.create_task(invoke())
            await asyncio.wait_for(model.entered.wait(), timeout=10)
            with pytest.raises(EngineError, match="run is already active"):
                await runtime.components.agent.run(
                    "rejected",
                    conversation_id=runtime.session_id,
                    run_id="rejected",
                    capabilities=runtime.hosted_capabilities(host_store),
                )
            model.release.set()
            await asyncio.wait_for(prompt, timeout=5)

            events = read_events(store.session_dir(runtime.session_id) / "events.jsonl")
            run_ids = {line["run_id"] for line in events if line["run_id"] is not None}
            assert run_ids == {"admitted"}

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_unregistered_host_cancellation_is_terminal_and_clears_native_signal(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("unused", "after")) as engine:
        model = BlockingAfterStartModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path), store=store)
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            model.entered = asyncio.Event()
            model.release = asyncio.Event()
            prompt = asyncio.create_task(
                runtime.components.agent.run(
                    "interrupt",
                    conversation_id=runtime.session_id,
                    run_id="unregistered-cancel",
                    capabilities=runtime.hosted_capabilities(host_store),
                )
            )
            await asyncio.wait_for(model.entered.wait(), timeout=10)
            runtime.cancel()
            model.release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(prompt, timeout=5)
            assert runtime.status == "interrupted"
            assert not model.session._worker.cancel_event.is_set()
            snapshot = await host_store.latest_snapshot(run_id="unregistered-cancel", include_interrupted=True)
            assert snapshot is not None
            assert snapshot.state == "interrupted"

            model.entered = asyncio.Event()
            model.release = asyncio.Event()
            model.release.set()
            result = await runtime.run("after")
            assert result.output == "after"
            assert runtime.status == "success"

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


class _GatedLatestSnapshotStore(FileStepStore):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.lookup_started = asyncio.Event()
        self.release_lookup = asyncio.Event()

    @override
    async def latest_snapshot(self, *, run_id: str, include_interrupted: bool = False) -> Any:
        self.lookup_started.set()
        await self.release_lookup.wait()
        return await super().latest_snapshot(run_id=run_id, include_interrupted=include_interrupted)


def test_repeated_cancellation_drains_terminal_reconciliation(tmp_path: Path) -> None:
    """A second raw task cancellation must not abandon an in-flight terminal snapshot write."""
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("unused")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path), store=store)
        host_store = _GatedLatestSnapshotStore(tmp_path / "host-steps")

        async def scenario() -> None:
            model.entered = asyncio.Event()
            model.release = asyncio.Event()

            async def invoke() -> None:
                runtime.begin_hosted_turn()
                try:
                    await runtime.components.agent.run(
                        "interrupt",
                        conversation_id=runtime.session_id,
                        run_id="repeated-cancel",
                        capabilities=runtime.hosted_capabilities(host_store),
                    )
                finally:
                    await runtime.end_hosted_turn(outcome="cancelled", error=asyncio.CancelledError())

            prompt = asyncio.create_task(invoke())
            await asyncio.wait_for(model.entered.wait(), timeout=10)
            runtime.cancel()
            await asyncio.wait_for(host_store.lookup_started.wait(), timeout=5)
            runtime.cancel()
            host_store.release_lookup.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(prompt, timeout=5)

            assert runtime._active is None
            assert runtime.status == "interrupted"
            events = read_events(store.session_dir(runtime.session_id) / "events.jsonl")
            assert [line["payload"]["status"] for line in events if line["kind"] == "run_end"] == ["interrupted"]
            host_events = await host_store.list_events(run_id="repeated-cancel")
            assert [event.kind for event in host_events if event.kind in {"run_completed", "run_failed"}] == [
                "run_failed"
            ]

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


class _TerminalWriteFailureStore(FileStepStore):
    @override
    async def append_event(self, event: StepEvent) -> None:
        if event.kind in {"run_completed", "run_failed"}:
            raise OSError("host terminal write failed")
        await super().append_event(event)


def test_host_terminal_write_failure_records_only_ds4_error(tmp_path: Path) -> None:
    """A failed host commit must not leave both success and error in ds4's terminal log."""
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path), store=store)
        host_store = _TerminalWriteFailureStore(tmp_path / "host-steps")
        terminal_events = []
        runtime.on_event(terminal_events.append, kinds={"run_end"})

        async def scenario() -> None:
            with pytest.raises(OSError, match=r"^host terminal write failed$"):
                await runtime.components.agent.run(
                    "hello",
                    conversation_id=runtime.session_id,
                    run_id="host-terminal-failure",
                    capabilities=runtime.hosted_capabilities(host_store),
                )

            events = read_events(store.session_dir(runtime.session_id) / "events.jsonl")
            terminal = [line for line in events if line["kind"] == "run_end"]
            assert [line["payload"]["status"] for line in terminal] == ["error"]
            assert terminal[0]["run_id"] == "host-terminal-failure"
            assert terminal[0]["payload"]["error"] == "host terminal write failed"
            assert runtime.status == "error"
            assert runtime._active is None
            assert [event.payload["status"] for event in terminal_events] == ["error"]
            host_events = await host_store.list_events(run_id="host-terminal-failure")
            assert all(event.kind not in {"run_completed", "run_failed"} for event in host_events)

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


class _StartWriteFailureStore(FileStepStore):
    @override
    async def append_event(self, event: StepEvent) -> None:
        if event.kind == "run_started":
            raise OSError("host start write failed")
        await super().append_event(event)


def test_host_start_write_failure_preserves_error_and_records_failure(tmp_path: Path) -> None:
    """Registration without a deferred terminal must still finalize as a startup failure."""
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("unused")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path), store=store)
        host_store = _StartWriteFailureStore(tmp_path / "host-steps")

        async def scenario() -> None:
            with pytest.raises(OSError, match=r"^host start write failed$"):
                await runtime.components.agent.run(
                    "hello",
                    conversation_id=runtime.session_id,
                    run_id="host-start-failure",
                    capabilities=runtime.hosted_capabilities(host_store),
                )

            events = read_events(store.session_dir(runtime.session_id) / "events.jsonl")
            terminal = [line for line in events if line["kind"] == "run_end"]
            assert [line["payload"]["status"] for line in terminal] == ["error"]
            assert terminal[0]["run_id"] == "host-start-failure"
            assert terminal[0]["payload"]["error"] == "host start write failed"
            assert runtime.status == "error"
            assert runtime._active is None

            host_events = await host_store.list_events(run_id="host-start-failure")
            assert [event.kind for event in host_events] == ["run_failed"]
            assert host_events[0].error == "OSError('host start write failed')"

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


class _FailingExitToolset(FunctionToolset):
    @override
    async def __aexit__(self, *_args: object) -> None:
        raise OSError("toolset exit failed")


def test_outer_toolset_exit_failure_cannot_publish_success(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("answer", "after")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path), store=store)
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            with pytest.raises(OSError, match="toolset exit failed"):
                await runtime.components.agent.run(
                    "hello",
                    conversation_id=runtime.session_id,
                    run_id="exit-failure",
                    capabilities=runtime.hosted_capabilities(host_store),
                    toolsets=[_FailingExitToolset()],
                )
            assert runtime.status == "error"
            events = read_events(store.session_dir(runtime.session_id) / "events.jsonl")
            terminal = [line for line in events if line["kind"] == "run_end"]
            assert terminal[-1]["run_id"] == "exit-failure"
            assert terminal[-1]["payload"]["status"] == "error"
            host_events = await host_store.list_events(run_id="exit-failure")
            assert host_events[-1].kind == "run_failed"
            assert all(event.kind != "run_completed" for event in host_events)

            result = await runtime.run("after")
            assert result.output == "after"

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_duplicate_host_run_id_leaves_live_head_and_prior_snapshots_unchanged(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("first answer", "second answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            for prompt, run_id in [("first", "duplicate"), ("second", "current")]:
                await runtime.components.agent.run(
                    prompt,
                    message_history=runtime.messages,
                    conversation_id=runtime.session_id,
                    run_id=run_id,
                    capabilities=runtime.hosted_capabilities(host_store),
                )
            live_head = dump(runtime.messages)
            first_snapshots = await host_store.list_snapshots(run_id="duplicate", include_interrupted=True)

            with pytest.raises(ValueError, match="single-shot"):
                await runtime.components.agent.run(
                    "reused",
                    message_history=[],
                    conversation_id=runtime.session_id,
                    run_id="duplicate",
                    capabilities=runtime.hosted_capabilities(host_store),
                )

            assert dump(runtime.messages) == live_head
            assert runtime.status == "success"
            assert len(await host_store.list_snapshots(run_id="duplicate", include_interrupted=True)) == len(
                first_snapshots
            )

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_child_host_run_does_not_inherit_outer_task_registration(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("unused")) as engine:
        model = BlockingAfterStartModel(engine.session(), sampling=SamplingPolicy(seed=1))
        runtime = AgentRuntime(model, project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            parent = asyncio.current_task()
            assert parent is not None
            model.entered = asyncio.Event()
            model.release = asyncio.Event()
            runtime.begin_hosted_turn()
            try:
                child = asyncio.create_task(
                    runtime.components.agent.run(
                        "child",
                        conversation_id=runtime.session_id,
                        run_id="child-run",
                        capabilities=runtime.hosted_capabilities(host_store),
                    )
                )
                await asyncio.wait_for(model.entered.wait(), timeout=10)
                runtime.cancel()
                model.release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(child, timeout=5)
                assert parent.cancelling() == 0
            finally:
                model.release.set()
                await runtime.end_hosted_turn(outcome="completed")

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_hosted_run_stream_is_rejected_before_activity_admission(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("after")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        host_store = FileStepStore(tmp_path / "host-steps")

        async def scenario() -> None:
            with pytest.raises(EngineError, match=r"hosted runs require Agent\.run"):
                async with runtime.components.agent.run_stream(
                    "stream",
                    conversation_id=runtime.session_id,
                    capabilities=runtime.hosted_capabilities(host_store),
                ):
                    pass
            assert runtime.status == "idle"

            result = await runtime.run("after")
            assert result.output == "after"

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


class _CancellingExitToolset(FunctionToolset):
    def __init__(self, scope: anyio.CancelScope) -> None:
        super().__init__()
        self.scope = scope

    @override
    async def __aexit__(self, *_args: object) -> None:
        self.scope.cancel()
        await anyio.lowlevel.checkpoint()


def test_outer_exit_cancellation_finalizes_both_recorders(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path), store=store)
        host_store = FileStepStore(tmp_path / "host-steps")
        events = []
        runtime.model.session.on_event(events.append)

        async def scenario() -> None:
            with anyio.CancelScope() as scope:
                await runtime.components.agent.run(
                    "hello",
                    conversation_id=runtime.session_id,
                    run_id="exit-cancellation",
                    capabilities=runtime.hosted_capabilities(host_store),
                    toolsets=[_CancellingExitToolset(scope)],
                )
            assert scope.cancel_called

            assert runtime.status == "interrupted"
            terminal = [event for event in events if event.kind == "run_end"]
            assert terminal[-1].payload["status"] == "interrupted"
            host_events = await host_store.list_events(run_id="exit-cancellation")
            assert host_events[-1].kind == "run_failed"
            snapshot = await host_store.latest_snapshot(run_id="exit-cancellation", include_interrupted=True)
            assert snapshot is not None
            assert snapshot.state == "interrupted"

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_adopt_empty_host_conversation_resets_native_identity(tmp_path: Path) -> None:
    """Pax /new must not leave the previous conversation in the native transcript."""
    with fake_engine(script=scripted_rounds("old answer", "new answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))

        async def scenario() -> None:
            await runtime.run("old prompt")
            await runtime.adopt_host_conversation("pax-new", [])

            assert runtime.session_id == "pax-new"
            assert runtime.messages == []
            assert runtime.model.session.transcript.tokens == ()
            assert not runtime.model.session.transcript.chat

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())


def test_adopt_saved_host_conversation_restores_native_state(tmp_path: Path) -> None:
    """A fresh Pax process can restore ds4 KV instead of re-rendering a saved conversation."""
    project = project_dir(tmp_path)
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("saved answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project, store=store)

        async def save() -> tuple[str, str, tuple[int, ...], list[ModelMessage]]:
            await runtime.run("save this")
            await runtime.save()
            return runtime.session_id, dump(runtime.messages), runtime.model.session.transcript.tokens, runtime.messages

        try:
            session_id, expected_messages, expected_tokens, saved_messages = asyncio.run(save())
        finally:
            asyncio.run(runtime.close())

    with fake_engine(script=scripted_rounds("unused")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=store)

        async def resume() -> None:
            await restored.adopt_host_conversation(session_id, saved_messages)

            assert restored.session_id == session_id
            assert dump(restored.messages) == expected_messages
            assert restored.model.session.transcript.tokens == expected_tokens

        try:
            asyncio.run(resume())
        finally:
            asyncio.run(restored.close())


def test_adoption_reserves_identity_until_snapshot_selection_commits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = project_dir(tmp_path)
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("saved answer")) as engine:
        saved = AgentRuntime(make_model(engine), project, store=store)

        async def save() -> tuple[str, list[ModelMessage]]:
            await saved.run("save this")
            await saved.save()
            return saved.session_id, saved.messages

        try:
            session_id, saved_messages = asyncio.run(save())
        finally:
            asyncio.run(saved.close())

    with fake_engine(script=scripted_rounds("wrong answer")) as engine:
        model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
        restored = AgentRuntime(model, project, store=store)

        async def scenario() -> None:
            model.entered = asyncio.Event()
            model.release = asyncio.Event()
            snapshot_ready = asyncio.Event()
            release_snapshot = asyncio.Event()
            original = restored._save_snapshot

            async def delayed_snapshot(record: Any) -> Any:
                snapshot = await original(record)
                snapshot_ready.set()
                await release_snapshot.wait()
                return snapshot

            monkeypatch.setattr(restored, "_save_snapshot", delayed_snapshot)
            adoption = asyncio.create_task(restored.adopt_host_conversation(session_id, saved_messages))
            await asyncio.wait_for(snapshot_ready.wait(), timeout=5)
            old_prompt = asyncio.create_task(restored.run("old turn"))
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(model.entered.wait(), timeout=0.2)

            release_snapshot.set()
            await asyncio.wait_for(adoption, timeout=5)
            model.release.set()
            with pytest.raises(EngineError, match="conversation adoption is already active"):
                await asyncio.wait_for(old_prompt, timeout=5)
            assert restored.session_id == session_id
            assert dump(restored.messages) == dump(saved_messages)

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(restored.close())


def test_adopt_host_conversation_does_not_resolve_prefixes(tmp_path: Path) -> None:
    project = project_dir(tmp_path)
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("saved answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project, store=store)

        async def save() -> tuple[str, list[ModelMessage]]:
            await runtime.run("save this")
            await runtime.save()
            return runtime.session_id, runtime.messages

        try:
            session_id, saved_messages = asyncio.run(save())
        finally:
            asyncio.run(runtime.close())

    host_id = session_id[:8]
    with fake_engine(script=scripted_rounds("unused")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=store)

        async def resume() -> None:
            await restored.adopt_host_conversation(host_id, saved_messages)
            assert restored.session_id == host_id
            assert restored.messages == saved_messages
            assert restored.model.session.transcript.tokens == ()

        try:
            asyncio.run(resume())
        finally:
            asyncio.run(restored.close())


class _ChangingStore(SessionStore):
    def __init__(self, root: Path, first: Path, second: Path) -> None:
        super().__init__(root)
        self.first = first
        self.second = second
        self.reads = 0

    @override
    def read_record(self, path: Any) -> Any:
        self.reads += 1
        return super().read_record(self.first if self.reads == 1 else self.second)


def test_adopt_host_conversation_restores_the_compared_record_and_snapshot(tmp_path: Path) -> None:
    project = project_dir(tmp_path)
    store = SessionStore(tmp_path / "home")

    def save(prompt: str) -> tuple[str, list[ModelMessage], Path]:
        with fake_engine(script=scripted_rounds(f"{prompt} answer")) as engine:
            runtime = AgentRuntime(make_model(engine), project, store=store)

            async def scenario() -> tuple[str, list[ModelMessage], Path]:
                await runtime.run(prompt)
                await runtime.save()
                return (
                    runtime.session_id,
                    runtime.messages,
                    store.session_dir(runtime.session_id) / "save.json",
                )

            try:
                return asyncio.run(scenario())
            finally:
                asyncio.run(runtime.close())

    first_id, first_messages, first_path = save("first")
    _second_id, _second_messages, second_path = save("second")
    changing = _ChangingStore(tmp_path / "home", first_path, second_path)
    with fake_engine(script=scripted_rounds("unused")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=changing)

        async def resume() -> None:
            await restored.adopt_host_conversation(first_id, first_messages)
            assert restored.session_id == first_id
            assert dump(restored.messages) == dump(first_messages)

        try:
            asyncio.run(resume())
        finally:
            asyncio.run(restored.close())


def test_adopt_missing_or_stale_native_save_forces_fresh_render(tmp_path: Path) -> None:
    """Missing save records and mismatched Pax heads must never reuse unproven native tokens."""
    project = project_dir(tmp_path)
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("saved answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project, store=store)

        async def save() -> tuple[str, list[ModelMessage], tuple[int, ...]]:
            await runtime.run("save this")
            await runtime.save()
            return runtime.session_id, runtime.messages, runtime.model.session.transcript.tokens

        try:
            session_id, saved_messages, saved_tokens = asyncio.run(save())
        finally:
            asyncio.run(runtime.close())

    with fake_engine(script=scripted_rounds("unused")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=store)

        async def stale() -> None:
            await restored.adopt_host_conversation(session_id, [])
            assert restored.session_id == session_id
            assert restored.messages == []
            assert restored.model.session.transcript.tokens == ()

        try:
            asyncio.run(stale())
        finally:
            asyncio.run(restored.close())

    with fake_engine(script=scripted_rounds("fresh answer")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=store)

        async def divergent_non_empty_head() -> None:
            await restored.adopt_host_conversation(session_id, saved_messages)
            assert restored.model.session.transcript.tokens == saved_tokens

            transitions: list[str] = []
            restored.on_event(
                lambda event: transitions.append(event.kind),
                kinds={"switching", "session_end", "session_start", "switched"},
            )
            host_head = saved_messages[:1]
            await restored.adopt_host_conversation(session_id, host_head)

            assert restored.session_id == session_id
            assert restored.messages == host_head
            assert restored.model.session.transcript.tokens == ()
            assert transitions == ["switching", "session_end", "session_start", "switched"]

            syncs: list[Any] = []
            restored.on_event(lambda event: syncs.append(event.payload["event"]), kinds={"Synced"})
            result = await restored.run("next prompt")

            assert result.output == "fresh answer"
            assert len(syncs) == 1
            system_length = max(
                segment.end for segment in restored.model.session.transcript.segments if segment.kind == "system"
            )
            assert syncs[0].plan.kind == "extend"
            assert syncs[0].plan.reused == system_length
            assert syncs[0].prefilled == syncs[0].pos - system_length

        try:
            asyncio.run(divergent_non_empty_head())
        finally:
            asyncio.run(restored.close())

    with fake_engine(script=scripted_rounds("unused")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=SessionStore(tmp_path / "missing-home"))

        async def missing() -> None:
            await restored.adopt_host_conversation(session_id, saved_messages)
            assert restored.session_id == session_id
            assert restored.messages == saved_messages
            assert restored.model.session.transcript.tokens == ()

        try:
            asyncio.run(missing())
        finally:
            asyncio.run(restored.close())


@pytest.mark.parametrize("conversation_id", ["../escape", "nested/id", ".", "abc.", "a" * 175])
def test_host_conversation_id_is_validated_before_store_access(tmp_path: Path, conversation_id: str) -> None:
    store = SessionStore(tmp_path / "home")
    with fake_engine(script=scripted_rounds("unused")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path), store=store)
        original_id = runtime.session_id

        async def scenario() -> None:
            with pytest.raises(EngineError, match="invalid hosted conversation ID"):
                await runtime.adopt_host_conversation(conversation_id, [])
            assert runtime.session_id == original_id
            assert not store.session_dir(conversation_id).exists()

        try:
            asyncio.run(scenario())
        finally:
            asyncio.run(runtime.close())
