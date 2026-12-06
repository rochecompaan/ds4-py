"""Hosted agent runs keep AgentRuntime lifecycle with a host-owned step store."""

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, override

import pytest
from pydantic_ai.messages import BinaryContent, ModelMessage
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.step_persistence import FileStepStore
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
                        runtime.end_hosted_turn()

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
                    runtime.end_hosted_turn()

            prompt = asyncio.create_task(invoke())
            await asyncio.wait_for(registered.wait(), timeout=5)

            async def competing_registration() -> None:
                runtime.begin_hosted_turn()
                runtime.end_hosted_turn()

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
                    runtime.end_hosted_turn()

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

            result = await runtime.run("after")
            assert result.output == "after"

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
