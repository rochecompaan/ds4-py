"""The packaged ds4 plugin drives a real Pax session through AgentRuntime."""

import asyncio
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import Agent, AgentRunResult
from pydantic_ai.capabilities import AgentCapability, LocalWorkspace
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness import AskUser, FileSystem
from pydantic_ai_harness.step_persistence import FileStepStore, StepPersistence
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.plugins import (
    Command,
    LoadedPlugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.runtime.auxiliary_usage import usage_from_messages
from pydantic_ai_pax.runtime.sessions import PersistencePlugin
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from rich.console import Console
from test_runtime import dump, fake_engine, project_dir, scripted_rounds

import ds4py
from ds4py import ThinkMode
from ds4py._native import fake_chat
from ds4py.engine.decode import PlainStep
from ds4py.engine.events import Synced
from ds4py.engine.lifecycle import SessionEvent
from ds4py.errors import EngineError, VisionUnsupported
from ds4py.pax_plugin import DS4Plugin, DS4Settings
from ds4py.runtime import AgentRuntime


def _install_fake_engine(
    monkeypatch: pytest.MonkeyPatch, engine: object, opened: list[tuple[str, dict[str, object]]]
) -> None:
    def open_fake(model: str, **kwargs: object) -> object:
        opened.append((model, kwargs))
        return engine

    monkeypatch.setattr(ds4py, "open", open_fake)


def _session_and_host(
    project: Path,
    settings: DS4Settings,
    tmp_path: Path,
    *,
    interrupt: Callable[[], bool] | None = None,
) -> tuple[Session[None, str], PluginHost[None]]:
    session = Session(
        Agent(),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / "sessions.db"),
        workspace=project,
    )
    host = PluginHost(
        name="ds4",
        console=Console(force_terminal=False, color_system=None),
        settings=settings.model_dump(mode="json"),
        conversation=session,
        workspace=lambda: project,
        interrupt=interrupt or (lambda: False),
    )
    return session, host


def _load_plugin(
    session: Session[None, str], host: PluginHost[None]
) -> tuple[LoadedPlugin[None], AgentRuntime, list[AgentCapability[None]]]:
    """Load ds4 and Pax persistence as the real minimal plugin stack does."""
    loaded = load_plugin(DS4Plugin, host)
    plugin = loaded.plugin
    assert isinstance(plugin, DS4Plugin)
    runtime = plugin.runtime
    session.model = "ds4:current"
    session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
    persistence_host = PluginHost(
        name="persistence",
        console=host.console,
        settings={},
        conversation=session,
        workspace=lambda: host.workspace,
    )
    persistence_capabilities = list(PersistencePlugin.from_host(persistence_host).get_capabilities())
    assert sum(isinstance(item, StepPersistence) for item in loaded.capabilities) == 1
    assert sum(isinstance(item, StepPersistence) for item in persistence_capabilities) == 1
    session.plugins = [*persistence_capabilities, *loaded.capabilities]
    assert sum(isinstance(item, StepPersistence) for item in session.plugins) == 2
    session.on_change = loaded.dispatch
    return loaded, runtime, persistence_capabilities


def _command(loaded: LoadedPlugin[None], name: str) -> Command:
    command = loaded.commands.get(name)
    assert command is not None
    return command


async def _completed_turn(
    loaded: LoadedPlugin[None],
    session: Session[None, str],
    runtime: AgentRuntime,
    text: str,
) -> AgentRunResult[str]:
    await loaded.dispatch(TurnStart(text=text))
    result = await session.prompt(text)
    await loaded.dispatch(TurnEnd(text=text, outcome="completed", result=result))
    assert dump(runtime.messages) == dump(session.messages)
    store = session.step_store
    assert store is not None
    events = await store.list_events(run_id=result.run_id)
    assert [event.kind for event in events if event.kind in {"run_completed", "run_failed"}] == ["run_completed"]
    return result


def test_hosted_capabilities_are_the_stock_list_without_stock_only_items(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pax must not silently gain capabilities that only the stock TUI owns."""
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=scripted_rounds("ok"), think=ThinkMode.LOW)
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    _loaded, runtime, _ = _load_plugin(session, host)
    try:
        stock = [type(item).__name__ for item in runtime.components.components]
        hosted = [type(item).__name__ for item in runtime.components.hosted_components]
        assert set(hosted) <= set(stock)
        assert set(stock) - set(hosted) == {
            "DS4FileSystem",
            "Shell",
            "DS4ShellJobs",
            "Skills",
            "ToolOutputLimits",
            "Instrumentation",
        }
    finally:
        asyncio.run(runtime.close())
        engine.close()


def test_plugin_discards_an_image_submission_from_a_cancelled_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cancelled image turn keeps its submission in Pax, so it must not poison later turns."""
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("before thought</think>before image", "after thought</think>after image"),
        think=ThinkMode.HIGH,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))

        await loaded.dispatch(TurnStart(text="before image"))
        before = await session.prompt("before image")
        await loaded.dispatch(TurnEnd(text="before image", outcome="completed", result=before))
        accepted = list(session.messages)
        accepted_tokens = runtime.model.session.transcript.tokens

        await loaded.dispatch(TurnStart(text="look"))
        with pytest.raises(EngineError):
            await session.prompt("look", images=[BinaryContent(data=b"png", media_type="image/png")])
        # Cancellation has no VisionUnsupported error; Pax keeps the submitted image.
        await loaded.dispatch(TurnEnd(text="look", outcome="cancelled", error=None))

        assert session.messages == accepted
        assert runtime.model.session.transcript.tokens == accepted_tokens

        await loaded.dispatch(TurnStart(text="after image"))
        after = await session.prompt("after image")
        await loaded.dispatch(TurnEnd(text="after image", outcome="completed", result=after))
        assert after.output == "after image"
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_plugin_resets_native_state_when_the_pax_conversation_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Pax /clear or /new must reset native state instead of keeping a stale head."""
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("first thought</think>first answer", "second thought</think>second answer"),
        think=ThinkMode.LOW,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))

        await loaded.dispatch(TurnStart(text="first"))
        first = await session.prompt("first")
        await loaded.dispatch(TurnEnd(text="first", outcome="completed", result=first))
        assert runtime.messages
        previous_id = session.conversation_id

        await session.clear()
        assert session.conversation_id != previous_id
        assert runtime.messages == []

        await loaded.dispatch(TurnStart(text="second"))
        second = await session.prompt("second")
        await loaded.dispatch(TurnEnd(text="second", outcome="completed", result=second))
        assert second.output == "second answer"
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_plugin_routes_pax_lifecycle_reasons_without_resetting_forks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Real Pax title/fork events retain native and extension state; clear/resume still reset it."""
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds(
            "thought</think>first answer", "thought</think>after full", "thought</think>after truncated"
        ),
        think=ThinkMode.LOW,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        identity_hooks: list[str] = []
        monkeypatch.setattr(runtime, "_identity_hooks_configured", True)
        monkeypatch.setattr(runtime, "_before_identity", lambda: identity_hooks.append("before"))
        monkeypatch.setattr(runtime, "_after_identity", lambda: identity_hooks.append("after"))
        state = runtime.model.session.state("extension", lambda: {"retained": True})

        decode_step = PlainStep()
        runtime.model.session.set_decode_step(decode_step)
        empty_id = session.conversation_id
        await session.fork()
        assert session.conversation_id != empty_id
        assert session.messages == []
        assert runtime.messages == []
        assert runtime.model.session.state("extension", dict) is state
        assert runtime.model.session._decode_step is decode_step
        assert identity_hooks == []

        decode_step = PlainStep()
        runtime.model.session.set_decode_step(decode_step)
        await _completed_turn(loaded, session, runtime, "first")
        assert runtime.model.session.state("extension", dict) is state
        assert runtime.model.session._decode_step is decode_step
        assert identity_hooks == []

        full_messages = runtime.messages
        full_tokens = runtime.model.session.transcript.tokens
        decode_step = PlainStep()
        runtime.model.session.set_decode_step(decode_step)
        full_id = session.conversation_id
        await session.fork()
        assert session.conversation_id != full_id
        assert runtime.messages == full_messages
        assert runtime.model.session.transcript.tokens == full_tokens
        assert runtime.model.session.state("extension", dict) is state
        assert runtime.model.session._decode_step is decode_step
        assert identity_hooks == []

        await _completed_turn(loaded, session, runtime, "after full")
        retained = runtime.messages[:2]
        assert len(retained) < len(runtime.messages)
        decode_step = PlainStep()
        runtime.model.session.set_decode_step(decode_step)
        await session.fork(message_count=len(retained))
        assert runtime.messages == retained
        assert runtime.model.session.transcript.tokens == ()
        assert runtime.model.session.state("extension", dict) is state
        assert runtime.model.session._decode_step is decode_step
        assert identity_hooks == []

        await _completed_turn(loaded, session, runtime, "after truncated")
        saved_id = session.conversation_id
        saved_messages = dump(session.messages)
        assert runtime.model.session.transcript.tokens

        await session.clear()
        assert session.messages == []
        assert runtime.model.session.transcript.tokens == ()
        assert runtime.model.session.state("extension", dict) is not state
        assert identity_hooks == ["before", "after"]

        await session.resume(saved_id)
        assert dump(session.messages) == saved_messages
        assert dump(runtime.messages) == saved_messages
        assert runtime.model.session.transcript.tokens
        assert runtime.model.session.state("extension", dict) is not state
        assert identity_hooks == ["before", "after", "before", "after"]
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


@pytest.mark.parametrize("fork_kind", ["full", "truncated"])
def test_plugin_forks_after_an_interrupted_turn_without_losing_native_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fork_kind: str
) -> None:
    """Pax retains an interrupted placeholder that DS4 must normalize before adopting a fork."""
    started = threading.Event()

    def slow_script(_prompt: Sequence[int], generated: Sequence[int]) -> int:
        started.set()
        time.sleep(0.005)
        return ord("a") + 1 if len(generated) < 400 else 0

    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=slow_script)
    _install_fake_engine(monkeypatch, engine, [])
    interrupts = Interrupts(signals=False)
    session, host = _session_and_host(project, settings, tmp_path, interrupt=interrupts.cancel)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        state = runtime.model.session.state("extension", lambda: {"retained": True})
        decode_step = PlainStep()
        runtime.model.session.set_decode_step(decode_step)
        await loaded.dispatch(TurnStart(text="cancel"))

        async def cancel_prompt() -> None:
            await session.prompt("cancel")

        operation = asyncio.create_task(interrupts.run(cancel_prompt()))
        assert await asyncio.to_thread(started.wait, 10)
        assert await _command(loaded, "interrupt").run([]) == "Interruption requested"
        assert not await asyncio.wait_for(operation, timeout=5)
        await loaded.dispatch(TurnEnd(text="cancel", outcome="cancelled", error=asyncio.CancelledError()))
        accepted_messages = runtime.messages
        assert len(accepted_messages) == 1
        assert len(session.messages) == 2
        assert not session.messages[-1].parts
        tokens = runtime.model.session.transcript.tokens
        original_id = session.conversation_id

        if fork_kind == "full":
            await session.fork()
        else:
            await session.fork(message_count=len(runtime.messages))

        assert session.conversation_id != original_id
        assert runtime.session_id == session.conversation_id
        assert runtime.status == "idle"
        assert runtime.messages == accepted_messages
        request = runtime.messages[0]
        assert isinstance(request, ModelRequest)
        assert isinstance(request.parts[0], UserPromptPart)
        assert request.parts[0].content == "cancel"
        assert runtime.model.session.transcript.tokens == tokens
        assert runtime.model.session.state("extension", dict) is state
        assert runtime.model.session._decode_step is decode_step

        second_id = session.conversation_id
        if fork_kind == "full":
            await session.fork()
        else:
            await session.fork(message_count=len(runtime.messages))
        assert session.conversation_id != second_id
        assert runtime.session_id == session.conversation_id
        assert runtime.status == "idle"
        assert runtime.messages == accepted_messages
        assert runtime.model.session.transcript.tokens == tokens
        assert runtime.model.session.state("extension", dict) is state
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


@pytest.mark.parametrize("fork_kind", ["full", "truncated"])
def test_plugin_forks_after_a_failed_turn_and_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fork_kind: str
) -> None:
    """A native failure leaves an errored runtime whose canonical history can still be forked."""
    rounds = 0

    def fail_once(_prompt: Sequence[int], generated: Sequence[int]) -> int:
        nonlocal rounds
        if not generated:
            rounds += 1
        if rounds == 1:
            raise RuntimeError("native failed")
        text = b"after failure"
        return text[len(generated)] + 1 if len(generated) < len(text) else 0

    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=fail_once)
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        state = runtime.model.session.state("extension", lambda: {"retained": True})
        await loaded.dispatch(TurnStart(text="fail"))
        with pytest.raises(RuntimeError, match="native failed") as rejection:
            await session.prompt("fail")
        await loaded.dispatch(TurnEnd(text="fail", outcome="failed", error=rejection.value))

        assert runtime.status == "error"
        accepted_messages = runtime.messages
        assert accepted_messages
        assert dump(accepted_messages) != dump(session.messages)
        tokens = runtime.model.session.transcript.tokens
        original_id = session.conversation_id
        if fork_kind == "full":
            await session.fork()
        else:
            await session.fork(message_count=len(accepted_messages))

        assert session.conversation_id != original_id
        assert runtime.session_id == session.conversation_id
        assert runtime.status == "idle"
        assert runtime.messages == accepted_messages
        assert runtime.model.session.transcript.tokens == tokens
        assert runtime.model.session.state("extension", dict) is state

        second_id = session.conversation_id
        if fork_kind == "full":
            await session.fork()
        else:
            await session.fork(message_count=len(runtime.messages))
        assert session.conversation_id != second_id
        assert runtime.session_id == session.conversation_id
        assert runtime.status == "idle"
        assert runtime.messages == accepted_messages
        assert runtime.model.session.transcript.tokens == tokens
        assert runtime.model.session.state("extension", dict) is state
        recovered = await _completed_turn(loaded, session, runtime, "after")
        assert recovered.output == "after failure"
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_plugin_surfaces_a_failed_image_repair_after_ending_the_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed Pax write must end the turn and surface the error, not keep a poisoned head silently."""
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("before thought</think>before image", "after thought</think>after image"),
        think=ThinkMode.HIGH,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))

        await loaded.dispatch(TurnStart(text="before image"))
        before = await session.prompt("before image")
        await loaded.dispatch(TurnEnd(text="before image", outcome="completed", result=before))

        await loaded.dispatch(TurnStart(text="look"))
        with pytest.raises(VisionUnsupported) as rejection:
            await session.prompt("look", images=[BinaryContent(data=b"png", media_type="image/png")])
        original = session.commit_messages

        async def failing_commit(messages: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(session, "commit_messages", failing_commit)
        with pytest.raises(OSError, match="disk full"):
            await loaded.dispatch(TurnEnd(text="look", outcome="failed", error=rejection.value))
        monkeypatch.setattr(session, "commit_messages", original)

        # The surfaced error told the user the head is still poisoned; admission
        # succeeded (no "another run is active"), and the next repair clears it.
        await loaded.dispatch(TurnStart(text="after image"))
        with pytest.raises(VisionUnsupported) as still_broken:
            await session.prompt("after image")
        await loaded.dispatch(TurnEnd(text="after image", outcome="failed", error=still_broken.value))

        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_completes_a_real_pax_turn_with_one_recorder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The installed plugin must compose and persist without spike-only runtime injection."""
    project = project_dir(tmp_path)
    library = tmp_path / "libds4.so"
    settings = DS4Settings(
        model="custom.gguf",
        ctx=32_000,
        tokens=1234,
        backend="cpu",
        think=int(ThinkMode.LOW),
        seed=7,
        threads=3,
        lib=library,
        temperature=0.2,
        top_k=4,
        top_p=0.8,
        min_p=0.1,
        tool_profile="native",
        read_only=True,
        interactive=True,
        system="persistent rules",
        store_root=tmp_path / "native",
        request_limit=9,
    )
    engine = fake_engine(script=scripted_rounds("plugin thought</think>plugin answer"), think=ThinkMode.LOW)
    opened: list[tuple[str, dict[str, object]]] = []
    _install_fake_engine(monkeypatch, engine, opened)
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        assert opened == [
            (
                "custom.gguf",
                {"ctx": 32_000, "backend": "cpu", "think": int(ThinkMode.LOW), "seed": 7, "threads": 3, "lib": library},
            )
        ]
        assert runtime.model.max_tokens == 1234
        assert runtime.model.sampling.temperature == 0.2
        assert runtime.model.sampling.top_k == 4
        assert runtime.model.sampling.top_p == 0.8
        assert runtime.model.sampling.min_p == 0.1
        assert runtime.store.root == settings.store_root
        assert runtime.components.instructions == "persistent rules"
        assert runtime._request_limit == 9
        workspace = next(item for item in loaded.capabilities if isinstance(item, LocalWorkspace))
        assert workspace.read_only is True
        assert any(isinstance(item, AskUser) for item in runtime.components.components)
        assert {command.name for command in loaded.commands} == {"compact", "context", "engine", "interrupt"}

        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        await loaded.dispatch(TurnStart(text="hello"))
        result = await session.prompt("hello")
        await loaded.dispatch(TurnEnd(text="hello", outcome="completed", result=result))

        assert result.output == "plugin answer"
        assert runtime.status == "success"
        assert dump(runtime.messages) == dump(session.messages)
        [segment] = loaded.status_segments
        assert segment() == f"ds4 ctx {runtime.model.session.ctx_used}/{runtime.context_size}"
        context = await _command(loaded, "context").run([])
        assert f"Context: {runtime.model.session.ctx_used}/{runtime.context_size} tokens" in context
        assert "Summary reserve:" not in context
        assert "Last compaction: none" in context
        usage, _ = usage_from_messages(session.messages)
        assert usage.requests == result.usage.requests == 1
        assert usage.input_tokens == result.usage.input_tokens
        assert usage.output_tokens == result.usage.output_tokens
        engine_status = await _command(loaded, "engine").run([])
        assert "Engine status: success" in engine_status
        assert "Backend: cpu" in engine_status
        assert "Model: " in engine_status
        assert "f.gguf" in engine_status
        assert loaded.commands.get("interrupt") is None
        store = session.step_store
        assert store is not None
        events = await store.list_events(run_id=result.run_id)
        terminal = [event.kind for event in events if event.kind in {"run_completed", "run_failed"}]
        assert terminal == ["run_completed"]
        snapshot = await store.latest_snapshot(run_id=result.run_id)
        assert snapshot is not None
        assert snapshot.state == "complete"
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Real Pax operations retain one native/history owner across the packaged lifecycle."""
    project = project_dir(tmp_path)
    monkeypatch.chdir(project)
    settings = DS4Settings(store_root=tmp_path / "native", ctx=8192, interactive=False)
    real_open = ds4py.open
    engine = fake_engine(
        script=scripted_rounds(
            "stream thought</think>stream answer",
            "tool thought</think><tool_call><function=write_file><parameter=path>note.txt</parameter>"
            "<parameter=content>pax tool</parameter></function></tool_call>",
            "tool thought</think><tool_call><function=read_file><parameter=path>note.txt</parameter>"
            "</function></tool_call>",
            "tool thought</think>tool complete",
            "thought</think>new answer",
            "thought</think>clear answer",
            "thought</think>rewind candidate",
            "thought</think>rewound answer",
            "thought</think>resumed answer",
            "thought</think>forked answer",
        ),
        think=ThinkMode.HIGH,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        session.plugins = [*session.plugins, FileSystem()]
        native_events: list[SessionEvent] = []
        runtime.model.session.on_event(native_events.append)
        text_deltas: list[str] = []
        thinking_deltas: list[str] = []
        text_delta_events = 0
        thinking_delta_events = 0
        streaming_context: list[tuple[str, int]] = []
        [segment] = loaded.status_segments

        async def collect(event: object) -> None:
            nonlocal text_delta_events, thinking_delta_events
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                text_deltas.append(event.part.content)
            elif isinstance(event, PartStartEvent) and isinstance(event.part, ThinkingPart):
                thinking_deltas.append(event.part.content)
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                text_delta_events += 1
                text_deltas.append(event.delta.content_delta)
            elif (
                isinstance(event, PartDeltaEvent)
                and isinstance(event.delta, ThinkingPartDelta)
                and event.delta.content_delta is not None
            ):
                thinking_delta_events += 1
                thinking_deltas.append(event.delta.content_delta)
            if text_deltas:
                streaming_context.append((str(segment()), len(runtime.model.session.transcript)))

        def last_plan_kind() -> str:
            for event in reversed(native_events):
                if event.kind == "Synced":
                    synced = event.payload["event"]
                    assert isinstance(synced, Synced)
                    return synced.plan.kind
            raise AssertionError("native sync plan missing")

        session.on_stream_event = collect
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))

        streamed = await _completed_turn(loaded, session, runtime, "stream")
        assert streamed.output == "stream answer"
        assert text_delta_events > 0
        assert thinking_delta_events > 0
        assert "".join(text_deltas) == "stream answer"
        assert "".join(thinking_deltas) == "stream thought"
        assert streaming_context
        assert all(status == f"ds4 ctx {used}/{runtime.context_size}" for status, used in streaming_context)

        tools = await _completed_turn(loaded, session, runtime, "tools")
        assert tools.output == "tool complete"
        assert (project / "note.txt").read_text() == "pax tool"
        returns = [
            part for message in tools.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)
        ]
        assert any(part.tool_name == "read_file" and "pax tool" in str(part.content) for part in returns)

        # /new and /clear are aliases of this real Session.clear boundary.
        await session.clear()
        assert session.messages == []
        assert len(runtime.model.session.transcript.tokens) == 0
        assert (await _completed_turn(loaded, session, runtime, "new")).output == "new answer"
        await session.clear()
        assert session.messages == []
        assert len(runtime.model.session.transcript.tokens) == 0
        assert (await _completed_turn(loaded, session, runtime, "clear")).output == "clear answer"

        before_rewind = list(session.messages)
        assert (await _completed_turn(loaded, session, runtime, "discard")).output == "rewind candidate"
        await session.commit_messages(before_rewind)
        assert (await _completed_turn(loaded, session, runtime, "rewound")).output == "rewound answer"
        transcript_text = b"".join(
            b"</s>" if token == 0 else fake_chat.special_token_text(token) or bytes([token - 1])
            for token in runtime.model.session.transcript.tokens
        )
        assert b"rewind candidate" not in transcript_text
        assert b"rewound answer" in transcript_text
        expected_resume = dump(session.messages)

        resumed_id = session.conversation_id
        await session.clear()
        await session.resume(resumed_id)
        assert dump(session.messages) == expected_resume
        assert len(runtime.model.session.transcript.tokens) > 0
        assert segment() == f"ds4 ctx {len(runtime.model.session.transcript)}/{runtime.context_size}"
        resumed_context = await _command(loaded, "context").run([])
        assert f"Context: {len(runtime.model.session.transcript)}/{runtime.context_size} tokens" in resumed_context
        assert (await _completed_turn(loaded, session, runtime, "resumed")).output == "resumed answer"
        assert last_plan_kind() == "extend"

        before_fork = dump(session.messages)
        forked_id = (await session.fork()).id
        assert forked_id != resumed_id
        assert dump(session.messages) == before_fork
        assert (await _completed_turn(loaded, session, runtime, "forked")).output == "forked answer"

        # Closing the plugin and loading a new native engine models a fresh process.
        await loaded.dispatch(SessionEnd(reason="restart"))
        monkeypatch.setattr(ds4py, "open", real_open)
        fresh_engine = fake_engine(script=scripted_rounds("thought</think>fresh answer"), think=ThinkMode.HIGH)
        _install_fake_engine(monkeypatch, fresh_engine, [])
        fresh_session, fresh_host = _session_and_host(project, settings, tmp_path)
        fresh_loaded, fresh_runtime, _ = _load_plugin(fresh_session, fresh_host)
        runtimes.append(fresh_runtime)
        fresh_events: list[SessionEvent] = []
        fresh_runtime.model.session.on_event(fresh_events.append)
        await fresh_loaded.dispatch(SessionStart(agent=fresh_runtime.components.agent))
        await fresh_session.resume(forked_id)
        assert dump(fresh_session.messages) == dump(fresh_runtime.messages)
        assert len(fresh_runtime.model.session.transcript.tokens) > 0
        [fresh_segment] = fresh_loaded.status_segments
        assert fresh_segment() == (
            f"ds4 ctx {len(fresh_runtime.model.session.transcript)}/{fresh_runtime.context_size}"
        )
        assert (await _completed_turn(fresh_loaded, fresh_session, fresh_runtime, "fresh")).output == "fresh answer"
        fresh_synced = [event.payload["event"] for event in fresh_events if event.kind == "Synced"]
        fresh_plans = [event.plan.kind for event in fresh_synced if isinstance(event, Synced)]
        assert len(fresh_plans) == len(fresh_synced)
        assert fresh_plans[-1] == "extend"
        await fresh_loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_context_command_does_not_wait_for_active_native_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mid-turn status must leave Pax's event loop free to render and handle Escape."""
    started = threading.Event()

    def slow_script(_prompt: Sequence[int], generated: Sequence[int]) -> int:
        started.set()
        time.sleep(0.005)
        return ord("a") + 1 if len(generated) < 400 else 0

    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=slow_script)
    _install_fake_engine(monkeypatch, engine, [])
    interrupts = Interrupts(signals=False)
    session, host = _session_and_host(project, settings, tmp_path, interrupt=interrupts.cancel)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        await loaded.dispatch(TurnStart(text="context"))

        async def prompt() -> None:
            await session.prompt("context")

        operation = asyncio.create_task(interrupts.run(prompt()))
        assert await asyncio.to_thread(started.wait, 10)

        before = time.monotonic()
        report = await _command(loaded, "context").run([])
        elapsed = time.monotonic() - before
        assert elapsed < 0.5, f"/context blocked the Pax event loop for {elapsed:.3f}s"
        assert "Context:" in report
        assert "Summary reserve:" not in report

        assert await _command(loaded, "interrupt").run([]) == "Interruption requested"
        assert not await asyncio.wait_for(operation, timeout=5)
        await loaded.dispatch(TurnEnd(text="context", outcome="cancelled", error=asyncio.CancelledError()))
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_compact_command_keeps_host_and_native_histories_coherent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("first answer", "recent answer", "durable state", "continued"),
        think=ThinkMode.NONE,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        compact = _command(loaded, "compact")
        assert compact.live and not compact.during_turn and not compact.args_during_turn
        assert await compact.run([]) == "Nothing to compact"
        assert len(runtime.model.session.transcript.tokens) == 0
        await _completed_turn(loaded, session, runtime, "x" * 14000)
        await _completed_turn(loaded, session, runtime, "recent")
        syncs: list[SessionEvent] = []
        runtime.model.session.on_event(syncs.append, kinds={"Synced"})

        original_tokens = runtime.model.session.transcript.tokens
        assert await compact.run([]) == "Compacted 2 messages; kept 2 (13 generated tokens)"
        assert dump(runtime.messages) == dump(session.messages)
        compacted_tokens = runtime.model.session.transcript.tokens
        assert len(compacted_tokens) < len(original_tokens)
        record = runtime.store.read_record(runtime.store.session_dir(session.conversation_id) / "save.json")
        assert record.tokens == len(compacted_tokens)
        snapshots = FileStepStore(runtime.store.session_dir(session.conversation_id) / "steps")
        snapshot = await snapshots.latest_snapshot(run_id=record.run_id)
        assert snapshot is not None
        assert dump(snapshot.messages) == dump(session.messages)
        context = await _command(loaded, "context").run([])
        assert f"Context: {len(compacted_tokens)}/{runtime.context_size} tokens" in context
        assert (
            f"Last compaction: compacted {len(original_tokens)} → {len(compacted_tokens)} tokens, 13 generated"
            in context
        )
        assert len(syncs) == 2
        replacement = syncs[0].payload["event"]
        assert isinstance(replacement, Synced)
        assert replacement.plan.reused + replacement.plan.to_prefill == len(compacted_tokens)
        assert replacement.prefilled == replacement.plan.to_prefill
        save_sync = syncs[1].payload["event"]
        assert isinstance(save_sync, Synced)
        assert save_sync.plan.kind == "extend"
        assert save_sync.plan.reused == len(compacted_tokens)
        assert save_sync.plan.to_prefill == save_sync.prefilled == 0
        with pytest.raises(ValueError, match="Usage: /compact"):
            await compact.run(["unexpected"])

        continued = await _completed_turn(loaded, session, runtime, "continue")
        assert continued.output == "continued"
        assert runtime.model.session.transcript.tokens[: len(compacted_tokens)] == compacted_tokens
        continuations = [event.payload["event"] for event in syncs[2:]]
        assert all(isinstance(event, Synced) for event in continuations)
        assert continuations
        assert all(event.plan.kind == "extend" for event in continuations)
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_compact_commit_failure_forces_fresh_render(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("first answer", "recent answer", "durable state", "continued"),
        think=ThinkMode.NONE,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        await _completed_turn(loaded, session, runtime, "x" * 14000)
        await _completed_turn(loaded, session, runtime, "recent")
        accepted = dump(session.messages)
        original_tokens = len(runtime.model.session.transcript.tokens)

        async def reject_commit(messages: list[object]) -> None:
            raise RuntimeError("Pax commit failed")

        monkeypatch.setattr(session, "commit_messages", reject_commit)
        with pytest.raises(RuntimeError, match="Pax commit failed"):
            await _command(loaded, "compact").run([])
        assert dump(session.messages) == accepted
        assert dump(runtime.messages) == accepted
        assert len(runtime.model.session.transcript.tokens) == 0

        syncs: list[SessionEvent] = []
        runtime.model.session.on_event(syncs.append, kinds={"Synced"})
        continued = await _completed_turn(loaded, session, runtime, "continue")
        assert continued.output == "continued"
        first = syncs[0].payload["event"]
        assert isinstance(first, Synced)
        assert first.plan.reused + first.plan.to_prefill > original_tokens
        assert first.plan.to_prefill > 0
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_cancelled_compact_readopts_the_unchanged_pax_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Escape at the native-replacement boundary must not leave two live history heads."""
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("first answer", "recent answer", "durable state", "continued"),
        think=ThinkMode.NONE,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        await _completed_turn(loaded, session, runtime, "x" * 14000)
        await _completed_turn(loaded, session, runtime, "recent")
        accepted = dump(session.messages)
        original_tokens = len(runtime.model.session.transcript.tokens)
        real_compact = runtime.compact

        async def cancel_after_native_replacement() -> object:
            result = await real_compact()
            current = asyncio.current_task()
            assert current is not None
            current.cancel()
            await asyncio.sleep(0)
            return result

        monkeypatch.setattr(runtime, "compact", cancel_after_native_replacement)
        command = asyncio.create_task(_command(loaded, "compact").run([]))
        with pytest.raises(asyncio.CancelledError):
            await command
        assert dump(session.messages) == accepted
        assert dump(runtime.messages) == accepted
        assert len(runtime.model.session.transcript.tokens) == 0

        syncs: list[SessionEvent] = []
        runtime.model.session.on_event(syncs.append, kinds={"Synced"})
        continued = await _completed_turn(loaded, session, runtime, "continue")
        assert continued.output == "continued"
        first = syncs[0].payload["event"]
        assert isinstance(first, Synced)
        assert first.plan.reused + first.plan.to_prefill > original_tokens
        assert first.plan.to_prefill > 0
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_compact_save_failure_keeps_committed_history_usable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("first answer", "recent answer", "durable state", "continued"),
        think=ThinkMode.NONE,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        await _completed_turn(loaded, session, runtime, "x" * 14000)
        await _completed_turn(loaded, session, runtime, "recent")

        async def reject_save() -> object:
            raise RuntimeError("native save failed")

        real_save = runtime.save
        monkeypatch.setattr(runtime, "save", reject_save)
        with pytest.raises(RuntimeError, match="native save failed"):
            await _command(loaded, "compact").run([])
        assert dump(runtime.messages) == dump(session.messages)
        monkeypatch.setattr(runtime, "save", real_save)

        continued = await _completed_turn(loaded, session, runtime, "continue")
        assert continued.output == "continued"
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_packaged_plugin_cancellation_reconciles_one_terminal_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cancelling the real Pax outer task interrupts native work and finalizes both owners once."""
    started = threading.Event()
    rounds = 0

    def slow_script(_prompt: Sequence[int], generated: Sequence[int]) -> int:
        nonlocal rounds
        if not generated:
            rounds += 1
        if rounds > 1:
            text = b"after cancel"
            return text[len(generated)] + 1 if len(generated) < len(text) else 0
        started.set()
        time.sleep(0.005)
        return ord("a") + 1 if len(generated) < 400 else 0

    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=slow_script)
    _install_fake_engine(monkeypatch, engine, [])
    interrupts = Interrupts(signals=False)
    session, host = _session_and_host(project, settings, tmp_path, interrupt=interrupts.cancel)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        await loaded.dispatch(TurnStart(text="cancel"))

        async def cancel_prompt() -> None:
            await session.prompt("cancel")

        operation = asyncio.create_task(interrupts.run(cancel_prompt()))
        assert await asyncio.to_thread(started.wait, 10)
        with pytest.raises(EngineError, match="a run is already active"):
            await _command(loaded, "compact").run([])
        interrupt = _command(loaded, "interrupt")
        assert interrupt.available()
        assert await interrupt.run([]) == "Interruption requested"
        assert not await asyncio.wait_for(operation, timeout=5)
        await loaded.dispatch(TurnEnd(text="cancel", outcome="cancelled", error=asyncio.CancelledError()))

        assert runtime.status == "interrupted"
        assert not runtime.model.session._worker.cancel_event.is_set()
        engine_status = await _command(loaded, "engine").run([])
        assert "Last error:" not in engine_status
        store = session.step_store
        assert store is not None
        runs = await store.list_runs()
        assert len(runs) == 1
        events = await store.list_events(run_id=runs[0].run_id)
        assert [event.kind for event in events if event.kind in {"run_completed", "run_failed"}] == ["run_failed"]
        snapshot = await store.latest_snapshot(run_id=runs[0].run_id, include_interrupted=True)
        assert snapshot is not None
        assert snapshot.state == "interrupted"

        recovered = await _completed_turn(loaded, session, runtime, "after")
        assert recovered.output == "after cancel"
        assert not interrupt.available()
        assert dump(runtime.messages) == dump(session.messages)
        recovered_events = await store.list_events(run_id=recovered.run_id)
        assert [event.kind for event in recovered_events if event.kind in {"run_completed", "run_failed"}] == [
            "run_completed"
        ]
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_plugin_discards_only_the_rejected_image_submission(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A vision refusal must not poison the persistent Pax head or the next text turn."""
    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(
        script=scripted_rounds("before thought</think>before image", "after thought</think>after image"),
        think=ThinkMode.HIGH,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        assert not any(isinstance(item, AskUser) for item in runtime.components.components)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))

        await loaded.dispatch(TurnStart(text="before image"))
        before = await session.prompt("before image")
        await loaded.dispatch(TurnEnd(text="before image", outcome="completed", result=before))
        accepted = list(session.messages)
        accepted_tokens = runtime.model.session.transcript.tokens

        await loaded.dispatch(TurnStart(text="look"))
        with pytest.raises(EngineError) as rejection:
            await session.prompt("look", images=[BinaryContent(data=b"png", media_type="image/png")])
        assert str(rejection.value) == "image input requires M5 vision support"
        # A backend may add its own wording; rejection repair must use the error type.
        rejection.value.args = ("vision backend rejected the image",)
        await loaded.dispatch(TurnEnd(text="look", outcome="failed", error=rejection.value))

        assert session.messages == accepted
        assert runtime.model.session.transcript.tokens == accepted_tokens
        engine_status = await _command(loaded, "engine").run([])
        assert "Engine status: error" in engine_status
        assert "Last error: vision backend rejected the image" in engine_status

        await session.clear()
        engine_status = await _command(loaded, "engine").run([])
        assert "Last error:" not in engine_status

        await loaded.dispatch(TurnStart(text="after image"))
        after = await session.prompt("after image")
        await loaded.dispatch(TurnEnd(text="after image", outcome="completed", result=after))
        assert after.output == "after image"
        engine_status = await _command(loaded, "engine").run([])
        assert "Engine status: success" in engine_status
        assert "Last error:" not in engine_status
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()
