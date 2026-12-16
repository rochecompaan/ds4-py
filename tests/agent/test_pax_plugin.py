"""The packaged ds4 plugin drives a real Pax session through AgentRuntime."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import AgentCapability, LocalWorkspace
from pydantic_ai.messages import BinaryContent
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.step_persistence import StepPersistence
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.plugins import LoadedPlugin, PluginHost, SessionEnd, SessionStart, TurnEnd, TurnStart, load_plugin
from pydantic_ai_pax.runtime.sessions import PersistencePlugin
from rich.console import Console
from test_runtime import dump, fake_engine, project_dir, scripted_rounds

import ds4py
from ds4py import ThinkMode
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
    project: Path, settings: DS4Settings, tmp_path: Path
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

        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        await loaded.dispatch(TurnStart(text="hello"))
        result = await session.prompt("hello")
        await loaded.dispatch(TurnEnd(text="hello", outcome="completed", result=result))

        assert result.output == "plugin answer"
        assert runtime.status == "success"
        assert dump(runtime.messages) == dump(session.messages)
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
