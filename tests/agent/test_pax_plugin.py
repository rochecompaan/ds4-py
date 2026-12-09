"""The packaged ds4 plugin drives a real Pax session through AgentRuntime."""

import asyncio
from pathlib import Path

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai_harness.step_persistence import StepPersistence
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.plugins import PluginHost, SessionEnd, SessionStart, TurnEnd, TurnStart, load_plugin
from rich.console import Console
from test_runtime import dump, fake_engine, make_model, project_dir, scripted_rounds

from ds4py import ThinkMode
from ds4py.errors import EngineError
from ds4py.pax_plugin import DS4Settings
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore


def test_packaged_plugin_completes_a_real_pax_turn_with_one_recorder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The installed plugin must preserve the hosted lifecycle without spike-only runtime injection."""
    from ds4py.pax_plugin import DS4Plugin

    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native")
    engine = fake_engine(script=scripted_rounds("plugin thought</think>plugin answer"), think=ThinkMode.HIGH)
    runtime = AgentRuntime(make_model(engine), project, store=SessionStore(settings.store_root))

    def open_fake(actual_settings: DS4Settings, actual_project: Path) -> tuple[AgentRuntime, object]:
        assert actual_settings == settings
        assert actual_project == project
        return runtime, engine.close

    monkeypatch.setattr("ds4py.pax_plugin._open_runtime", open_fake, raising=False)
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

    async def scenario() -> None:
        loaded = load_plugin(DS4Plugin, host)
        session.model = "ds4:current"
        session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
        session.plugins = loaded.capabilities
        session.on_change = loaded.dispatch
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        assert sum(isinstance(item, StepPersistence) for item in loaded.capabilities) == 1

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
        asyncio.run(runtime.close())
        engine.close()


def test_plugin_discards_only_the_rejected_image_submission(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A vision refusal must not poison the persistent Pax head or the next text turn."""
    from ds4py.pax_plugin import DS4Plugin

    project = project_dir(tmp_path)
    settings = DS4Settings(store_root=tmp_path / "native")
    engine = fake_engine(
        script=scripted_rounds("before thought</think>before image", "after thought</think>after image"),
        think=ThinkMode.HIGH,
    )
    runtime = AgentRuntime(make_model(engine), project, store=SessionStore(settings.store_root))
    monkeypatch.setattr(
        "ds4py.pax_plugin._open_runtime",
        lambda actual_settings, actual_project: (runtime, engine.close),
        raising=False,
    )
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

    async def scenario() -> None:
        loaded = load_plugin(DS4Plugin, host)
        session.model = "ds4:current"
        session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
        session.plugins = loaded.capabilities
        session.on_change = loaded.dispatch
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
        asyncio.run(runtime.close())
        engine.close()
