"""Run the issue-48 full-plugin probe headlessly with ds4's fake native engine.

Run from the repository root:
    uv run --frozen --extra agent python spikes/issue-48-pax-0.79/run_plugin.py
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent, PartDeltaEvent, ThinkingPartDelta, UserPromptPart
from pydantic_ai_harness.step_persistence import StepPersistence
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.plugins import (
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
    TurnOutcome,
    TurnStart,
    load_plugin,
)
from pydantic_ai_pax.runtime.forks import Forks
from rich.console import Console

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/agent"), str(ROOT / "tests/engine"), str(Path(__file__).parent)]

from plugin import DS4Plugin
from test_runtime import (  # ty: ignore[unresolved-import] - The probe adds its test-helper paths above.
    BlockingModel,
    fake_engine,
    project_dir,
    scripted_rounds,
)

from ds4py import ThinkMode
from ds4py.engine.sampling import SamplingPolicy
from ds4py.errors import EngineError
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai import AgentRunResult
    from pydantic_ai.messages import ModelMessage
    from pydantic_ai_pax.plugins import LoadedPlugin


def make_runtime(project: Path, store: SessionStore, *texts: str) -> tuple[AgentRuntime, BlockingModel]:
    script = texts or (
        "first thought</think>first answer",
        "second thought</think>second answer",
        "resumed thought</think>resumed answer",
    )
    engine = fake_engine(script=scripted_rounds(*script), payload_support=True, think=ThinkMode.HIGH)
    model = BlockingModel(engine.session(), sampling=SamplingPolicy(seed=1))
    model.entered = asyncio.Event()
    model.release = asyncio.Event()
    model.release.set()
    return AgentRuntime(model, project, store=store), model


def native_saves(store: SessionStore, session_id: str) -> list[str]:
    return sorted(path.name for path in store.session_dir(session_id).glob("*.save-*"))


def has_unsupported_image_input(messages: Sequence[ModelMessage]) -> bool:
    return any(
        isinstance(part, UserPromptPart) and not isinstance(part.content, str)
        for message in messages
        for part in message.parts
    )


async def start_plugin(runtime: AgentRuntime, session: Session[None, str], project: Path) -> LoadedPlugin[None]:
    DS4Plugin.runtime_override = runtime
    host = PluginHost(
        name="ds4-issue-48",
        console=Console(force_terminal=False, color_system=None),
        settings={},
        conversation=session,
        workspace=lambda: project,
    )
    loaded = load_plugin(DS4Plugin, host)
    session.model = "ds4:current"
    session.resolve_model = lambda name: runtime.model if name == "ds4:current" else name
    session.plugins = loaded.capabilities
    session.on_change = loaded.dispatch
    await loaded.dispatch(SessionStart(agent=runtime.components.agent))
    return loaded


async def start_turn(loaded: LoadedPlugin[None], text: str) -> None:
    await loaded.dispatch(TurnStart(text=text))


async def finish_turn(
    loaded: LoadedPlugin[None], text: str, result: AgentRunResult[str] | None, outcome: TurnOutcome = "completed"
) -> None:
    await loaded.dispatch(TurnEnd(text=text, outcome=outcome, result=result))


async def fail_turn(loaded: LoadedPlugin[None], text: str, error: BaseException) -> None:
    await loaded.dispatch(TurnEnd(text=text, outcome="failed", error=error))


async def probe_rejected_image(root: Path) -> None:
    root.mkdir(parents=True)
    project = project_dir(root)
    store = SessionStore(root / "ds4-home")
    conversations = SqliteSessionStore(database=root / "sessions.db")
    runtime, _ = make_runtime(project, store, "before thought</think>before image", "after thought</think>after image")
    session = Session(Agent(), deps=None, conversations=conversations, workspace=project)
    loaded = await start_plugin(runtime, session, project)
    try:
        await start_turn(loaded, "before image")
        before = await session.prompt("before image")
        await finish_turn(loaded, "before image", before)
        accepted = session.messages
        accepted_tokens = runtime.model.session.transcript.tokens
        accepted_saves = native_saves(store, session.conversation_id)

        image = BinaryContent(data=b"png", media_type="image/png")
        rejection: EngineError | None = None
        await start_turn(loaded, "look")
        try:
            await session.prompt("look", images=[image])
        except EngineError as error:
            rejection = error
            await fail_turn(loaded, "look", error)
            print(f"visible image refusal: {error}")
        else:
            raise AssertionError("image submission unexpectedly succeeded")
        assert rejection is not None
        assert str(rejection) == "image input requires M5 vision support"
        assert runtime.model.session.transcript.tokens == accepted_tokens
        assert native_saves(store, session.conversation_id) == accepted_saves

        await start_turn(loaded, "after image")
        try:
            after = await session.prompt("after image")
        except EngineError as error:
            await fail_turn(loaded, "after image", error)
            raise AssertionError("text after a rejected image failed") from error
        await finish_turn(loaded, "after image", after)
        assert after.output == "after image"
        assert session.messages[: len(accepted)] == accepted
        assert not has_unsupported_image_input(session.messages)
        resumed_id = session.conversation_id
    finally:
        await loaded.dispatch(SessionEnd(reason="exit"))
        runtime.model.session.engine.close()

    restored, _ = make_runtime(project, store, "resume thought</think>after resume")
    resumed = Session(Agent(), deps=None, conversations=conversations, workspace=project)
    await resumed.resume(resumed_id, record=False)
    restored_loaded = await start_plugin(restored, resumed, project)
    try:
        assert not has_unsupported_image_input(resumed.messages)
        await start_turn(restored_loaded, "after resume")
        continued = await resumed.prompt("after resume")
        await finish_turn(restored_loaded, "after resume", continued)
        assert continued.output == "after resume"
    finally:
        await restored_loaded.dispatch(SessionEnd(reason="exit"))
        restored.model.session.engine.close()
    print("rejected image: removed from persistent host head; later text and fresh resume passed")


async def main() -> None:
    root = Path("/tmp/ds4-issue-48-plugin")
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    project = project_dir(root)
    print("building runtime and plugin", flush=True)
    store = SessionStore(root / "ds4-home")
    conversations = SqliteSessionStore(database=root / "sessions.db")

    deltas: list[PartDeltaEvent] = []

    async def on_stream_event(event: object) -> None:
        if isinstance(event, PartDeltaEvent):
            deltas.append(event)

    runtime, model = make_runtime(project, store)
    session = Session(
        Agent(),
        deps=None,
        conversations=conversations,
        workspace=project,
        on_stream_event=on_stream_event,
    )
    loaded = await start_plugin(runtime, session, project)
    print("plugin started", flush=True)
    assert sum(isinstance(item, StepPersistence) for item in loaded.capabilities) == 1

    print("starting first prompt", flush=True)
    await start_turn(loaded, "first prompt")
    first = await session.prompt("first prompt")
    print("first prompt returned; saving native state", flush=True)
    await finish_turn(loaded, "first prompt", first)
    first_id = session.conversation_id
    assert first.output == "first answer"
    assert deltas, "Pax did not expose ds4 streaming deltas"
    assert any(isinstance(event.delta, ThinkingPartDelta) for event in deltas), "Pax dropped thinking deltas"
    assert runtime.session_id == first_id
    assert runtime.status == "success"
    assert session.step_store is not None
    snapshot = await session.step_store.latest_snapshot(run_id=first.run_id)
    assert snapshot is not None
    assert snapshot.state == "complete"
    saved_tokens = runtime.model.session.transcript.tokens
    store.find(first_id)
    print(f"first turn: output={first.output!r}, deltas={len(deltas)}, run={first.run_id}")

    parent_saves = native_saves(store, first_id)

    async def spawn_child(model: str | None, history: Sequence[ModelMessage]) -> Session[None, str]:
        child = Session(
            Agent(),
            deps=None,
            conversations=conversations,
            workspace=project,
            message_history=history,
        )
        child.model = model or "ds4:current"
        child.resolve_model = session.resolve_model
        child.plugins = loaded.capabilities
        return child

    forks = Forks(
        console=Console(force_terminal=False, color_system=None),
        history=lambda: session.messages,
        spawn=spawn_child,
        fire=loaded.dispatch,
    )
    await forks.start("background fork")
    [background] = forks.records
    await asyncio.wait_for(background.task, timeout=10)
    assert background.status == "failed", "background fork ran against the parent's adopted native identity"
    assert native_saves(store, first_id) == parent_saves, "rejected background fork replaced the parent native save"
    assert runtime.session_id == first_id
    print("background /fork PROMPT: rejected before native dispatch; parent save unchanged")

    await session.clear()
    assert session.conversation_id != first_id
    assert runtime.session_id == session.conversation_id
    assert runtime.messages == []
    assert runtime.model.session.transcript.tokens == ()
    print("/new: native identity and transcript reset")

    await start_turn(loaded, "second prompt")
    second = await session.prompt("second prompt")
    await finish_turn(loaded, "second prompt", second)
    assert second.output == "second answer"
    second_id = session.conversation_id
    second_tokens = runtime.model.session.transcript.tokens

    await session.fork(message_count=1)
    assert session.conversation_id != second_id
    assert len(session.messages) == 1
    assert runtime.session_id == session.conversation_id
    assert runtime.messages == session.messages
    assert runtime.model.session.transcript.tokens == ()
    print("rewind-style truncated fork: reset native state for a full render")

    await session.resume(second_id)
    assert runtime.model.session.transcript.tokens == second_tokens
    await session.fork()
    assert session.conversation_id != second_id
    assert runtime.session_id == session.conversation_id
    assert runtime.messages == session.messages
    assert runtime.model.session.transcript.tokens == ()
    print("foreground fork: copied host history and reset native state for a full render")

    await session.resume(first_id)
    assert runtime.session_id == first_id
    assert runtime.messages == session.messages
    assert runtime.model.session.transcript.tokens == saved_tokens
    print("/resume: exact saved messages and native tokens restored")

    model.entered = asyncio.Event()
    model.release = asyncio.Event()

    async def interrupted_turn() -> None:
        await start_turn(loaded, "interrupt this")
        try:
            await session.prompt("interrupt this")
        except asyncio.CancelledError:
            await finish_turn(loaded, "interrupt this", None, outcome="cancelled")
            raise

    pending = asyncio.create_task(interrupted_turn())
    await asyncio.wait_for(model.entered.wait(), timeout=10)
    runtime.cancel()
    try:
        await asyncio.wait_for(pending, timeout=2)
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("runtime.cancel did not finish Pax's outer prompt")
    assert runtime.status == "interrupted"
    print("cancellation: outer Pax prompt finished with interrupted runtime status")

    await loaded.dispatch(SessionEnd(reason="exit"))
    runtime.model.session.engine.close()

    restored, _ = make_runtime(project, store, "resumed thought</think>resumed answer")
    resumed = Session(Agent(), deps=None, conversations=conversations, workspace=project)
    await resumed.resume(second_id, record=False)
    restored_loaded = await start_plugin(restored, resumed, project)
    assert restored.session_id == second_id
    assert restored.model.session.transcript.tokens == second_tokens
    await start_turn(restored_loaded, "continue after restart")
    continued = await resumed.prompt("continue after restart")
    await finish_turn(restored_loaded, "continue after restart", continued)
    assert continued.output == "resumed answer"
    assert restored.model.session.transcript.tokens[: len(second_tokens)] == second_tokens
    await restored_loaded.dispatch(SessionEnd(reason="exit"))
    restored.model.session.engine.close()
    print("fresh-runtime resume: restored KV prefix and generated the next turn")

    await probe_rejected_image(root / "rejected-image")
    print("FULL PLUGIN PROBE PASSED")


if __name__ == "__main__":
    asyncio.run(main())
