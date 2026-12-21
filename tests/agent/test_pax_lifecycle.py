"""Real Pax conversation lifecycle scenarios for the packaged DS4 plugin."""

import asyncio
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai_pax.plugins import SessionEnd, SessionStart, TurnEnd, TurnStart
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from test_pax_plugin import _command, _completed_turn, _install_fake_engine, _load_plugin, _session_and_host
from test_runtime import dump, fake_engine, project_dir, scripted_rounds

from ds4py import ThinkMode
from ds4py.engine.decode import PlainStep
from ds4py.pax_plugin import DS4Settings
from ds4py.runtime import AgentRuntime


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
    """A failed partial response can be retained or truncated before a later turn recovers."""
    rounds = 0

    def fail_once(_prompt: Sequence[int], generated: Sequence[int]) -> int:
        nonlocal rounds
        if not generated:
            rounds += 1
        if rounds == 1:
            if len(generated) < 3:
                return ord("x") + 1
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
        assert len(accepted_messages) == 2
        assert dump(accepted_messages) != dump(session.messages)
        tokens = runtime.model.session.transcript.tokens
        original_id = session.conversation_id
        if fork_kind == "full":
            await session.fork()
        else:
            await session.fork(message_count=len(accepted_messages) - 1)

        expected_messages = accepted_messages if fork_kind == "full" else accepted_messages[:-1]
        assert session.conversation_id != original_id
        assert runtime.session_id == session.conversation_id
        assert runtime.status == "idle"
        assert runtime.messages == expected_messages
        assert runtime.model.session.transcript.tokens == (tokens if fork_kind == "full" else ())
        assert runtime.model.session.state("extension", dict) is state

        second_id = session.conversation_id
        if fork_kind == "full":
            await session.fork()
        else:
            await session.fork(message_count=len(runtime.messages) - 1)
        expected_messages = accepted_messages if fork_kind == "full" else []
        assert session.conversation_id != second_id
        assert runtime.session_id == session.conversation_id
        assert runtime.status == "idle"
        assert runtime.messages == expected_messages
        assert runtime.model.session.transcript.tokens == (tokens if fork_kind == "full" else ())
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
