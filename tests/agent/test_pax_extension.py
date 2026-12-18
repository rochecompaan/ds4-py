"""The Pax child reconstructs a downstream extension and runs its identity hooks."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai_pax.plugins import SessionEnd, SessionStart
from test_pax_plugin import _completed_turn, _install_fake_engine, _load_plugin, _session_and_host
from test_runtime import dump, fake_engine, project_dir, scripted_rounds

from ds4py import ThinkMode
from ds4py.engine.sampling import SamplingPolicy
from ds4py.errors import Ds4pyError
from ds4py.pax_plugin import DS4Settings
from ds4py.runtime import AgentRuntime

FACTORY = "pax_extension_support:DownstreamExtension"


def _write_project_settings(project: Path) -> None:
    (project / "pyproject.toml").write_text('[tool.pax_test]\nvalue = "project-value"\n', encoding="utf-8")


def _handoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, argv: str | None) -> Path:
    events = tmp_path / "extension-events.jsonl"
    monkeypatch.setenv("DS4_TEST_PAX_EXTENSION_EVENTS", str(events))
    monkeypatch.setenv("DS4_PAX_EXTENSION_FACTORY", FACTORY)
    monkeypatch.delenv("DS4_PAX_EXTENSION_ARGV", raising=False)
    if argv is not None:
        monkeypatch.setenv("DS4_PAX_EXTENSION_ARGV", argv)
    return events


def _events(path: Path) -> list[dict[str, Any]]:
    assert path.is_file(), f"the Pax child composed no downstream extension events at {path}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_child_composes_the_downstream_runtime_and_records_identity_hooks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One downstream extension must own the child's session, configuration, and identity lifecycle."""
    project = project_dir(tmp_path)
    _write_project_settings(project)
    events_path = _handoff(
        monkeypatch,
        tmp_path,
        argv=json.dumps(["--ui", "pax", "--extension-value", "cli-value"]),
    )
    library = tmp_path / "libds4.so"
    settings = DS4Settings(
        model="downstream.gguf",
        ctx=8192,
        tokens=777,
        backend="cpu",
        think=int(ThinkMode.LOW),
        seed=11,
        threads=2,
        lib=library,
        temperature=0.4,
        top_k=5,
        top_p=0.9,
        min_p=0.05,
        tool_profile="native",
        read_only=True,
        interactive=False,
        system="downstream rules",
        store_root=tmp_path / "native",
        request_limit=12,
    )
    engine = fake_engine(
        script=scripted_rounds(
            "thought</think>first answer",
            "thought</think>resumed answer",
            "thought</think>forked answer",
        ),
        think=ThinkMode.LOW,
    )
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []
    host_ids: list[str] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        host_ids.append(session.conversation_id)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))

        assert (await _completed_turn(loaded, session, runtime, "first")).output == "first answer"
        # The first save titles the conversation mid-turn, so the plugin re-adopts the same conversation.
        host_ids.append(session.conversation_id)
        saved_id = session.conversation_id
        assert saved_id == host_ids[0]
        expected_resume = dump(session.messages)

        await session.clear()
        host_ids.append(session.conversation_id)
        await session.clear()
        host_ids.append(session.conversation_id)
        await session.resume(saved_id)
        host_ids.append(session.conversation_id)
        assert host_ids[-1] == saved_id
        assert dump(session.messages) == expected_resume
        assert dump(runtime.messages) == expected_resume
        assert len(runtime.model.session.transcript.tokens) > 0
        assert (await _completed_turn(loaded, session, runtime, "resumed")).output == "resumed answer"

        before_fork = dump(session.messages)
        forked_id = (await session.fork()).id
        host_ids.append(session.conversation_id)
        assert forked_id == host_ids[-1]
        assert dump(session.messages) == before_fork
        assert dump(runtime.messages) == before_fork
        assert (await _completed_turn(loaded, session, runtime, "forked")).output == "forked answer"
        await loaded.dispatch(SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()

    config = {"cli": "cli-value", "project": "project-value"}
    events = _events(events_path)
    assert [event["event"] for event in events[:2]] == ["resolve", "open"]
    resolve_event, open_event = events[0], events[1]
    assert resolve_event["extension_config"] == config
    assert open_event["extension_config"] == config
    assert open_event["project_dir"] == str(project)
    assert open_event["options"] == {
        "model": "downstream.gguf",
        "ctx": 8192,
        "backend": "cpu",
        "think": int(ThinkMode.LOW),
        "seed": 11,
        "threads": 2,
        "lib": str(library),
        "tokens": 777,
        "interactive": False,
        "temperature": 0.4,
        "top_k": 5,
        "top_p": 0.9,
        "min_p": 0.05,
        "tool_profile": "native",
    }
    assert runtimes[0].model.sampling == SamplingPolicy(temperature=0.125, top_k=7)

    identity = events[2:]
    assert [event["event"] for event in identity] == ["before-identity", "after-identity"] * 6
    before_ids = [event["session_id"] for event in identity[::2]]
    after_ids = [event["session_id"] for event in identity[1::2]]
    # Startup, the titled first save, two clears, the resumed native record, and the foreground fork.
    assert after_ids == host_ids
    # Both clears and the fork start distinct conversations; only the first conversation repeats.
    assert len(set(host_ids)) == 4
    # Each hook pair brackets one identity change, so the next old ID is the previous new ID.
    assert before_ids[1:] == after_ids[:-1]
    assert before_ids[0] not in after_ids


@pytest.mark.parametrize(
    "argv",
    [None, "[--extension-value", '{"extension-value": "cli-value"}', '["--extension-value", 7]'],
    ids=["missing-value", "malformed-json", "object-not-list", "non-string-item"],
)
def test_pax_extension_rejects_an_invalid_argument_handoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    argv: str | None,
) -> None:
    """A malformed handoff must fail visibly instead of selecting the default engine."""
    project = project_dir(tmp_path)
    _write_project_settings(project)
    _handoff(monkeypatch, tmp_path, argv=argv)
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=scripted_rounds("thought</think>never"), think=ThinkMode.LOW)
    opened: list[tuple[str, dict[str, object]]] = []
    _install_fake_engine(monkeypatch, engine, opened)
    session, host = _session_and_host(project, settings, tmp_path)

    try:
        with pytest.raises(Ds4pyError, match="DS4_PAX_EXTENSION_ARGV"):
            _load_plugin(session, host)
        assert opened == []
    finally:
        engine.close()
