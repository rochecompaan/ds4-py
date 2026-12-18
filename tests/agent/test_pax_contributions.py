"""Pax commands and status come from the optional downstream extension contract."""

import asyncio
import json
from pathlib import Path

import pytest
from pydantic_ai import UserError
from test_pax_extension import _events, _handoff, _write_project_settings
from test_pax_plugin import _command, _install_fake_engine, _load_plugin, _session_and_host
from test_runtime import fake_engine, project_dir, scripted_rounds

from ds4py import ThinkMode
from ds4py.pax_plugin import DS4Settings
from ds4py.runtime import AgentRuntime


def test_downstream_pax_contributions_extend_native_commands_and_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Contributed commands and status must coexist with the native ds4 ones."""
    project = project_dir(tmp_path)
    _write_project_settings(project)
    _handoff(
        monkeypatch,
        tmp_path,
        argv=json.dumps(["--ui", "pax", "--extension-value", "cli-value"]),
    )
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=scripted_rounds("thought</think>never"), think=ThinkMode.LOW)
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes: list[AgentRuntime] = []

    try:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        assert {command.name for command in loaded.commands} == {
            "compact",
            "context",
            "engine",
            "interrupt",
            "downstream",
        }
        result = asyncio.run(_command(loaded, "downstream").run([]))
        assert result == "cli-value"
        native_segment, downstream_segment = loaded.status_segments
        assert native_segment() == f"ds4 ctx {runtime.model.session.ctx_used}/{runtime.context_size}"
        assert downstream_segment() == "downstream ready"
    finally:
        for active in runtimes:
            asyncio.run(active.close())
        engine.close()


def test_downstream_pax_command_cannot_replace_a_native_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A contributed command must never shadow the native /context command."""
    project = project_dir(tmp_path)
    _write_project_settings(project)
    events_path = _handoff(
        monkeypatch,
        tmp_path,
        argv=json.dumps(["--ui", "pax", "--extension-value", "duplicate-command"]),
    )
    monkeypatch.setenv("DS4_TEST_PAX_EXTENSION_RECORD_CLOSE", "1")
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=scripted_rounds("thought</think>never"), think=ThinkMode.LOW)
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)

    try:
        with pytest.raises(UserError, match="context"):
            _load_plugin(session, host)
    finally:
        engine.close()

    events = _events(events_path)
    assert [event["event"] for event in events] == ["resolve", "open", "close"]


def test_pax_contribution_failure_closes_the_configured_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A failing configure_pax() hook must propagate and still close the configured engine."""
    project = project_dir(tmp_path)
    _write_project_settings(project)
    events_path = _handoff(
        monkeypatch,
        tmp_path,
        argv=json.dumps(["--ui", "pax", "--extension-value", "contribution-failure"]),
    )
    monkeypatch.setenv("DS4_TEST_PAX_EXTENSION_RECORD_CLOSE", "1")
    settings = DS4Settings(store_root=tmp_path / "native", interactive=False)
    engine = fake_engine(script=scripted_rounds("thought</think>never"), think=ThinkMode.LOW)
    _install_fake_engine(monkeypatch, engine, [])
    session, host = _session_and_host(project, settings, tmp_path)

    try:
        with pytest.raises(RuntimeError, match="downstream Pax contribution failure"):
            _load_plugin(session, host)
    finally:
        engine.close()

    events = _events(events_path)
    assert [event["event"] for event in events] == ["resolve", "open", "close"]
