"""The Pax child reconstructs a downstream extension and runs its identity hooks."""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import SessionEnd, SessionStart
from test_pax_plugin import _completed_turn, _install_fake_engine, _load_plugin, _session_and_host
from test_runtime import dump, fake_engine, project_dir, scripted_rounds

from ds4py import ThinkMode
from ds4py.engine.sampling import SamplingPolicy
from ds4py.errors import Ds4pyError
from ds4py.pax_plugin import DS4Settings
from ds4py.runtime import AgentRuntime
from tests.pax_pty_support import PAX_VERSION_MARKER, running_terminal

FACTORY = "pax_extension_support:DownstreamExtension"
_DRIVER = Path(__file__).with_name("pax_extension_driver.py")
_AGENT_TESTS = Path(__file__).parent
_FAKE_NATIVE = r"""
import json
import os
from dataclasses import replace

rounds = json.loads(os.environ.get("DS4_TEST_PAX_FAKE_ROUNDS", "[]"))
if rounds:
    import ds4py
    from ds4py import ThinkMode
    from ds4py._native.fake import FAKE_EOS, FakeNative
    from ds4py._native.fake_chat import tokenize_rendered

    real_open = ds4py.open
    sequences = [tuple(tokenize_rendered(text)) for text in rounds]
    state = {"round": -1}

    def next_token(prompt, generated):
        if not generated:
            state["round"] += 1
        sequence = sequences[min(state["round"], len(sequences) - 1)]
        return sequence[len(generated)] if len(generated) < len(sequence) else FAKE_EOS

    def open_fake(model, *, ctx=65536, seed=None, **_kwargs):
        info = replace(
            FakeNative()._info,
            name="fake-ds4",
            model_id=7,
            family="qwen",
            is_deepseek41=False,
            is_glm_dsa=False,
            is_qwen4=True,
        )
        return real_open(
            model,
            ctx=ctx,
            think=ThinkMode.NONE,
            seed=seed,
            native=FakeNative(info=info, script=next_token),
        )

    ds4py.open = open_fake
"""


def _write_fake_native(directory: Path) -> Path:
    directory.mkdir()
    (directory / "sitecustomize.py").write_text(_FAKE_NATIVE, encoding="utf-8")
    return directory


def _trust_workspace(home: Path, project: Path) -> None:
    SettingsStore(home / "config" / "pydantic-ai-pax" / "config.db").set_workspace_trust(project, trusted=True)


def _process_env(
    tmp_path: Path,
    home: Path,
    fake_modules: Path,
    events: Path,
    rounds: list[str],
) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = [str(fake_modules), str(_AGENT_TESTS)]
    existing = env.get("PYTHONPATH")
    if existing is not None and existing != "":
        pythonpath.append(existing)
    env.update(
        {
            "DS4_PAX_HOME": str(home),
            "DS4_TEST_PAX_EXTENSION_EVENTS": str(events),
            "DS4_TEST_PAX_EXTENSION_RECORD_CONTRIBUTIONS": "1",
            "DS4_TEST_PAX_FAKE_ROUNDS": json.dumps(rounds),
            "HOME": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(pythonpath),
            "PYTHONUNBUFFERED": "1",
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_STATE_HOME": str(home / "state"),
        }
    )
    return env


def _identity_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event["event"] in {"before-identity", "after-identity"}]


def _wait_identity_events(path: Path, *, minimum: int, timeout: float = 10.0) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while True:
        identity = _identity_events(_events(path)) if path.is_file() else []
        if len(identity) >= minimum:
            return identity
        if time.monotonic() >= deadline:
            raise AssertionError(f"expected at least {minimum} identity events in {path}, got {len(identity)}")
        time.sleep(0.05)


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
    identity_ids: list[str] = []

    async def scenario() -> None:
        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        host_ids.append(session.conversation_id)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        identity_ids.append(session.conversation_id)

        assert (await _completed_turn(loaded, session, runtime, "first")).output == "first answer"
        # The first save titles the conversation mid-turn, so the plugin re-adopts the same conversation.
        host_ids.append(session.conversation_id)
        saved_id = session.conversation_id
        assert saved_id == host_ids[0]
        expected_resume = dump(session.messages)

        await session.clear()
        host_ids.append(session.conversation_id)
        identity_ids.append(session.conversation_id)
        await session.clear()
        host_ids.append(session.conversation_id)
        identity_ids.append(session.conversation_id)
        await session.resume(saved_id)
        host_ids.append(session.conversation_id)
        identity_ids.append(session.conversation_id)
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
        "presence_penalty": None,
        "mtp": False,
        "tool_profile": "native",
        "vision_path": None,
        "prefill_chunk": 0,
        "ssd_streaming": False,
        "ssd_streaming_cold": False,
        "ssd_cache_experts": 0,
        "ssd_cache_bytes": 0,
        "ssd_full_layers": None,
        "ssd_preload_experts": 0,
        "tp": None,
    }
    assert runtimes[0].model.sampling == SamplingPolicy(temperature=0.125, top_k=7)

    identity = events[2:]
    assert [event["event"] for event in identity] == ["before-identity", "after-identity"] * 4
    before_ids = [event["session_id"] for event in identity[::2]]
    after_ids = [event["session_id"] for event in identity[1::2]]
    # Startup, two clears, and resume reset identity; first title and full fork deliberately do not.
    assert after_ids == identity_ids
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


def test_real_pax_child_runs_downstream_extension_headless(tmp_path: Path) -> None:
    """The launcher must hand the extension to the real Pax child for one headless turn."""
    project = tmp_path / "project"
    project.mkdir()
    _write_project_settings(project)
    home = tmp_path / "home"
    _trust_workspace(home, project)
    events_path = tmp_path / "extension-events.jsonl"
    fake_modules = _write_fake_native(tmp_path / "fake-modules")
    env = _process_env(tmp_path, home, fake_modules, events_path, ["headless answer"])
    command = [
        sys.executable,
        str(_DRIVER),
        "--ui",
        "pax",
        "--non-interactive",
        "--prompt",
        "hello",
        "--extension-value",
        "from-cli",
    ]

    result = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True, timeout=90, check=False)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "headless answer" in result.stdout
    config = {"cli": "from-cli", "project": "project-value"}
    events = _events(events_path)
    assert [event["event"] for event in events[:3]] == ["resolve", "open", "contributions"]
    resolve_event, open_event, contribution_event = events[:3]
    assert resolve_event["extension_config"] == config
    assert open_event["extension_config"] == config
    assert Path(open_event["project_dir"]) == project
    assert open_event["options"]["interactive"] is False
    assert contribution_event["extension_config"] == config
    assert contribution_event["commands"] == ["downstream"]
    assert contribution_event["status_segments"] == 1

    identity = _identity_events(events)
    assert [event["event"] for event in identity[:2]] == ["before-identity", "after-identity"]
    assert identity[0]["session_id"] != identity[1]["session_id"]


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="the macOS PTY harness discards post-reload input and output; Linux covers this path",
)
def test_real_pax_child_registers_downstream_commands_status_and_identity_hooks(tmp_path: Path) -> None:
    """The packaged Pax child must load downstream commands, status, and identity hooks through the launcher."""
    project = tmp_path / "project"
    project.mkdir()
    _write_project_settings(project)
    home = tmp_path / "home"
    _trust_workspace(home, project)
    events_path = tmp_path / "extension-events.jsonl"
    fake_modules = _write_fake_native(tmp_path / "fake-modules")
    env = _process_env(tmp_path, home, fake_modules, events_path, ["pty answer"])
    env.update({"COLUMNS": "120", "LINES": "30", "TERM": "xterm-256color"})
    command = [sys.executable, str(_DRIVER), "--ui", "pax", "--extension-value", "from-cli"]

    with running_terminal(command, cwd=project, env=env, artifact=tmp_path / "pax-extension.raw") as terminal:
        terminal.expect(PAX_VERSION_MARKER)
        terminal.expect("Plugin ds4: 5 commands, 5 hooks")
        terminal.expect_idle("downstream ready")
        terminal.expect("ds4:current")

        command_start = len(terminal.transcript)
        terminal.send("/downstream\r")
        command_result = terminal.expect("from-cli", after=command_start)
        prompt = terminal.expect("\u276f", after=command_result)
        terminal.expect_idle("ready", after=prompt)

        prompt_start = len(terminal.transcript)
        answer = 0
        for attempt in range(6):
            terminal.send("hello\r")
            try:
                answer = terminal.expect("pty answer", after=prompt_start, timeout=10)
            except AssertionError:
                if attempt == 5:
                    raise
                time.sleep(0.5)
                continue
            break
        prompt = terminal.expect("\u276f", after=answer)
        terminal.expect_idle("ready", after=prompt)

        reload_start = len(terminal.transcript)
        terminal.send("/plugins reload ds4\r")
        reloaded = terminal.expect("Reloaded ds4", after=reload_start)
        prompt = terminal.expect("\u276f", after=reloaded)
        terminal.expect_idle("downstream ready", after=prompt)
        reload_command_start = len(terminal.transcript)
        terminal.send("/downstream\r")
        reload_result = terminal.expect("from-cli", after=reload_command_start)
        prompt = terminal.expect("\u276f", after=reload_result)
        terminal.expect_idle("ready", after=prompt)

        before_new = len(_identity_events(_events(events_path)))
        new_start = len(terminal.transcript)
        terminal.send("/new\r")
        banner = terminal.expect(PAX_VERSION_MARKER, after=new_start)
        prompt = terminal.expect("\u276f", after=banner)
        terminal.expect_idle("ready", after=prompt)
        identity = _wait_identity_events(events_path, minimum=before_new + 2)
        kinds = [event["event"] for event in identity]
        assert len(kinds) % 2 == 0
        assert all(
            kinds[index : index + 2] == ["before-identity", "after-identity"] for index in range(0, len(kinds), 2)
        )
        assert len(identity) >= 4
        assert identity[-2]["session_id"] == identity[-3]["session_id"]
        assert identity[-2]["session_id"] != identity[-1]["session_id"]

        terminal.send("/exit\r")
        terminal.expect("Goodbye.")
        assert terminal.wait_exit() == 0

    events = _events(events_path)
    config = {"cli": "from-cli", "project": "project-value"}
    opens = [event for event in events if event["event"] == "open"]
    contributions = [event for event in events if event["event"] == "contributions"]
    assert len(opens) == 2
    assert [event["extension_config"] for event in opens] == [config, config]
    assert len(contributions) == 2
    assert [event["commands"] for event in contributions] == [["downstream"], ["downstream"]]
    assert [event["status_segments"] for event in contributions] == [1, 1]
    assert contributions[0]["session_id"] != contributions[1]["session_id"]


def test_open_runtime_forwards_tp_to_engine_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Pax settings must carry a shared TpConfig into EngineOpenOptions."""
    from ds4py import pax_plugin
    from ds4py._native.protocol import TpConfig

    captured: dict[str, Any] = {}

    def fake_compose(options: Any, _project_dir: Any, **_kwargs: Any) -> tuple[object, Any]:
        captured["options"] = options
        return (object(), lambda: None)

    monkeypatch.setattr(pax_plugin, "compose_runtime", fake_compose)
    monkeypatch.setattr(pax_plugin, "SessionStore", lambda _root: None)
    monkeypatch.delenv("DS4_PAX_EXTENSION_FACTORY", raising=False)
    settings = DS4Settings(
        store_root=tmp_path / "native",
        interactive=False,
        tp={"role": "leader", "listen_host": "127.0.0.1", "listen_port": 7000, "transport": "tcp"},
    )
    pax_plugin._open_runtime(settings, Path(tmp_path))
    assert captured["options"].tp == TpConfig(role="leader", listen_host="127.0.0.1", listen_port=7000)


def test_open_runtime_forwards_worker_role_for_rejection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A Pax worker role is forwarded (and rejected by the normal open path)."""
    from ds4py import pax_plugin
    from ds4py._native.protocol import TpConfig

    captured: dict[str, Any] = {}

    def fake_compose(options: Any, _project_dir: Any, **_kwargs: Any) -> tuple[object, Any]:
        captured["options"] = options
        return (object(), lambda: None)

    monkeypatch.setattr(pax_plugin, "compose_runtime", fake_compose)
    monkeypatch.setattr(pax_plugin, "SessionStore", lambda _root: None)
    monkeypatch.delenv("DS4_PAX_EXTENSION_FACTORY", raising=False)
    settings = DS4Settings(
        store_root=tmp_path / "native",
        interactive=False,
        tp={"role": "worker", "leader_host": "h", "leader_port": 7000},
    )
    pax_plugin._open_runtime(settings, Path(tmp_path))
    assert captured["options"].tp == TpConfig(role="worker", leader_host="h", leader_port=7000)
