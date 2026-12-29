"""The opt-in Pax launcher configures an installed plugin and real child process."""

import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast, override

import pytest
from pydantic_ai_pax.config.settings_store import SettingsStore

from ds4py import ThinkMode, agent_cli, cli, pax_launcher
from ds4py.agent_composition import DefaultAgentExtension


class PaxHandoffExtension(DefaultAgentExtension):
    """A top-level downstream-style extension handed to the Pax child."""

    program = "pax-handoff"

    @override
    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--downstream-flag", action="store_true")


def _settings_store(home: Path) -> SettingsStore:
    return SettingsStore(home / "config" / "pydantic-ai-pax" / "config.db")


def _install_fake_python(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    executable = root / "bin" / "python"
    executable.parent.mkdir()
    executable.write_text(
        f"""#!{sys.executable}
import json
import os
import signal
import sys
from pathlib import Path
from typing import Callable, cast
import signal
import subprocess

signal_number = os.environ.get("PAX_PROBE_SIGNAL")
if signal_number:
    os.kill(os.getpid(), int(signal_number))
root = Path(os.environ["PAX_PROBE_ROOT"])
(root / "argv.json").write_text(json.dumps(sys.argv[1:]))
(root / "executable.txt").write_text(sys.argv[0])
(root / "env.json").write_text(json.dumps({{
    key: os.environ.get(key)
    for key in (
        "DS4_PAX_HOME",
        "XDG_CONFIG_HOME",
        "XDG_STATE_HOME",
        "PYTHONPATH",
        "DS4_PAX_EXTENSION_FACTORY",
        "DS4_PAX_EXTENSION_ARGV",
    )
}}))
raise SystemExit(int(os.environ.get("PAX_PROBE_EXIT", "0")))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PAX_PROBE_ROOT", str(root))


def _prepare_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SettingsStore:
    home = tmp_path / "pax-home"
    monkeypatch.setenv("DS4_PAX_HOME", str(home))
    monkeypatch.delenv("DS4PY_HOME", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    store = _settings_store(home)
    store.set("sessions.naming", True)
    store.set("run.code_mode", True)
    store.set("run.speculative_code_mode", True)
    _install_fake_python(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    return store


def test_pax_ui_launches_installed_plugin_with_safe_isolated_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A launch must not inherit unsafe naming/code-mode preferences or require spike files."""
    store = _prepare_launch(monkeypatch, tmp_path)
    home = Path(os.environ["DS4_PAX_HOME"])
    library = tmp_path / "libds4.so"

    result = cli.main(
        [
            "--ui",
            "pax",
            "--model",
            "custom.gguf",
            "--ctx",
            "32000",
            "--tokens",
            "1234",
            "--cpu",
            "--think",
            "low",
            "--seed",
            "7",
            "--threads",
            "3",
            "--lib",
            str(library),
            "--read-only",
            "--system",
            "persistent rules",
            "--tool-profile",
            "native",
            "--request-limit",
            "9",
            "--temp",
            "0.2",
            "--top-k",
            "4",
            "--top-p",
            "0.8",
            "--min-p",
            "0.1",
            "--presence-penalty",
            "1.25",
            "--embedded-mtp",
        ]
    )

    assert result == 0
    assert json.loads((tmp_path / "argv.json").read_text()) == [
        "-m",
        "ds4py.pax_entrypoint",
        "--minimal",
        "-x",
        "ds4",
        "-m",
        "ds4:current",
    ]
    assert json.loads((tmp_path / "env.json").read_text()) == {
        "DS4_PAX_HOME": str(home),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_STATE_HOME": str(home / "state"),
        "PYTHONPATH": None,
        "DS4_PAX_EXTENSION_FACTORY": None,
        "DS4_PAX_EXTENSION_ARGV": None,
    }
    launched = store.load()
    assert launched.session_namer is False
    assert launched.code_mode is False
    assert launched.speculative_code_mode is False
    assert launched.request_limit == 9
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "ds4"]
    assert plugin.factory == "ds4py.pax_plugin:DS4Plugin"
    from ds4py.pax_plugin import DS4Plugin

    module_name, class_name = plugin.factory.split(":", 1)
    assert getattr(importlib.import_module(module_name), class_name) is DS4Plugin
    assert plugin.enabled is True
    assert plugin.settings == {
        "model": "custom.gguf",
        "ctx": 32000,
        "tokens": 1234,
        "backend": "cpu",
        "think": int(ThinkMode.LOW),
        "seed": 7,
        "threads": 3,
        "lib": str(library),
        "temperature": 0.2,
        "top_k": 4,
        "top_p": 0.8,
        "min_p": 0.1,
        "presence_penalty": 1.25,
        "mtp": True,
        "tool_profile": "native",
        "read_only": True,
        "interactive": True,
        "system": "persistent rules",
        "store_root": str(home / "ds4-native"),
        "request_limit": 9,
    }


@pytest.mark.parametrize("prompt_file", [False, True])
@pytest.mark.parametrize("prompt", ["hello", "--version"])
def test_pax_ui_maps_noninteractive_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prompt_file: bool, prompt: str
) -> None:
    """Pax must receive even a dash-leading prompt as one literal option value."""
    _prepare_launch(monkeypatch, tmp_path)
    argv = ["--ui", "pax", "--non-interactive"]
    if prompt_file:
        source = tmp_path / "prompt.txt"
        source.write_text(prompt)
        argv.extend(["--prompt-file", str(source)])
    else:
        # The outer argparse parser also needs the joined form for a dash-leading value.
        argv.append(f"--prompt={prompt}")

    assert cli.main(argv) == 0
    assert json.loads((tmp_path / "argv.json").read_text())[-1] == f"--prompt={prompt}"
    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "ds4"]
    assert plugin.settings["interactive"] is False
    assert store.load().permissions == "full"
    assert store.workspace_trust(Path.cwd().resolve()) is True
    coder = next(plugin for plugin in store.plugins() if plugin.id == "coder")
    assert coder.settings["unrestricted_filesystem"] is False


def test_pax_headless_honors_ds4py_home_for_the_native_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    native = tmp_path / "native-state"
    monkeypatch.setenv("DS4PY_HOME", str(native))

    assert cli.main(["--ui", "pax", "--non-interactive", "--prompt", "hello"]) == 0

    [plugin] = [plugin for plugin in _settings_store(Path(os.environ["DS4_PAX_HOME"])).plugins() if plugin.id == "ds4"]
    assert plugin.settings["store_root"] == str(native.resolve())


def _install_sequence_python(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    *,
    fail_on: int = 0,
    python_executable: str | None = None,
) -> Path:
    log = root / "sequence.jsonl"
    executable = root / "bin" / "python"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_text(
        f"""#!{python_executable or sys.executable}
import json
import os
import sys
from pathlib import Path

log = Path(os.environ["PAX_SEQ_LOG"])
with log.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + chr(10))
count = len(log.read_text(encoding="utf-8").splitlines())
fail_on = int(os.environ.get("PAX_SEQ_FAIL_ON", "0"))
raise SystemExit(1 if fail_on == count else 0)
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PAX_SEQ_LOG", str(log))
    monkeypatch.setenv("PAX_SEQ_FAIL_ON", str(fail_on))
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setenv("PATH", str(root / "empty-bin"))
    return log


def _sequence_args(tmp_path: Path, prompts: list[str]) -> argparse.Namespace:
    source = tmp_path / "prompts.json"
    source.write_text(json.dumps(prompts), encoding="utf-8")
    parser = agent_cli.parser(DefaultAgentExtension())
    args = parser.parse_args(["--ui", "pax", "--non-interactive", "--model", "custom.gguf", "--ctx", "4096"])
    args.prompt_sequence_file = source
    return args


def test_pax_headless_sequence_uses_one_conversation_and_stops_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    python_executable = sys.executable
    _prepare_launch(monkeypatch, tmp_path)
    log = _install_sequence_python(monkeypatch, tmp_path, python_executable=python_executable)
    args = _sequence_args(tmp_path, ["first", "second", "third", "fourth"])

    assert pax_launcher.run_pax(args) == 0

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 4
    session_id = calls[0][calls[0].index("--session-id") + 1]
    assert "--resume" not in calls[0]
    assert "--prompt=first" in calls[0]
    for call, prompt in zip(calls[1:], ["second", "third", "fourth"], strict=True):
        assert call[call.index("--resume") + 1] == session_id
        assert "--session-id" not in call
        assert f"--prompt={prompt}" in call

    failed_log = _install_sequence_python(
        monkeypatch,
        tmp_path / "fail",
        fail_on=2,
        python_executable=python_executable,
    )
    failed_args = _sequence_args(tmp_path, ["first", "second", "third"])
    assert pax_launcher.run_pax(failed_args) == 1
    assert len(failed_log.read_text().splitlines()) == 2


def test_pax_headless_sequence_uses_a_fresh_session_per_trial(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    python_executable = sys.executable
    _prepare_launch(monkeypatch, tmp_path)
    log = _install_sequence_python(monkeypatch, tmp_path, python_executable=python_executable)
    args = _sequence_args(tmp_path, ["first", "second"])

    assert pax_launcher.run_pax(args) == 0
    assert pax_launcher.run_pax(args) == 0

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    first_id = calls[0][calls[0].index("--session-id") + 1]
    second_id = calls[2][calls[2].index("--session-id") + 1]
    assert first_id != second_id
    assert calls[1][calls[1].index("--resume") + 1] == first_id
    assert calls[3][calls[3].index("--resume") + 1] == second_id


@pytest.mark.parametrize(
    "option",
    [
        ["--trace", "trace.jsonl"],
        ["--prefix-file", "prefix.txt"],
        ["--trust-project-settings"],
        ["--context-strategy", "rolling"],
        ["--context-token-budget", "5000"],
        ["--context-trim-to", "100"],
    ],
)
def test_pax_ui_rejects_stock_only_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], option: list[str]
) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    assert cli.main(["--ui", "pax", *option]) == 1
    assert "not supported with --ui pax" in capsys.readouterr().err
    assert not (tmp_path / "argv.json").exists()


@pytest.mark.parametrize("prompt_file", [False, True])
def test_pax_ui_rejects_interactive_one_shot_prompts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    prompt_file: bool,
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    prompt_args = ["--prompt=hello"]
    if prompt_file:
        source = tmp_path / "prompt.txt"
        source.write_text("hello")
        prompt_args = ["--prompt-file", str(source)]

    assert cli.main(["--ui", "pax", *prompt_args]) == 1
    assert "require --non-interactive with --ui pax" in capsys.readouterr().err
    assert not (tmp_path / "argv.json").exists()


def test_pax_ui_does_not_execute_pax_from_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    assert cli.main(["--ui", "pax"]) == 0
    assert (tmp_path / "executable.txt").read_text() == str(tmp_path / "bin" / "python")


def test_pax_ui_reports_a_missing_pax_package_without_importing_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DS4_PAX_HOME", str(tmp_path / "pax-home"))
    monkeypatch.setattr("ds4py.agent_cli.find_spec", lambda name: None)
    # The guard must run before the import, so a blocked module proves the order.
    monkeypatch.setitem(sys.modules, "ds4py.pax_launcher", None)

    assert cli.main(["--ui", "pax"]) == 1
    assert "pydantic-ai-pax not found" in capsys.readouterr().err


@pytest.mark.parametrize("cache_home", ["", "relative-cache"])
def test_pax_home_ignores_a_relative_or_empty_cache_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache_home: str
) -> None:
    monkeypatch.delenv("DS4_PAX_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", cache_home)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert pax_launcher._home() == tmp_path / ".cache" / "ds4py" / "pax"


def test_pax_ui_reports_a_signalled_child_as_128_plus_the_signal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("PAX_PROBE_SIGNAL", "9")

    assert cli.main(["--ui", "pax"]) == 137


def test_pax_ui_shuts_down_the_child_without_a_traceback_on_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    waits: list[float | None] = []

    class FakeChild:
        def wait(self, timeout: float | None = None) -> int:
            waits.append(timeout)
            if len(waits) == 1:
                raise KeyboardInterrupt
            return 130

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: FakeChild())

    assert cli.main(["--ui", "pax"]) == 130
    assert len(waits) == 2
    assert waits[0] is None
    assert waits[1] == pax_launcher.INTERRUPT_GRACE


def test_pax_ui_terminates_a_child_that_ignores_the_interrupt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    calls: list[str] = []

    class StubbornChild:
        def wait(self, timeout: float | None = None) -> int:
            calls.append("wait")
            if len(calls) == 1:
                raise KeyboardInterrupt
            if len(calls) == 2:
                raise subprocess.TimeoutExpired("pax", timeout or 0)
            return -15

        def terminate(self) -> None:
            calls.append("terminate")

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: StubbornChild())

    assert cli.main(["--ui", "pax"]) == 130
    assert calls == ["wait", "wait", "terminate", "wait"]


def test_pax_ui_forwards_supervisor_signals_and_restores_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    sent: list[int] = []
    original = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGHUP)}

    class FakeChild:
        def poll(self) -> None:
            return None

        def send_signal(self, signum: int) -> None:
            sent.append(signum)

        def wait(self, timeout: float | None = None) -> int:
            for signum in (signal.SIGTERM, signal.SIGHUP):
                handler = cast("Callable[[int, object | None], None]", signal.getsignal(signum))
                handler(signum, None)
            return 0

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: FakeChild())

    assert cli.main(["--ui", "pax"]) == 0
    assert sent == [signal.SIGTERM, signal.SIGHUP]
    assert {signum: signal.getsignal(signum) for signum in original} == original


def test_pax_ui_escalates_when_a_second_interrupt_arrives(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    calls: list[str] = []

    class StubbornChild:
        def poll(self) -> None:
            return None

        def send_signal(self, signum: int) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            calls.append("wait")
            if len(calls) <= 2:
                raise KeyboardInterrupt
            if len(calls) == 4:
                raise subprocess.TimeoutExpired("pax", timeout or 0)
            return -9

        def terminate(self) -> None:
            calls.append("terminate")

        def kill(self) -> None:
            calls.append("kill")

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: StubbornChild())

    assert cli.main(["--ui", "pax"]) == 130
    assert calls == ["wait", "wait", "terminate", "wait", "kill", "wait"]


def test_pax_ui_returns_the_child_exit_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("PAX_PROBE_EXIT", "23")

    assert cli.main(["--ui", "pax"]) == 23


def test_pax_ui_hands_an_importable_extension_to_the_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    argv = ["--ui", "pax", "--downstream-flag", "--ctx", "1234"]

    assert agent_cli.main(argv, extension=PaxHandoffExtension()) == 0

    env = json.loads((tmp_path / "env.json").read_text())
    assert env["DS4_PAX_EXTENSION_FACTORY"] == "test_pax_launcher:PaxHandoffExtension"
    assert json.loads(env["DS4_PAX_EXTENSION_ARGV"]) == [
        "--ui",
        "pax",
        "--downstream-flag",
        "--ctx",
        "1234",
    ]


def test_plain_pax_removes_stale_extension_handoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("DS4_PAX_EXTENSION_FACTORY", "stale.module:StaleExtension")
    monkeypatch.setenv("DS4_PAX_EXTENSION_ARGV", '["--stale-flag"]')

    assert cli.main(["--ui", "pax"]) == 0

    env = json.loads((tmp_path / "env.json").read_text())
    assert env["DS4_PAX_EXTENSION_FACTORY"] is None
    assert env["DS4_PAX_EXTENSION_ARGV"] is None


def test_pax_rejects_a_local_extension_class_before_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    class LocalExtension(DefaultAgentExtension):
        pass

    assert agent_cli.main(["--ui", "pax"], extension=LocalExtension()) == 1

    error = capsys.readouterr().err
    assert "top-level importable" in error
    assert "no-argument constructor" in error
    assert not (tmp_path / "argv.json").exists()
