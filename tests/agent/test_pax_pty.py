"""Exercise the installed Pax frontend through a real pseudo-terminal."""

import contextlib
import errno
import os
import pty
import re
import select
import signal
import sys
import time
from pathlib import Path

import pytest

from ds4py.pax_launcher import _configure
from ds4py.pax_plugin import DS4Settings

_FAKE_NATIVE = r"""
import os
import time
from dataclasses import replace

if os.environ.get("DS4_PTY_FAKE") == "1":
    import ds4py
    from ds4py import ThinkMode
    from ds4py._native.fake import FAKE_EOS, FakeNative
    from ds4py._native.fake_chat import tokenize_rendered

    real_open = ds4py.open
    rounds = [
        tokenize_rendered("first answer"),
        tokenize_rendered("slow-" + "x" * 400),
        tokenize_rendered("after cancel"),
    ]
    state = {"round": -1}

    def next_token(prompt, generated):
        if not generated:
            state["round"] += 1
        if state["round"] == 1:
            time.sleep(0.01)
        sequence = rounds[min(state["round"], len(rounds) - 1)]
        return sequence[len(generated)] if len(generated) < len(sequence) else FAKE_EOS

    def open_fake(model, **kwargs):
        info = replace(
            FakeNative()._info,
            name="fake-ds4",
            model_id=7,
            family="qwen",
            is_deepseek41=False,
            is_glm_dsa=False,
            is_qwen4=True,
        )
        return real_open("fake.gguf", ctx=65536, think=ThinkMode.NONE, native=FakeNative(info=info, script=next_token))

    ds4py.open = open_fake
"""
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\].*?(?:\x07|\x1b\\))", re.DOTALL)


class _Terminal:
    def __init__(self, command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
        self.transcript = ""
        self._closed = False
        self.pid, self.master = pty.fork()
        if self.pid == 0:
            try:
                os.chdir(cwd)
                os.execvpe(command[0], command, env)
            except OSError as error:
                os.write(2, f"child exec failed: {error}\n".encode())
                os._exit(127)
        os.set_blocking(self.master, False)

    def send(self, text: str) -> None:
        os.write(self.master, text.encode())

    def expect(self, marker: str, *, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        while marker not in self.transcript:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"did not see {marker!r} in PTY output:\n{self.transcript[-8000:]}")
            readable, _, _ = select.select([self.master], [], [], min(0.1, remaining))
            if not readable:
                continue
            try:
                chunk = os.read(self.master, 65536)
            except BlockingIOError:
                continue
            except OSError as error:
                if error.errno == errno.EIO:
                    raise AssertionError(f"PTY closed before {marker!r}:\n{self.transcript[-8000:]}") from error
                raise
            if not chunk:
                raise AssertionError(f"PTY ended before {marker!r}:\n{self.transcript[-8000:]}")
            self.transcript += _ANSI.sub("", chunk.decode(errors="replace").replace("\r", ""))

    def wait_exit(self, *, timeout: float = 10) -> int:
        deadline = time.monotonic() + timeout
        while True:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self._closed = True
                return os.waitstatus_to_exitcode(status)
            if time.monotonic() >= deadline:
                raise AssertionError(f"Pax did not exit after Goodbye:\n{self.transcript[-8000:]}")
            time.sleep(0.01)

    def close(self) -> None:
        if self._closed:
            return
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(self.pid, 0)
        self._closed = True


@pytest.mark.skipif(os.name != "posix", reason="a POSIX pseudo-terminal is required")
def test_packaged_pax_pty_streams_cancels_and_exits(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    fake_modules = tmp_path / "fake-modules"
    fake_modules.mkdir()
    (fake_modules / "sitecustomize.py").write_text(_FAKE_NATIVE)
    settings = DS4Settings(model="fake.gguf", think=0, ctx=8192, store_root=home / "native")
    _configure(home, settings)
    env = os.environ.copy()
    env.update(
        {
            "COLUMNS": "100",
            "LINES": "30",
            "DS4_PTY_FAKE": "1",
            "DS4_PAX_HOME": str(home),
            "HOME": str(tmp_path),
            "PYTHONPATH": str(fake_modules) + os.pathsep + env.get("PYTHONPATH", ""),
            "PYTHONUNBUFFERED": "1",
            "TERM": "xterm-256color",
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_STATE_HOME": str(home / "state"),
        }
    )
    command = [sys.executable, "-m", "ds4py.pax_entrypoint", "--minimal", "-x", "ds4", "-m", "ds4:current"]
    terminal = _Terminal(command, cwd=project, env=env)
    try:
        terminal.expect("pydantic-ai-pax 0.79.0")
        terminal.expect("Trust ~/project?")
        terminal.send("y\r")
        terminal.expect("Plugin ds4: 4 commands, 5 hooks")
        terminal.expect("ds4:current")
        terminal.send("first\r")
        terminal.expect("first answer")
        terminal.send("/context\r")
        terminal.expect("Last compaction: none")
        terminal.expect("Done in")
        terminal.send("/engine\r")
        terminal.expect("Engine status: success")

        terminal.send("slow\r")
        terminal.expect("slow-")
        terminal.send("\x1b")
        terminal.expect("Interrupted.")

        terminal.send("after\r")
        terminal.expect("after cancel")
        terminal.send("/exit\r")
        terminal.expect("Goodbye.")
        assert terminal.wait_exit() == 0
    finally:
        terminal.close()
        os.close(terminal.master)
