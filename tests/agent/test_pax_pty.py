"""Exercise the installed Pax frontend through a real pseudo-terminal."""

import contextlib
import errno
import json
import os
import pty
import re
import select
import signal
import sqlite3
import sys
import time
from collections.abc import Generator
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
        tokenize_rendered(
            "<tool_call><function=write_file><parameter=path>note.txt</parameter>"
            "<parameter=content>pty tool</parameter></function></tool_call>"
        ),
        tokenize_rendered(
            "<tool_call><function=read_file><parameter=path>note.txt</parameter></function></tool_call>"
        ),
        tokenize_rendered("tool complete"),
        tokenize_rendered("compact summary"),
        tokenize_rendered("after compact"),
        tokenize_rendered("slow-" + "x" * 400),
        tokenize_rendered("after cancel"),
        tokenize_rendered("after reload"),
        tokenize_rendered("fresh answer"),
    ]
    state = {"round": int(os.environ.get("DS4_PTY_ROUND_OFFSET", "-1"))}

    def next_token(prompt, generated):
        if not generated:
            state["round"] += 1
        if state["round"] == 6 and len(generated) >= 5:
            # Render the prefix, then leave time to decode a lone Escape.
            time.sleep(0.1)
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
        self.raw = bytearray()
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

    def _append(self, chunk: bytes) -> None:
        self.raw.extend(chunk)
        self.transcript += _ANSI.sub("", chunk.decode(errors="replace").replace("\r", ""))

    def expect(self, marker: str, *, timeout: float = 30, after: int = 0) -> int:
        deadline = time.monotonic() + timeout
        while (position := self.transcript.find(marker, after)) < 0:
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
            self._append(chunk)
        return position + len(marker)

    def expect_idle(self, marker: str, *, after: int = 0, quiet: float = 0.2) -> int:
        """Wait for a status marker and the remaining terminal redraw to settle."""
        position = self.expect(marker, after=after)
        deadline = time.monotonic() + quiet
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return position
            readable, _, _ = select.select([self.master], [], [], remaining)
            if not readable:
                continue
            chunk = os.read(self.master, 65536)
            if not chunk:
                raise AssertionError(f"PTY ended after {marker!r}:\n{self.transcript[-8000:]}")
            self._append(chunk)
            deadline = time.monotonic() + quiet

    def wait_exit(self, *, timeout: float = 10) -> int:
        deadline = time.monotonic() + timeout
        while True:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self._closed = True
                return os.waitstatus_to_exitcode(status)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"Pax did not exit after Goodbye:\n{self.transcript[-8000:]}")
            readable, _, _ = select.select([self.master], [], [], min(0.1, remaining))
            if not readable:
                continue
            try:
                chunk = os.read(self.master, 65536)
            except BlockingIOError:
                continue
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
            else:
                self._append(chunk)

    def close(self) -> None:
        if self._closed:
            return
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(self.pid, 0)
        self._closed = True


@contextlib.contextmanager
def _running_terminal(command: list[str], *, cwd: Path, env: dict[str, str], artifact: Path) -> Generator[_Terminal]:
    terminal = _Terminal(command, cwd=cwd, env=env)
    try:
        yield terminal
    except BaseException:
        artifact.write_bytes(terminal.raw)
        raise
    finally:
        terminal.close()
        os.close(terminal.master)


def _expect_native_token(events_path: Path, *, after: int, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while True:
        events = events_path.read_text().splitlines()
        if any(json.loads(line)["kind"] == "Token" for line in events[after:]):
            return
        if time.monotonic() >= deadline:
            raise AssertionError("native engine did not start streaming")
        time.sleep(0.01)


def _assert_coherent_records(
    home: Path, session_id: str, expected_text: str, *, require_reused_load: bool = False
) -> None:
    session_dir = home / "native" / "sessions" / session_id
    record = json.loads((session_dir / "save.json").read_text())
    assert record["session_id"] == session_id
    assert record["tokens"] > 0
    snapshot_path = session_dir / "steps" / record["run_id"] / "snapshots" / "0.json"
    snapshot = json.loads(snapshot_path.read_text())
    assert snapshot["state"] == "complete"
    assert expected_text in json.dumps(snapshot["messages"])

    if require_reused_load:
        events = [json.loads(line) for line in (session_dir / "events.jsonl").read_text().splitlines()]
        loaded = max(index for index, event in enumerate(events) if event["kind"] == "Loaded")
        resumed_syncs = [event["payload"]["event"] for event in events[loaded + 1 :] if event["kind"] == "Synced"]
        assert resumed_syncs
        assert any(event["plan"]["kind"] == "extend" and event["plan"]["reused"] > 0 for event in resumed_syncs)

    with contextlib.closing(sqlite3.connect(home / "config" / "pydantic-ai-pax" / "sessions.db")) as database:
        terminal_counts = database.execute(
            "SELECT run_id, COUNT(*) FROM events WHERE kind IN ('run_completed', 'run_failed') GROUP BY run_id"
        ).fetchall()
        assert terminal_counts
        assert all(count == 1 for _, count in terminal_counts)
        row = database.execute("SELECT messages FROM conversations WHERE id = ?", (session_id,)).fetchone()
        assert row is not None
        assert expected_text in row[0]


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
    with _running_terminal(command, cwd=project, env=env, artifact=tmp_path / "pax-pty.raw") as terminal:
        terminal.expect("pydantic-ai-pax 0.79.0")
        terminal.expect("Trust ~/project?")
        terminal.send("y\r")
        terminal.expect("Plugin ds4: 4 commands, 5 hooks")
        terminal.expect("ds4:current")
        first_start = len(terminal.transcript)
        terminal.send("first\r")
        first_answer = terminal.expect("first answer", after=first_start)
        terminal.expect_idle("ready", after=first_answer)
        tools_start = len(terminal.transcript)
        terminal.send("tools\r")
        tool_complete = terminal.expect("tool complete", after=tools_start)
        terminal.expect_idle("ready", after=tool_complete)
        assert (project / "note.txt").read_text() == "pty tool"
        usage_start = len(terminal.transcript)
        terminal.send("/usage\r")
        terminal.expect("Requests", after=usage_start)
        terminal.expect("Total", after=usage_start)
        usage_done = terminal.expect("Done in", after=usage_start)
        terminal.expect_idle("ready", after=usage_done)
        context_start = len(terminal.transcript)
        terminal.send("/context\r")
        context_end = terminal.expect("Last compaction: none", after=context_start)
        terminal.expect_idle("ready", after=context_end)
        engine_start = len(terminal.transcript)
        terminal.send("/engine\r")
        engine_end = terminal.expect("Engine status: success", after=engine_start)
        terminal.expect_idle("ready", after=engine_end)

        compact_start = len(terminal.transcript)
        terminal.send("/compact\r")
        compacted = terminal.expect("Compacted", after=compact_start)
        terminal.expect_idle("ready", after=compacted)
        compact_answer_start = len(terminal.transcript)
        terminal.send("continue\r")
        compact_answer = terminal.expect("after compact", after=compact_answer_start)
        terminal.expect_idle("ready", after=compact_answer)
        [save] = (home / "native" / "sessions").glob("*/save.json")
        session_id = save.parent.name

        new_start = len(terminal.transcript)
        terminal.send("/new\r")
        new_session = terminal.expect("pydantic-ai-pax 0.79.0", after=new_start)
        terminal.expect_idle("ready", after=new_session)
        resume_start = len(terminal.transcript)
        terminal.send(f"/resume {session_id}\r")
        resumed = terminal.expect("Resumed ", after=resume_start)
        terminal.expect_idle("ready", after=resumed)
        clear_start = len(terminal.transcript)
        terminal.send("/clear\r")
        cleared = terminal.expect("pydantic-ai-pax 0.79.0", after=clear_start)
        terminal.expect_idle("ds4 ctx 0/", after=cleared)
        resume_again_start = len(terminal.transcript)
        terminal.send(f"/resume {session_id}\r")
        resumed_again = terminal.expect("Resumed ", after=resume_again_start)
        terminal.expect_idle("ready", after=resumed_again)

        slow_start = len(terminal.transcript)
        native_events = home / "native" / "sessions" / session_id / "events.jsonl"
        native_event_count = len(native_events.read_text().splitlines())
        terminal.send("slow\r")
        _expect_native_token(native_events, after=native_event_count)
        terminal.expect("Esc to interrupt", after=slow_start)
        terminal.send("\x1b")
        interrupted = terminal.expect("Interrupted.", after=slow_start)
        terminal.expect_idle("ready", after=interrupted)

        after_start = len(terminal.transcript)
        terminal.send("after\r")
        after_cancel = terminal.expect("after cancel", after=after_start)
        terminal.expect_idle("ready", after=after_cancel)
        reload_start = len(terminal.transcript)
        terminal.send("/plugins reload ds4\r")
        reloaded = terminal.expect("Reloaded ds4", after=reload_start)
        terminal.expect_idle("ready", after=reloaded)
        reload_answer_start = len(terminal.transcript)
        terminal.send("reload\r")
        reload_answer = terminal.expect("after reload", after=reload_answer_start)
        terminal.expect_idle("ready", after=reload_answer)
        _assert_coherent_records(home, session_id, "after reload", require_reused_load=True)
        terminal.send("/exit\r")
        terminal.expect("Goodbye.")
        assert terminal.wait_exit() == 0

    fresh_env = env | {"DS4_PTY_ROUND_OFFSET": "8"}
    with _running_terminal(command, cwd=project, env=fresh_env, artifact=tmp_path / "pax-fresh.raw") as fresh:
        fresh.expect("pydantic-ai-pax 0.79.0")
        fresh.expect("Plugin ds4: 4 commands, 5 hooks")
        fresh_ready = fresh.expect("ds4:current")
        fresh.expect_idle("ready", after=fresh_ready)
        resume_start = len(fresh.transcript)
        fresh.send(f"/resume {session_id}\r")
        resumed = fresh.expect("Resumed ", after=resume_start)
        fresh.expect_idle("ready", after=resumed)
        answer_start = len(fresh.transcript)
        fresh.send("fresh\r")
        answer = fresh.expect("fresh answer", after=answer_start)
        fresh.expect_idle("ready", after=answer)
        _assert_coherent_records(home, session_id, "fresh answer", require_reused_load=True)
        fresh.send("/exit\r")
        fresh.expect("Goodbye.")
        assert fresh.wait_exit() == 0


@pytest.mark.skipif(os.name != "posix", reason="a POSIX pseudo-terminal is required")
def test_pty_failure_retains_raw_output_and_reaps_child(tmp_path: Path) -> None:
    artifact = tmp_path / "failed.raw"
    command = [sys.executable, "-c", 'import os, time; print(f"ready {os.getpid()}", flush=True); time.sleep(60)']
    with (
        pytest.raises(AssertionError, match="did not see 'missing'"),
        _running_terminal(command, cwd=tmp_path, env=os.environ.copy(), artifact=artifact) as terminal,
    ):
        terminal.expect("missing", timeout=0.05)
    raw = artifact.read_bytes()
    match = re.search(rb"ready (\d+)", raw)
    assert match is not None
    with pytest.raises(ChildProcessError):
        os.waitpid(int(match.group(1)), 0)
