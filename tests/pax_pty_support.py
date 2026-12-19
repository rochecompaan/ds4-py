"""Real pseudo-terminal drivers and persistence assertions for Pax tests."""

import asyncio
import contextlib
import errno
import json
import os
import pty
import re
import select
import signal
import sqlite3
import time
from collections.abc import Generator
from pathlib import Path

from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai_harness.step_persistence import FileStepStore

# Temporary label for the pinned ConversationChanged fork; restore a released version with ds4-py#70.
PAX_VERSION_MARKER = "pydantic-ai-pax 396e93f27"

_ANSI = re.compile(rb"\x1b(?:\[[0-?]*[ -/]*[@-~]|\].*?(?:\x07|\x1b\\))", re.DOTALL)


class Terminal:
    def __init__(self, command: list[str], *, cwd: Path, env: dict[str, str], timeout: float = 30) -> None:
        self.transcript = ""
        self.raw = bytearray()
        self.timeout = timeout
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
        # Strip from the whole stream so an escape sequence split across reads
        # cannot leak into the transcript.
        self.raw.extend(chunk)
        self.transcript = _ANSI.sub(b"", bytes(self.raw)).decode(errors="replace").replace("\r", "")

    def _read(self, when: str) -> bytes | None:
        """Return a chunk, None when no data is ready, and fail on a closed PTY."""
        try:
            chunk = os.read(self.master, 65536)
        except BlockingIOError:
            return None
        except OSError as error:
            if error.errno == errno.EIO:
                raise AssertionError(f"PTY closed {when}:\n{self.transcript[-8000:]}") from error
            raise
        if not chunk:
            raise AssertionError(f"PTY ended {when}:\n{self.transcript[-8000:]}")
        return chunk

    def expect(self, marker: str, *, timeout: float | None = None, after: int = 0) -> int:
        timeout = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + timeout
        while (position := self.transcript.find(marker, after)) < 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"did not see {marker!r} in PTY output:\n{self.transcript[-8000:]}")
            readable, _, _ = select.select([self.master], [], [], min(0.1, remaining))
            if not readable:
                continue
            chunk = self._read(f"before {marker!r}")
            if chunk is None:
                continue
            self._append(chunk)
        return position + len(marker)

    def expect_idle(self, marker: str, *, after: int = 0, quiet: float = 0.2, timeout: float = 10) -> int:
        """Wait for a status marker and the remaining terminal redraw to settle."""
        position = self.expect(marker, after=after)
        deadline = time.monotonic() + quiet
        expiry = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return position
            if time.monotonic() >= expiry:
                raise AssertionError(f"PTY kept writing after {marker!r}:\n{self.transcript[-8000:]}")
            readable, _, _ = select.select([self.master], [], [], remaining)
            if not readable:
                continue
            chunk = self._read(f"after {marker!r}")
            if chunk is None:
                continue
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
def running_terminal(
    command: list[str], *, cwd: Path, env: dict[str, str], artifact: Path, timeout: float = 30
) -> Generator[Terminal]:
    terminal = Terminal(command, cwd=cwd, env=env, timeout=timeout)
    try:
        yield terminal
    except BaseException:
        artifact.write_bytes(terminal.raw)
        raise
    finally:
        terminal.close()
        os.close(terminal.master)


def expect_native_token(
    events_path: Path, *, after: int, terminal: Terminal | None = None, timeout: float = 60
) -> None:
    deadline = time.monotonic() + timeout
    while True:
        lines = events_path.read_text().splitlines()
        seen: list[str] = []
        for line in lines[after:]:
            try:
                kind = json.loads(line)["kind"]
            except json.JSONDecodeError, KeyError, TypeError:
                kind = "<partial>"
            if kind == "Token":
                return
            seen.append(kind)
        if time.monotonic() >= deadline:
            screen = "" if terminal is None else f"\nscreen tail:\n{terminal.transcript[-4000:]}"
            raise AssertionError(
                f"native engine did not start streaming: {len(lines)} events total, "
                f"{len(seen)} after the marker, kinds tail {seen[-8:]}{screen}"
            )
        time.sleep(0.01)


def assert_coherent_records(
    home: Path, session_id: str, expected_text: str, *, require_reused_load: bool = False
) -> None:
    session_dir = home / "native" / "sessions" / session_id
    record = json.loads((session_dir / "save.json").read_text())
    assert record["session_id"] == session_id
    assert record["tokens"] > 0
    snapshot_paths = tuple((session_dir / "steps" / record["run_id"] / "snapshots").glob("*.json"))
    assert len(snapshot_paths) == 1
    snapshot = json.loads(snapshot_paths[0].read_text())
    assert snapshot["state"] == "complete"
    response_texts = [
        part["content"]
        for message in snapshot["messages"]
        if message.get("kind") == "response"
        for part in message.get("parts", [])
        if part.get("part_kind") == "text"
    ]
    assert any(expected_text in text for text in response_texts)

    if require_reused_load:
        events = [json.loads(line) for line in (session_dir / "events.jsonl").read_text().splitlines()]
        loaded = max(index for index, event in enumerate(events) if event["kind"] == "Loaded")
        resumed_syncs = [event["payload"]["event"] for event in events[loaded + 1 :] if event["kind"] == "Synced"]
        assert resumed_syncs
        assert any(event["plan"]["kind"] == "extend" and event["plan"]["reused"] > 0 for event in resumed_syncs)

    with contextlib.closing(sqlite3.connect(home / "config" / "pydantic-ai-pax" / "sessions.db")) as database:
        terminal_counts = database.execute(
            "SELECT runs.run_id, COUNT(events.seq) FROM runs "
            "LEFT JOIN events ON events.run_id = runs.run_id "
            "AND events.kind IN ('run_completed', 'run_failed') "
            "WHERE runs.conversation_id = ? GROUP BY runs.run_id",
            (session_id,),
        ).fetchall()
        assert terminal_counts
        assert all(count == 1 for _, count in terminal_counts)
        row = database.execute("SELECT messages FROM conversations WHERE id = ?", (session_id,)).fetchone()
        assert row is not None
        loaded = asyncio.run(FileStepStore(session_dir / "steps").latest_snapshot(run_id=record["run_id"]))
        assert loaded is not None
        restored_messages = ModelMessagesTypeAdapter.dump_python(loaded.messages, mode="json")
        assert json.loads(row[0]) == restored_messages
