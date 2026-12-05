"""Drive the real Pax terminal UI with the issue-48 fake-native plugin."""

import fcntl
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
LAUNCHER = SPIKE / "run_pax.sh"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\].*?(?:\x07|\x1b\\)")


def current_session_id(pax_home: Path) -> str:
    """Read the newest native run start, which uses Pax's conversation UUID."""
    candidates = sorted(
        (pax_home / "ds4-native/sessions").glob("*/events.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        for line in reversed(path.read_text().splitlines()):
            event = json.loads(line)
            if event["kind"] == "run_start":
                return str(event["session_id"])
    raise AssertionError("no native run_start found after the first Pax turn")


def run_ui(root: Path) -> str:
    pax_home = root / "pax-home"
    project = root / "workspace"
    transcript = root / "ui-probe.log"
    project.mkdir(parents=True)
    env = {
        **os.environ,
        "DS4_FAKE_ENGINE": "1",
        "DS4_PROJECT_DIR": str(project),
        "DS4_PAX_HOME": str(pax_home),
        "TERM": "xterm-256color",
        "PYTHONUNBUFFERED": "1",
    }
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(project)
        os.execvpe(str(LAUNCHER), [str(LAUNCHER)], env)

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 110, 0, 0))
    os.set_blocking(fd, False)
    raw = bytearray()
    clean = ""
    cursor = 0

    def read_some(timeout: float) -> bool:
        nonlocal clean
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            return False
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            return False
        except OSError:
            return False
        if not chunk:
            return False
        raw.extend(chunk)
        clean = ANSI.sub("", raw.decode("utf-8", errors="ignore")).replace("\r", "")
        return True

    def expect(token: str, timeout: float = 20) -> None:
        nonlocal cursor
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            found = clean.find(token, cursor)
            if found >= 0:
                cursor = found + len(token)
                return
            read_some(0.1)
        raise AssertionError(f"did not see {token!r}\n{clean[-5000:]}")

    def send(text: str) -> None:
        os.write(fd, text.encode())

    try:
        expect(f"Trust {project}?", timeout=30)
        send("y")
        expect("ready", timeout=30)
        expect("ds4:current", timeout=20)
        send("Write pax-tool.txt\r")
        expect("PAX")
        expect("PAX_TOOL_OK")
        expect("ready")
        first_id = current_session_id(pax_home)
        assert (project / "pax-tool.txt").read_text() == "world"
        print("UI streaming and write_file tool: passed")

        send("/new\r")
        expect("ready")
        send("after new\r")
        expect("PAX_NEW_OK")
        expect("ready")
        print("/new and second turn: passed")

        send(f"/resume {first_id}\r")
        expect("ready")
        send("after resume\r")
        expect("PAX_AFTER_RESUME_OK")
        expect("ready")
        print("/resume and continued turn: passed")

        time.sleep(2)
        send("slow please\r")
        deadline = time.monotonic() + 15
        debug_log = pax_home / "cancel-debug.log"
        while time.monotonic() < deadline:
            if debug_log.exists() and "response=None" in debug_log.read_text():
                break
            read_some(0.1)
        else:
            raise AssertionError("blocking model request did not start")
        send("\x1b")
        expect("Interrupted", timeout=10)
        expect("ready", timeout=15)
        print("Escape interruption: passed")

        send("/exit\r")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done == pid:
                assert os.waitstatus_to_exitcode(status) == 0
                transcript.write_bytes(raw)
                return first_id
            read_some(0.1)
        raise AssertionError("Pax did not exit")
    except BaseException:
        transcript.write_bytes(raw)
        os.kill(pid, signal.SIGTERM)
        os.waitpid(pid, 0)
        raise
    finally:
        os.close(fd)


def fresh_resume(session_id: str, root: Path) -> None:
    project = root / "workspace"
    result = subprocess.run(
        [str(LAUNCHER), "--resume", session_id, "-p", "fresh process resume", "--output-format", "text"],
        cwd=project,
        env={
            **os.environ,
            "DS4_FAKE_ENGINE": "1",
            "DS4_PROJECT_DIR": str(project),
            "DS4_PAX_HOME": str(root / "pax-home"),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PAX_FRESH_RESUME_OK" in result.stdout, result.stdout + result.stderr
    print("fresh-process --resume: passed")


if __name__ == "__main__":
    run_root = Path(tempfile.mkdtemp(prefix="ds4-pax-ui-probe-"))
    resumed = run_ui(run_root)
    fresh_resume(resumed, run_root)
    print(f"REAL PAX UI PROBE PASSED; transcript: {run_root / 'ui-probe.log'}")
