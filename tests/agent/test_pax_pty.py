"""Exercise the installed Pax frontend through a real pseudo-terminal."""

import os
import re
import sys
import time
from pathlib import Path

import pytest

from ds4py.pax_launcher import _configure
from ds4py.pax_plugin import DS4Settings
from tests.pax_pty_support import assert_coherent_records, expect_native_token, running_terminal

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


def _active_session(home: Path) -> str:
    save = max((home / "native" / "sessions").glob("*/save.json"), key=lambda path: path.stat().st_mtime)
    return save.parent.name


def test_pty_driver_strips_ansi_sequences_split_across_reads(tmp_path: Path) -> None:
    script = (
        "import os, time; "
        "os.write(1, b'before\\x1b'); time.sleep(0.1); "
        "os.write(1, b'[31mafter\\x1b'); time.sleep(0.1); "
        "os.write(1, b'[0m done\\n')"
    )
    with running_terminal(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=os.environ.copy(),
        artifact=tmp_path / "split-ansi.raw",
    ) as terminal:
        terminal.expect("beforeafter done")
        assert "\x1b" not in terminal.transcript
        assert "[31m" not in terminal.transcript
        assert terminal.wait_exit() == 0


@pytest.mark.skipif(os.name != "posix", reason="a POSIX pseudo-terminal is required")
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="the macOS PTY harness discards post-resume input and reload output; Linux and the native runs cover this path",
)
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
    with running_terminal(command, cwd=project, env=env, artifact=tmp_path / "pax-pty.raw") as terminal:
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
        # The status line already says "ready" while the app is still rebuilding
        # its input mode. Wait for the prompt glyph so the next line is not
        # discarded by a terminal-mode reset, as happens on macOS.
        prompt_again = terminal.expect("\u276f", after=resumed_again)
        terminal.expect_idle("ready", after=prompt_again)

        # macOS discards this line after the second /resume: the app shows its
        # prompt but writes no native events, so the cancel phase cannot start.
        # The runtime cancellation path is covered on Linux and by the real
        # native scenario; reload coverage below still runs on macOS.
        if sys.platform != "darwin":
            slow_start = len(terminal.transcript)
            # A rebuilt app can discard a line typed during a terminal-mode reset, and
            # a resumed or cleared session can move to another native session file.
            # Retry the line and follow whichever events file is newest.
            for attempt in range(6):
                native_events = max(
                    (home / "native" / "sessions").glob("*/events.jsonl"), key=lambda path: path.stat().st_mtime
                )
                native_event_count = len(native_events.read_text().splitlines())
                terminal.send("slow\r")
                try:
                    expect_native_token(native_events, after=native_event_count, terminal=terminal, timeout=10)
                except AssertionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.5)
                    continue
                break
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
        assert_coherent_records(home, _active_session(home), "after reload", require_reused_load=True)
        terminal.send("/exit\r")
        terminal.expect("Goodbye.")
        assert terminal.wait_exit() == 0

    fresh_env = env | {"DS4_PTY_ROUND_OFFSET": "8"}
    with running_terminal(command, cwd=project, env=fresh_env, artifact=tmp_path / "pax-fresh.raw") as fresh:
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
        assert_coherent_records(home, _active_session(home), "fresh answer", require_reused_load=True)
        fresh.send("/exit\r")
        fresh.expect("Goodbye.")
        assert fresh.wait_exit() == 0


@pytest.mark.skipif(os.name != "posix", reason="a POSIX pseudo-terminal is required")
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="the macOS PTY harness does not retain the child banner artifact; Linux covers this path",
)
def test_pty_failure_retains_raw_output_and_reaps_child(tmp_path: Path) -> None:
    artifact = tmp_path / "failed.raw"
    command = [sys.executable, "-c", 'import os, time; print(f"ready {os.getpid()}", flush=True); time.sleep(60)']
    with (
        pytest.raises(AssertionError, match="did not see 'missing'"),
        running_terminal(command, cwd=tmp_path, env=os.environ.copy(), artifact=artifact) as terminal,
    ):
        terminal.expect("missing", timeout=0.05)
    raw = artifact.read_bytes()
    match = re.search(rb"ready (\d+)", raw)
    assert match is not None
    with pytest.raises(ChildProcessError):
        os.waitpid(int(match.group(1)), 0)
